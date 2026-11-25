"""INSPIRE model architecture: Stage I Shared-Pattern Predictor and Stage II Evidence Adapter.

Implements all components described in Section 3 of:
  "From Shared Patterns to Individual Evidence: Two-Stage Reasoning for Emerging Entities
   in Temporal Knowledge Graphs"

Stage I (Availability-Aware Shared-Pattern Learning):
  - InteractionChainEncoder: query-conditioned temporal interaction-chain encoder
  - BehavioralCodebook: EMA-updated discrete behavioral codebook
  - PatternTransferMLP: shared pattern transfer to non-query candidates
  - GatedMemoryFusion (GMF) with Full-Catalog Readout (FCR)
  - Coordinated Query-Side Masking (QSM, rate p_H) and Catalog-Side Masking (CSM, rate p_C)
  - ConvTransEDecoder: full-catalog candidate scoring decoder

Stage II (Correlated Individual Evidence Adaptation, EA):
  - SemanticPrior (SP): entity-text Gaussian prior (mu_0, lambda_0)
  - EvidenceMemoryStore: Long-Range Evidence (LRE) + Correlated Evidence Weighting (CEW)
  - EvidenceAdapter: translational Gaussian residual ranker with positive scale alpha > 0
  - Debiased Balanced Supervision: training-only prior-odds debiasing, support-stratified
    cross-entropy, Role-Balanced Supervision (RBS), Co-Answer Set Supervision (CSS), and
    soft gauge-fixing residual alignment
"""

from __future__ import annotations

from collections import defaultdict, deque
import heapq
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ==============================================================================
# Stage I: Availability-Aware Shared-Pattern Predictor
# ==============================================================================


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for interaction-chain sequences."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class InteractionChainEncoderLayer(nn.Module):
    """Transformer encoder layer for one-hop interaction chains."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm_query = nn.LayerNorm(d_model)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.positional_encoding = PositionalEncoding(d_model)

    def forward(self, src: torch.Tensor, query: torch.Tensor | None = None) -> torch.Tensor:
        src_norm = self.norm1(src)
        attn_out = self.self_attn(src_norm, src_norm, src_norm)[0]
        src = src + self.dropout(attn_out)
        if query is not None:
            q_norm = self.norm_query(query.unsqueeze(1))
            s_norm = self.norm2(src)
            cross_out = self.cross_attn(q_norm, s_norm, s_norm)[0]
            src = src + self.dropout(cross_out)
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(src)))))
        return src + self.dropout(ff_out)


class InteractionChainEncoder(nn.Module):
    """Multi-layer Transformer encoder over entity interaction chains."""

    def __init__(self, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [InteractionChainEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, src: torch.Tensor, query: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, query)
        return src


class BehavioralCodebook(nn.Module):
    """Discrete behavioral codebook updated via exponential moving averages."""

    def __init__(
        self,
        num_codes: int,
        embedding_dim: int,
        commitment_beta: float = 0.25,
        decay: float = 0.99,
        usage_lambda: float = 5e-3,
    ):
        super().__init__()
        self.num_codes = int(num_codes)
        self.embedding_dim = int(embedding_dim)
        self.commitment_beta = float(commitment_beta)
        self.decay = float(decay)
        self.usage_lambda = float(usage_lambda)

        self.register_buffer("codebook", torch.randn(self.num_codes, self.embedding_dim) * 0.1)
        self.register_buffer("ema_count", torch.zeros(self.num_codes))
        self.register_buffer("ema_sum", torch.zeros(self.num_codes, self.embedding_dim))

    @torch.no_grad()
    def _update_ema(self, x: torch.Tensor, assignments: torch.Tensor) -> None:
        one_hot = F.one_hot(assignments, num_classes=self.num_codes).type_as(self.ema_count)
        count = one_hot.sum(dim=0)
        sum_vec = one_hot.t() @ x

        self.ema_count.mul_(self.decay).add_(count, alpha=1.0 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sum_vec, alpha=1.0 - self.decay)
        self.codebook.copy_(self.ema_sum / (self.ema_count + 1e-5).unsqueeze(-1))

        dead = (self.ema_count < 1e-3).nonzero(as_tuple=True)[0]
        if len(dead) > 0:
            reinit = F.normalize(
                torch.randn(len(dead), self.embedding_dim, device=self.codebook.device), dim=-1
            ) * 0.1
            self.codebook[dead] = reinit
            self.ema_sum[dead] = reinit
            self.ema_count[dead] = 1.0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = F.normalize(x, dim=-1)
        cb_norm = F.normalize(self.codebook, dim=-1)
        distances = 1.0 - (x_norm @ cb_norm.t())
        assignments = distances.argmin(dim=1)
        quantized = self.codebook[assignments]

        commit_loss = self.commitment_beta * F.mse_loss(x, quantized.detach())
        with torch.no_grad():
            counts = torch.bincount(assignments, minlength=self.num_codes).float()
        probs = counts / (counts.sum() + 1e-6)
        entropy = -(probs * (probs + 1e-12).log()).sum()
        log_k = torch.log(
            torch.tensor(float(self.num_codes), device=entropy.device, dtype=entropy.dtype) + 1e-12
        )
        codebook_loss = commit_loss + self.usage_lambda * (log_k - entropy)

        if self.training:
            self._update_ema(x.detach(), assignments)

        return quantized, assignments, codebook_loss


class PatternTransferMLP(nn.Module):
    """Two-layer MLP producing per-entity pattern-transfer weights."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.mlp(inputs)


class ConvTransEDecoder(nn.Module):
    """Full-catalog ConvTransE candidate scoring decoder."""

    def __init__(
        self,
        num_entities: int,
        hidden_dim: int,
        dropout: float = 0.1,
        channels: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.inp_drop = nn.Dropout(dropout)
        self.hidden_drop = nn.Dropout(dropout)
        self.feature_map_drop = nn.Dropout(dropout)
        self.conv1 = nn.Conv1d(
            2, channels, kernel_size, stride=1, padding=int(math.floor(kernel_size / 2))
        )
        self.bn0 = nn.BatchNorm1d(2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim * channels, hidden_dim)

    def forward(
        self,
        query_repr: torch.Tensor,
        relation_embeddings: torch.Tensor,
        catalog_repr: torch.Tensor,
        relation_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = query_repr.shape[0]
        q_in = torch.tanh(query_repr).unsqueeze(1)
        cand_emb = torch.tanh(catalog_repr)
        rel_in = relation_embeddings[relation_ids].unsqueeze(1)

        x = torch.cat([q_in, rel_in], dim=1)
        x = self.inp_drop(self.bn0(x))
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.feature_map_drop(x).view(batch_size, -1)
        x = self.hidden_drop(self.fc(x))
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        return torch.mm(x, cand_emb.transpose(1, 0))


class GatedMemoryFusion(nn.Module):
    """Event-updated entity memory with Gated Memory Fusion (GMF) and Full-Catalog Readout (FCR).

    Maintains causal timestamp-boundary EMA states m_{e,t} updated with learned retention
    gate rho = sigmoid(rho_raw), plus a coordinate-wise availability-gated fusion module:
      g_e = b_e * sigmoid(W_g [a_e; m_tilde_e] + b_g)
      c_e = (1 - g_e) * p_e + g_e * m_tilde_e
    """

    def __init__(self, num_entities: int, hidden_dim: int):
        super().__init__()
        self.num_entities = int(num_entities)
        self.hidden_dim = int(hidden_dim)
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.register_buffer("memory", torch.zeros(self.num_entities, self.hidden_dim))
        self.register_buffer("has_evidence", torch.zeros(self.num_entities, dtype=torch.bool))
        self.register_buffer("last_sum", torch.zeros(self.num_entities, self.hidden_dim))
        self.register_buffer("last_count", torch.zeros(self.num_entities))
        self.register_buffer("pending_sum", torch.zeros(self.num_entities, self.hidden_dim))
        self.register_buffer("pending_count", torch.zeros(self.num_entities))

    def retention_rate(self) -> torch.Tensor:
        return torch.sigmoid(self.rho_raw)

    @torch.no_grad()
    def reset(self) -> None:
        self.memory.zero_()
        self.has_evidence.zero_()
        self.last_sum.zero_()
        self.last_count.zero_()
        self.pending_sum.zero_()
        self.pending_count.zero_()

    @torch.no_grad()
    def stage_signals(self, entity_ids: torch.Tensor, signals: torch.Tensor) -> None:
        """Stage detached query signals for commit strictly after timestamp t completes."""
        self.pending_sum.index_add_(0, entity_ids, signals.detach().to(self.pending_sum.dtype))
        self.pending_count.index_add_(
            0, entity_ids, torch.ones_like(entity_ids, dtype=self.pending_count.dtype)
        )

    def _previous_timestamp_mean(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        ids = (self.last_count > 0).nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return None, None
        return ids, self.last_sum[ids] / self.last_count[ids].unsqueeze(-1)

    def _past_memory_view(self) -> torch.Tensor:
        ids, mean_last = self._previous_timestamp_mean()
        view = self.memory.clone()
        if ids is None:
            return view
        rho = self.retention_rate()
        return view.index_copy(0, ids, rho * self.memory[ids] + (1.0 - rho) * mean_last)

    def _past_availability_mask(self) -> torch.Tensor:
        return self.has_evidence | (self.last_count > 0)

    def get_memory_view(
        self,
        query_heads: torch.Tensor | None = None,
        query_signals: torch.Tensor | None = None,
        masked_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct the causal memory view (Eq. 1) with optional training availability masks (Eq. 3)."""
        base = self._past_memory_view()
        availability = self._past_availability_mask()
        if masked_ids is not None and masked_ids.numel() > 0:
            base = base.index_fill(0, masked_ids, 0.0)
            availability = availability.clone()
            availability[masked_ids] = False

        if query_heads is None or query_signals is None:
            return base, availability

        unique_ids, inverse = torch.unique(query_heads, return_inverse=True)
        sums = torch.zeros(
            len(unique_ids),
            query_signals.shape[-1],
            device=query_signals.device,
            dtype=query_signals.dtype,
        )
        sums.index_add_(0, inverse, query_signals)
        counts = torch.bincount(inverse, minlength=len(unique_ids)).clamp(min=1).unsqueeze(-1)
        mean_signals = sums / counts

        rho = self.retention_rate()
        updated = rho * base[unique_ids] + (1.0 - rho) * mean_signals
        view = base.index_copy(0, unique_ids, updated)
        availability = availability.clone()
        availability[unique_ids] = True
        return view, availability

    @torch.no_grad()
    def advance_time(self) -> None:
        """Commit signals at the timestamp boundary so states are readable only strictly after t."""
        ids, mean_last = self._previous_timestamp_mean()
        if ids is not None:
            rho = self.retention_rate()
            self.memory[ids] = rho * self.memory[ids] + (1.0 - rho) * mean_last
            self.has_evidence[ids] = True
        self.last_sum.copy_(self.pending_sum)
        self.last_count.copy_(self.pending_count)
        self.pending_sum.zero_()
        self.pending_count.zero_()

    def compute_gate(
        self,
        catalog_table: torch.Tensor,
        memory_view: torch.Tensor,
        availability_mask: torch.Tensor,
    ) -> torch.Tensor:
        raw_gate = torch.sigmoid(self.gate_proj(torch.cat([catalog_table, memory_view], dim=-1)))
        return raw_gate * availability_mask.unsqueeze(-1).to(raw_gate.dtype)

    @staticmethod
    def fuse(
        pattern_repr: torch.Tensor, memory_view: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        return (1.0 - gate) * pattern_repr + gate * memory_view


def sort_chains_by_recency(chains: torch.Tensor) -> torch.Tensor:
    """Sort chain quadruples by elapsed time difference, placing -1 padding slots last."""
    delta_t = chains[:, :, 3]
    sort_key = torch.where(
        delta_t == -1, torch.tensor(float("inf"), device=chains.device), delta_t
    )
    sorted_indices = torch.argsort(sort_key, dim=1)
    batch_size, length, _ = chains.shape
    batch_indices = torch.arange(batch_size, device=chains.device).unsqueeze(1).expand(batch_size, length)
    return chains[batch_indices, sorted_indices]


def select_topk_chain_by_relation(
    query_relation: int | torch.Tensor,
    chain_relations: np.ndarray,
    relation_embeddings: torch.Tensor,
    topk: int = 30,
) -> torch.Tensor:
    """Select the top-k historical interactions most similar to the query relation."""
    q_emb = relation_embeddings[query_relation].unsqueeze(0)
    c_emb = relation_embeddings[chain_relations]
    similarity = torch.matmul(q_emb, c_emb.T)
    _, indices = torch.topk(similarity, topk)
    return indices


def encode_interaction_chains(
    heads: torch.Tensor,
    chains: torch.Tensor,
    embeddings: dict[str, torch.Tensor],
    predictor: "SharedPatternPredictor",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project padded one-hop interaction chains into token sequences for the chain encoder."""
    entity_emb = embeddings["entity_embedding"]
    relation_emb = embeddings["relation_embedding"]
    missing_emb = embeddings["missing_embedding"]

    batch_size, seq_len, width = chains.shape
    chains = sort_chains_by_recency(chains.to(torch.int64))
    pad_mask = chains[:, :, 0] == -1
    valid_rows = chains[~pad_mask]

    slot_dim = relation_emb.shape[1] // width
    out = torch.zeros(batch_size, seq_len, width, slot_dim, device=relation_emb.device)
    out[:, :, :, :] = missing_emb[:, slot_dim]

    if len(valid_rows) > 0:
        s, r, o, dt = valid_rows[:, 0], valid_rows[:, 1], valid_rows[:, 2], valid_rows[:, 3]
        valid_emb = torch.zeros(len(valid_rows), width, slot_dim, device=relation_emb.device)
        valid_emb[:, 0] = predictor.entity_down_proj(entity_emb[s])
        valid_emb[:, 1] = predictor.relation_down_proj(relation_emb[r])
        valid_emb[:, 2] = predictor.entity_down_proj(entity_emb[o])
        valid_emb[:, 3] = predictor.time_projection(dt.unsqueeze(-1).float())
        valid_idx = torch.nonzero(~pad_mask, as_tuple=False)
        out[valid_idx[:, 0], valid_idx[:, 1]] = valid_emb

    out[:, 0, 0] = predictor.entity_down_proj(entity_emb[heads])
    return out.view(batch_size, -1, relation_emb.shape[1]), pad_mask


def initialize_external_embeddings(
    text_embedding_path: str,
    num_entities: int,
    num_relations: int,
    hidden_dim: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Load frozen entity text vectors and initialize trainable relation/padding vectors."""
    bound = (6.0 + 1.0) / hidden_dim
    entity_embedding = torch.tensor(np.load(text_embedding_path), dtype=torch.float32, device=device)
    if entity_embedding.shape[0] != num_entities:
        raise ValueError(
            f"Entity text embedding rows ({entity_embedding.shape[0]}) != num_entities ({num_entities})"
        )
    relation_embedding = nn.Parameter(torch.empty(num_relations * 2, hidden_dim, device=device))
    nn.init.uniform_(relation_embedding, a=-bound, b=bound)
    missing_embedding = nn.Parameter(torch.empty(1, hidden_dim, device=device))
    nn.init.uniform_(missing_embedding, a=-bound, b=bound)
    return {
        "entity_embedding": entity_embedding,
        "relation_embedding": relation_embedding,
        "missing_embedding": missing_embedding,
    }


class SharedPatternPredictor(nn.Module):
    """Stage I availability-aware shared-pattern predictor (INSPIRE w/o EA).

    Integrates:
      - Interaction-chain encoder, behavioral codebook, pattern transfer, and ConvTransE decoder
      - Gated Memory Fusion (GMF) and Full-Catalog Readout (FCR) via ``readout_scope``
      - Coordinated Query-Side Masking (QSM) and Catalog-Side Masking (CSM) during training
    """

    READOUT_SCOPES = ("full_catalog", "query_only", "none")

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        hidden_dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 8,
        num_codes: int = 50,
        dropout: float = 0.1,
        text_embedding_path: str | None = None,
        text_dim: int = 768,
        codebook_loss_weight: float = 0.1,
        readout_scope: str = "full_catalog",
    ):
        super().__init__()
        if readout_scope not in self.READOUT_SCOPES:
            raise ValueError(f"readout_scope must be one of {self.READOUT_SCOPES}, got {readout_scope!r}")

        self.num_entities = int(num_entities)
        self.num_relations = int(num_relations)
        self.hidden_dim = int(hidden_dim)
        self.num_codes = int(num_codes)
        self.codebook_loss_weight = float(codebook_loss_weight)
        self.readout_scope = readout_scope

        if text_embedding_path is not None:
            entity_text = torch.tensor(np.load(text_embedding_path), dtype=torch.float32)
        else:
            entity_text = torch.zeros(self.num_entities, text_dim, dtype=torch.float32)
        self.register_buffer("entity_text", entity_text)

        self.entity_down_proj = nn.Linear(text_dim, hidden_dim // 4)
        self.relation_down_proj = nn.Linear(hidden_dim, hidden_dim // 4)
        self.time_projection = nn.Linear(1, hidden_dim // 4)
        self.entity_proj = nn.Linear(text_dim, hidden_dim)

        self.decoder_relation_embedding = nn.Parameter(torch.empty(self.num_relations * 2, hidden_dim))
        nn.init.xavier_uniform_(self.decoder_relation_embedding, gain=nn.init.calculate_gain("relu"))

        self.chain_encoder = InteractionChainEncoder(
            num_layers=num_layers,
            d_model=hidden_dim,
            num_heads=num_heads,
            d_ff=hidden_dim * 2,
            dropout=dropout,
        )
        self.chain_attn = nn.Linear(hidden_dim, 1)
        self.chain_bn = nn.BatchNorm1d(hidden_dim)
        self.relation_bn = nn.BatchNorm1d(hidden_dim)

        self.codebook = BehavioralCodebook(num_codes=self.num_codes, embedding_dim=hidden_dim)
        self.pattern_transfer = PatternTransferMLP(hidden_dim)
        self.memory_fusion = GatedMemoryFusion(self.num_entities, hidden_dim)
        self.decoder = ConvTransEDecoder(self.num_entities, hidden_dim, dropout=dropout)

    def reset_memory(self) -> None:
        self.memory_fusion.reset()

    def advance_time(self) -> None:
        self.memory_fusion.advance_time()

    def clean_state_dict(self) -> dict[str, torch.Tensor]:
        """Return model weights with transient runtime memory buffers zeroed."""
        runtime_buffers = {"memory", "has_evidence", "last_sum", "last_count", "pending_sum", "pending_count"}
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        for key in state:
            if key.startswith("memory_fusion.") and key.split(".", 1)[1] in runtime_buffers:
                state[key].zero_()
        return state

    def forward(
        self,
        triples: torch.Tensor,
        chain_embedding: torch.Tensor,
        chain_mask: torch.Tensor,
        embeddings: dict[str, torch.Tensor],
        qsm_mask: torch.Tensor | None = None,
        csm_rate: float = 0.0,
        return_query_repr: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del chain_mask  # Chain attention operates over all projected slots as in TransFIR.
        query_heads = triples[:, 0]
        relations = triples[:, 1]
        targets = triples[:, 2]

        query_rel_emb = embeddings["relation_embedding"][relations]
        encoded_chain = self.chain_encoder(chain_embedding)
        weighted = (encoded_chain + query_rel_emb.unsqueeze(1)).reshape(-1, self.hidden_dim)
        attn = F.softmax(self.chain_attn(weighted).reshape(encoded_chain.shape[0], -1), dim=1)
        pooled_chain = torch.mean(attn.unsqueeze(-1) * encoded_chain, dim=1)
        query_repr = self.chain_bn(pooled_chain) + self.relation_bn(query_rel_emb)

        # Query-conditioned catalog table a_e
        catalog_table = self.entity_proj(self.entity_text)
        catalog_table[query_heads] = catalog_table[query_heads] + query_repr

        # Coordinated availability masking (QSM + CSM, Eq. 3, training only)
        masked_ids = None
        if self.training and (qsm_mask is not None or csm_rate > 0.0):
            mask_parts = []
            if qsm_mask is not None and bool(qsm_mask.any()):
                mask_parts.append(query_heads[qsm_mask.to(query_heads.device)])
            if csm_rate > 0.0:
                catalog_drop = torch.rand(self.num_entities, device=query_heads.device) < csm_rate
                mask_parts.append(catalog_drop.nonzero(as_tuple=True)[0])
            if mask_parts:
                masked_ids = torch.cat(mask_parts).unique()

        memory_view, availability_mask = self.memory_fusion.get_memory_view(
            query_heads=query_heads,
            query_signals=query_repr,
            masked_ids=masked_ids,
        )
        self.memory_fusion.stage_signals(query_heads, query_repr)

        # Discrete behavioral codebook & shared pattern transfer -> pre-memory vector p_e
        _, cluster_ids, codebook_loss = self.codebook(catalog_table)
        cluster_ref = catalog_table[cluster_ids]
        query_clusters = cluster_ids[query_heads]

        proto_sum = torch.zeros(self.num_codes, self.hidden_dim, device=catalog_table.device)
        proto_sum.index_add_(0, query_clusters, query_repr)
        proto_counts = torch.bincount(query_clusters, minlength=self.num_codes).unsqueeze(-1).clamp(min=1)
        cluster_prototypes = proto_sum / proto_counts
        entity_transfer = cluster_prototypes[cluster_ids]

        transfer_gate = self.pattern_transfer(torch.cat((catalog_table, cluster_ref), dim=1))
        all_entities = torch.arange(self.num_entities, device=catalog_table.device)
        active_heads = query_heads.unique()
        non_query_entities = all_entities[~torch.isin(all_entities, active_heads)]

        pattern_repr = catalog_table.clone()
        pattern_repr[non_query_entities] = (
            pattern_repr[non_query_entities] + (transfer_gate * entity_transfer)[non_query_entities]
        )

        # Gated Memory Fusion (GMF) and Full-Catalog Readout (FCR) (Eq. 2)
        gate = self.memory_fusion.compute_gate(catalog_table, memory_view, availability_mask)
        if self.readout_scope != "full_catalog":
            allowed = torch.zeros(self.num_entities, dtype=torch.bool, device=query_heads.device)
            if self.readout_scope == "query_only":
                allowed[active_heads] = True
            gate = gate * allowed.unsqueeze(-1).to(gate.dtype)
        candidate_repr = F.normalize(self.memory_fusion.fuse(pattern_repr, memory_view, gate))

        logits = self.decoder(query_repr, self.decoder_relation_embedding, candidate_repr, relations)
        log_scores = F.log_softmax(logits, dim=1)
        loss = F.nll_loss(log_scores, targets) + self.codebook_loss_weight * codebook_loss

        if return_query_repr:
            return log_scores, loss, query_repr
        return log_scores, loss


# ==============================================================================
# Stage II: Correlated Individual Evidence Adaptation (EA)
# ==============================================================================


def _support_stratum_indices(support_counts: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Map integer support counts to the 5 strata: 0, 1, 2-5, 6-10, >10."""
    if isinstance(support_counts, torch.Tensor):
        return torch.where(
            support_counts == 0,
            0,
            torch.where(
                support_counts == 1,
                1,
                torch.where(support_counts <= 5, 2, torch.where(support_counts <= 10, 3, 4)),
            ),
        )
    sc = np.asarray(support_counts, dtype=np.int64)
    return np.where(sc == 0, 0, np.where(sc == 1, 1, np.where(sc <= 5, 2, np.where(sc <= 10, 3, 4))))


def _endpoint_role_groups(
    queries: torch.Tensor, targets: torch.Tensor, support_counts: np.ndarray
) -> np.ndarray:
    """Assign Role-Balanced Supervision (RBS) group labels (0..3, or -1 if excluded)."""
    heads = np.asarray(queries[:, 0], dtype=np.int64)
    answers = targets.detach().cpu().numpy().astype(np.int64)
    n_h, n_o = support_counts[heads], support_counts[answers]
    labels = np.full(len(heads), -1, dtype=np.int64)
    labels[(n_h == 0) & (n_o > 0)] = 0  # Query-new
    labels[(n_h > 0) & (n_o == 0)] = 1  # Answer-new
    labels[(n_h == 0) & (n_o == 0)] = 2  # Both-new
    labels[(n_h > 0) & (n_o > 0) & (np.minimum(n_h, n_o) <= 5)] = 3  # Sparse dual-observed
    return labels


def _co_answer_sets(queries: torch.Tensor, targets: torch.Tensor) -> dict[tuple[int, int], set[int]]:
    """Collect distinct co-answers A_t^d(h, r) within the current directional batch."""
    positives: dict[tuple[int, int], set[int]] = defaultdict(set)
    for row, ans in zip(queries.tolist(), targets.detach().cpu().tolist()):
        positives[(int(row[0]), int(row[1]))].add(int(ans))
    return positives


def co_answer_set_nll(
    log_probabilities: torch.Tensor, queries: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Co-Answer Set Supervision (CSS) per-row negative log probability mass (Eq. 14)."""
    positives = _co_answer_sets(queries, targets)
    co_answer_lists = [sorted(positives[(int(row[0]), int(row[1]))]) for row in queries.tolist()]
    max_width = max(1, max(len(items) for items in co_answer_lists))
    indices = np.zeros((len(co_answer_lists), max_width), dtype=np.int64)
    valid = np.zeros_like(indices, dtype=bool)
    for row_idx, items in enumerate(co_answer_lists):
        indices[row_idx, : len(items)] = items
        valid[row_idx, : len(items)] = True
    gathered = log_probabilities.gather(1, torch.as_tensor(indices, device=log_probabilities.device))
    gathered = gathered.masked_fill(~torch.as_tensor(valid, device=log_probabilities.device), -torch.inf)
    return -torch.logsumexp(gathered, dim=1)


def compute_train_prior_log_odds(stream: Any, use_rbs: bool = True) -> dict[str, Any]:
    """Compute strictly training-split closed-form prior log-odds anchored at stratum >10 (Eq. 12)."""
    stream.reset("train")
    nat = np.zeros(5, dtype=np.float64)
    bal = np.zeros(5, dtype=np.float64)
    for t_idx in stream.split_ranges["train"]:
        snapshot = stream.snapshots[t_idx]
        half = len(snapshot) // 2
        sc = stream.support_counts
        for start, end in ((0, half), (half, len(snapshot))):
            triples = snapshot[start:end]
            heads = triples[:, 0].numpy().astype(np.int64)
            answers = triples[:, 2].numpy().astype(np.int64)
            n_h, n_o = sc[heads], sc[answers]
            strata = _support_stratum_indices(n_o)
            for b in range(5):
                nat[b] += float((strata == b).sum())

            row_weights = np.zeros(len(answers), dtype=np.float64)
            present_strata = [b for b in range(5) if np.any(strata == b)]
            w_sup = 0.5 if use_rbs else 1.0
            if present_strata:
                for b in present_strata:
                    mask = strata == b
                    row_weights[mask] += w_sup / (len(present_strata) * float(mask.sum()))

            if use_rbs:
                roles = np.full(len(answers), -1, dtype=np.int64)
                roles[(n_h == 0) & (n_o > 0)] = 0
                roles[(n_h > 0) & (n_o == 0)] = 1
                roles[(n_h == 0) & (n_o == 0)] = 2
                roles[(n_h > 0) & (n_o > 0) & (np.minimum(n_h, n_o) <= 5)] = 3
                present_roles = [r for r in range(4) if np.any(roles == r)]
                if present_roles:
                    for r in present_roles:
                        mask = roles == r
                        row_weights[mask] += 0.5 / (len(present_roles) * float(mask.sum()))

            for b in range(5):
                bal[b] += float(row_weights[strata == b].sum())
        stream.observe_support_counts(snapshot[:half].numpy())

    pi_nat = nat / max(1.0, float(nat.sum()))
    pi_bal = bal / max(1.0, float(bal.sum()))
    raw_log_odds = np.log((pi_bal + 1e-12) / (pi_nat + 1e-12))
    anchored = raw_log_odds - raw_log_odds[4]
    return {
        "pi_nat": pi_nat.tolist(),
        "pi_bal": pi_bal.tolist(),
        "log_odds": anchored.tolist(),
    }


class SemanticPrior(nn.Module):
    """Semantic Prior (SP): maps frozen entity text vectors x_e to Gaussian prior (mu_0, lambda_0)."""

    def __init__(self, text_dim: int, latent_dim: int = 64):
        super().__init__()
        self.mean_proj = nn.Linear(text_dim, latent_dim, bias=False)
        self.precision_proj = nn.Linear(text_dim, 1)

    def forward(self, entity_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu_0 = self.mean_proj(entity_text)
        lambda_0 = F.softplus(self.precision_proj(entity_text).squeeze(1)) + 1e-6
        return mu_0, lambda_0


class EvidenceMemoryStore:
    """Long-Range Evidence (LRE) queue and Correlated Evidence Weighting (CEW) cache.

    Retains up to ``evidence_cap`` (K=32) distinct original incident facts per entity from the
    revealed prefix H_{<t} (or a 14-snapshot window for the w/o LRE ablation) and caches
    Cholesky-solved generalized least-squares sufficient statistics (Eq. 7) incrementally.
    """

    def __init__(
        self,
        entity_text: torch.Tensor,
        relation_embeddings: torch.Tensor,
        num_relations: int,
        evidence_cap: int = 32,
        gamma: float = 0.5,
        weighting: str = "correlated",
        evidence_scope: str = "full_prefix",
        times: np.ndarray | None = None,
        window_snapshots: int = 14,
    ):
        if evidence_cap < 1 or gamma < 0.0 or window_snapshots < 1:
            raise ValueError("evidence_cap/window_snapshots must be >= 1 and gamma >= 0")
        if evidence_scope not in ("full_prefix", "window"):
            raise ValueError("evidence_scope must be 'full_prefix' or 'window'")
        if weighting not in ("correlated", "independent", "prior"):
            raise ValueError("weighting must be 'correlated', 'independent', or 'prior'")
        if evidence_scope == "window" and (times is None or len(times) == 0):
            raise ValueError("Windowed evidence requires the sorted global timestamp grid")

        self.entity_text = entity_text.detach()
        self.relation_embeddings = relation_embeddings.detach()
        self.num_relations = int(num_relations)
        self.num_entities = len(entity_text)
        self.device = entity_text.device
        self.evidence_cap = int(evidence_cap)
        self.gamma = float(gamma)
        self.weighting = weighting
        self.evidence_scope = evidence_scope
        self.times = None if times is None else np.asarray(times, dtype=np.int64)
        self.window_snapshots = int(window_snapshots)
        self.reset()

    def reset(self) -> None:
        self.queues: list[deque] = [deque(maxlen=self.evidence_cap) for _ in range(self.num_entities)]
        self.seen_facts: set[tuple[int, int, int, int]] = set()
        self.dirty_entities: set[int] = set()
        self.current_time: int | None = None
        self.last_observed_time: int | None = None
        self.delta = torch.zeros(self.num_entities, device=self.device)
        self.weighted_rel_sum = torch.zeros(
            (self.num_entities, self.relation_embeddings.shape[1]), device=self.device
        )
        self.weighted_nbr_sum = torch.zeros_like(self.entity_text)
        self.weighted_dir_sum = torch.zeros((self.num_entities, 2), device=self.device)
        self._expiry_entities: dict[int, set[int]] = {}
        self._expiry_heap: list[int] = []

    def window_cutoff(self, timestamp: int) -> int | None:
        if self.evidence_scope == "full_prefix":
            return None
        idx = int(np.searchsorted(self.times, int(timestamp), side="left"))
        if idx >= len(self.times) or int(self.times[idx]) != int(timestamp):
            raise ValueError(f"Timestamp {timestamp} not found in global time grid")
        return int(self.times[max(0, idx - self.window_snapshots)])

    def visible_events(self, entity: int, timestamp: int) -> list[tuple[int, int, int, int]]:
        rows = list(self.queues[int(entity)])
        cutoff = self.window_cutoff(timestamp)
        if cutoff is not None:
            rows = [row for row in rows if row[3] >= cutoff]
        return rows[-self.evidence_cap :]

    def observe(self, facts: np.ndarray) -> None:
        """Ingest revealed original facts strictly after timestamp t is scored."""
        facts = np.asarray(facts, dtype=np.int64).reshape(-1, 4)
        if len(facts) == 0:
            return
        if self.last_observed_time is not None and int(facts[:, 3].min()) <= self.last_observed_time:
            raise ValueError("Observed timestamps must be strictly increasing")
        facts = facts[np.lexsort((facts[:, 2], facts[:, 1], facts[:, 0], facts[:, 3]))]
        self.last_observed_time = int(facts[:, 3].max())

        for s, r, o, t in facts:
            fact = (int(s), int(r), int(o), int(t))
            if fact in self.seen_facts:
                continue
            self.seen_facts.add(fact)
            self.queues[fact[0]].append((fact[1], fact[2], 0, fact[3]))
            self.dirty_entities.add(fact[0])
            if fact[0] != fact[2]:
                self.queues[fact[2]].append((fact[1] + self.num_relations, fact[0], 1, fact[3]))
                self.dirty_entities.add(fact[2])
            if self.evidence_scope == "window":
                if fact[3] not in self._expiry_entities:
                    self._expiry_entities[fact[3]] = set()
                    heapq.heappush(self._expiry_heap, fact[3])
                self._expiry_entities[fact[3]].update((fact[0], fact[2]))

    @torch.no_grad()
    def compute_sufficient_statistics(
        self, entity_ids: list[int], timestamp: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute CEW Cholesky GLS sufficient statistics (delta_e and weighted descriptor sums)."""
        count = len(entity_ids)
        cap = self.evidence_cap
        if count == 0 or self.weighting == "prior":
            return (
                torch.zeros(count, device=self.device),
                torch.zeros((count, self.relation_embeddings.shape[1]), device=self.device),
                torch.zeros((count, self.entity_text.shape[1]), device=self.device),
                torch.zeros((count, 2), device=self.device),
            )

        rel_ids = np.zeros((count, cap), dtype=np.int64)
        nbr_ids = np.zeros((count, cap), dtype=np.int64)
        dir_ids = np.zeros((count, cap), dtype=np.int64)
        valid = np.zeros((count, cap), dtype=bool)
        for i, entity in enumerate(entity_ids):
            for j, (rel, nbr, side, ev_time) in enumerate(self.visible_events(entity, timestamp)):
                if ev_time >= timestamp:
                    raise AssertionError("Detected non-past event in evidence queue")
                rel_ids[i, j] = rel
                nbr_ids[i, j] = nbr
                dir_ids[i, j] = side
                valid[i, j] = True

        mask = torch.as_tensor(valid, device=self.device)
        rr = self.relation_embeddings[torch.as_tensor(rel_ids, device=self.device)]
        xx = self.entity_text[torch.as_tensor(nbr_ids, device=self.device)]
        dd = F.one_hot(torch.as_tensor(dir_ids, device=self.device), num_classes=2).float()

        eye = torch.eye(cap, device=self.device).expand(count, -1, -1)
        if self.weighting == "independent":
            # Matched-marginal independent control: C_e = (1 + gamma) I
            gram = eye
        else:
            # Correlated Evidence Weighting (CEW): C_e = I + gamma H_e H_e^T
            norms = (rr.square().sum(-1) + xx.square().sum(-1) + 1.0).sqrt()
            gram = (
                rr @ rr.transpose(1, 2) + xx @ xx.transpose(1, 2) + dd @ dd.transpose(1, 2)
            ) / (norms[:, :, None] * norms[:, None, :]).clamp_min(1e-12)

        covariance = eye + self.gamma * gram
        valid_pairs = mask[:, :, None] & mask[:, None, :]
        covariance = torch.where(valid_pairs, covariance, eye)

        unit_mask = mask.float()
        chol = torch.linalg.cholesky(covariance)
        weights = torch.cholesky_solve(unit_mask[:, :, None], chol).squeeze(-1) * unit_mask
        delta = weights.sum(dim=1).clamp_min(0.0)
        return (
            delta,
            (weights[:, :, None] * rr).sum(dim=1),
            (weights[:, :, None] * xx).sum(dim=1),
            (weights[:, :, None] * dd).sum(dim=1),
        )

    @torch.no_grad()
    def advance(self, timestamp: int) -> None:
        """Refresh cached sufficient statistics only for entities modified or expired at ``timestamp``."""
        timestamp = int(timestamp)
        if self.current_time == timestamp:
            return
        if self.current_time is not None and timestamp < self.current_time:
            raise ValueError("Evaluation timestamp moved backwards")

        cutoff = self.window_cutoff(timestamp)
        if cutoff is not None:
            while self._expiry_heap and self._expiry_heap[0] < cutoff:
                expired_time = heapq.heappop(self._expiry_heap)
                self.dirty_entities.update(self._expiry_entities.pop(expired_time))

        dirty = sorted(self.dirty_entities)
        for start in range(0, len(dirty), 256):
            chunk = dirty[start : start + 256]
            stats = self.compute_sufficient_statistics(chunk, timestamp)
            idx = torch.as_tensor(chunk, device=self.device)
            for cache, values in zip(
                (self.delta, self.weighted_rel_sum, self.weighted_nbr_sum, self.weighted_dir_sum),
                stats,
            ):
                cache[idx] = values

        self.dirty_entities.clear()
        self.current_time = timestamp


class EvidenceAdapter(nn.Module):
    """Stage II Correlated Individual Evidence Adapter (EA).

    Combines Semantic Prior (SP), Long-Range Evidence (LRE), Correlated Evidence Weighting (CEW),
    translational Gaussian residual scoring, and Debiased Balanced Supervision (RBS + CSS +
    training-only prior-odds debiasing + soft gauge-fixing residual alignment).
    """

    def __init__(
        self,
        entity_text: torch.Tensor,
        relation_embeddings: torch.Tensor,
        num_relations: int,
        times: np.ndarray,
        latent_dim: int = 64,
        evidence_cap: int = 32,
        gamma: float = 0.5,
        weighting: str = "correlated",
        evidence_scope: str = "full_prefix",
        window_snapshots: int = 14,
        use_rbs: bool = True,
        use_css: bool = True,
        use_train_bias: bool = True,
        align_weight: float = 0.2,
        init_log_odds: list[float] | None = None,
    ):
        super().__init__()
        if align_weight < 0.0:
            raise ValueError("align_weight must be non-negative")

        text_dim = int(entity_text.shape[1])
        relation_dim = int(relation_embeddings.shape[1])
        self.latent_dim = int(latent_dim)
        self.use_rbs = bool(use_rbs)
        self.use_css = bool(use_css)
        self.use_train_bias = bool(use_train_bias)
        self.align_weight = float(align_weight)

        # Inference parameters (197,507 at d_x=d_theta=768; 230,275 at d_theta=1024)
        self.semantic_prior = SemanticPrior(text_dim, self.latent_dim)
        self.rel_proj = nn.Linear(relation_dim, self.latent_dim, bias=False)
        self.nbr_proj = nn.Linear(text_dim, self.latent_dim, bias=False)
        self.query_proj = nn.Linear(relation_dim, self.latent_dim, bias=False)
        self.dir_embedding = nn.Parameter(torch.zeros(2, self.latent_dim))
        self.raw_length = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float32))
        init_raw_alpha = math.log(math.expm1(1e-3 * 10.0)) / 10.0
        self.raw_alpha = nn.Parameter(torch.tensor(init_raw_alpha, dtype=torch.float32))

        # Training-only prior-odds debiasing bias b_train (5 scalars; discarded at evaluation)
        if self.use_train_bias:
            initial = (
                torch.zeros(5, dtype=torch.float32)
                if init_log_odds is None
                else torch.tensor(init_log_odds, dtype=torch.float32)
            )
            self.train_support_bias = nn.Parameter(initial.clone())
        else:
            self.train_support_bias = None

        self.store = EvidenceMemoryStore(
            entity_text=entity_text,
            relation_embeddings=relation_embeddings,
            num_relations=num_relations,
            evidence_cap=evidence_cap,
            gamma=gamma,
            weighting=weighting,
            evidence_scope=evidence_scope,
            times=times,
            window_snapshots=window_snapshots,
        )
        self._last_residual: torch.Tensor | None = None
        self.last_loss_components: dict[str, float] = {}

    def effective_alpha(self) -> torch.Tensor:
        """Positive residual scale alpha = softplus(raw_alpha; beta=10) > 0."""
        return F.softplus(self.raw_alpha, beta=10.0)

    def inference_parameter_count(self) -> int:
        return sum(
            p.numel()
            for name, p in self.named_parameters()
            if p.requires_grad and name != "train_support_bias"
        )

    def reset(self, train_facts: np.ndarray, valid_facts: np.ndarray, split: str) -> None:
        self.store.reset()
        if split in ("valid", "validation", "test"):
            self.store.observe(train_facts)
        if split == "test":
            self.store.observe(valid_facts)

    def before_timestamp(self, timestamp: int) -> None:
        self.store.advance(timestamp)

    def observe(self, facts: np.ndarray) -> None:
        self.store.observe(facts)

    def compute_posterior(self, entity_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute entity posterior means mu_e and variances v_e (Eq. 8)."""
        mu_0, lambda_0 = self.semantic_prior(entity_text.detach())
        precision = lambda_0 + self.store.delta
        eta = (
            self.rel_proj(self.store.weighted_rel_sum)
            + self.nbr_proj(self.store.weighted_nbr_sum)
            + self.store.weighted_dir_sum @ self.dir_embedding
        )
        mu = (lambda_0[:, None] * mu_0 + eta) / precision[:, None]
        return mu, precision.reciprocal()

    def forward(
        self,
        predictor_scores: torch.Tensor,
        query_repr: torch.Tensor,
        queries: torch.Tensor,
        entity_text: torch.Tensor,
        timestamp: int,
    ) -> torch.Tensor:
        """Compute full-catalog adapted scores s_phi(q, o) = z_theta(q, o) + r_phi(q, o) (Eq. 9-11)."""
        self.store.advance(timestamp)
        mu, variance = self.compute_posterior(entity_text)

        device = predictor_scores.device
        heads = queries[:, 0].to(device)
        projected = self.query_proj(query_repr.detach()) + mu[heads]
        distance = (
            projected.square().sum(dim=1, keepdim=True)
            + mu.square().sum(dim=1).unsqueeze(0)
            - 2.0 * (projected @ mu.T)
        ).clamp_min(0.0)

        length_scale = F.softplus(self.raw_length) + 1e-6
        total_var = length_scale + variance[heads, None] + variance[None, :]
        is_self = torch.arange(len(mu), device=device)[None, :] == heads[:, None]
        total_var = torch.where(is_self, length_scale, total_var)

        compatibility = -0.5 * (distance / total_var + self.latent_dim * total_var.log())
        residual = self.effective_alpha() * compatibility
        self._last_residual = residual
        return predictor_scores + residual

    def support_stratified_loss(
        self, scores: torch.Tensor, targets: torch.Tensor, support_counts: np.ndarray
    ) -> torch.Tensor:
        """Support-stratified 5-bucket cross-entropy L_sup (Eq. 13)."""
        per_row = F.cross_entropy(scores, targets, reduction="none")
        counts = torch.as_tensor(support_counts, device=scores.device)[targets]
        strata = _support_stratum_indices(counts)
        parts = [per_row[strata == i].mean() for i in range(5) if bool((strata == i).any())]
        return torch.stack(parts).mean() if parts else scores.sum() * 0.0

    def role_balanced_loss(
        self,
        scores: torch.Tensor,
        queries: torch.Tensor,
        targets: torch.Tensor,
        support_counts: np.ndarray,
    ) -> torch.Tensor:
        """Role-Balanced Supervision (RBS) with Co-Answer Set Supervision (CSS) (Eq. 14)."""
        role_labels = _endpoint_role_groups(queries, targets, support_counts)
        if self.use_css:
            per_row = co_answer_set_nll(F.log_softmax(scores, dim=1), queries, targets)
        else:
            per_row = F.cross_entropy(scores, targets, reduction="none")

        parts = []
        for group in range(4):
            mask = torch.as_tensor(role_labels == group, device=scores.device)
            if bool(mask.any()):
                parts.append(per_row[mask].mean())
        return torch.stack(parts).mean() if parts else scores.sum() * 0.0

    def compute_loss(
        self,
        scores: torch.Tensor,
        targets: torch.Tensor,
        queries: torch.Tensor,
        support_counts: np.ndarray,
    ) -> torch.Tensor:
        """Compute Debiased Balanced Supervision objective L_II (Eq. 12-16)."""
        if self.train_support_bias is not None:
            sc = torch.as_tensor(support_counts, dtype=torch.long, device=scores.device)
            cand_strata = _support_stratum_indices(sc)
            anchored_bias = self.train_support_bias - self.train_support_bias[4]
            train_scores = scores + anchored_bias[cand_strata][None, :]
        else:
            train_scores = scores

        loss_sup = self.support_stratified_loss(train_scores, targets, support_counts)
        if self.use_rbs:
            loss_role = self.role_balanced_loss(train_scores, queries, targets, support_counts)
            total = 0.5 * (loss_sup + loss_role)
        else:
            loss_role = train_scores.sum() * 0.0
            total = loss_sup

        loss_align_val = 0.0
        if self.align_weight > 0.0 and self._last_residual is not None:
            is_zero = torch.as_tensor(np.asarray(support_counts) == 0, device=scores.device)
            is_obs = ~is_zero
            if bool(is_zero.any()) and bool(is_obs.any()):
                r = self._last_residual
                loss_align = (r[:, is_zero].mean(dim=1) - r[:, is_obs].mean(dim=1)).square().mean()
                loss_align_val = float(loss_align.detach())
                total = total + self.align_weight * loss_align

        self.last_loss_components = {
            "loss_sup": float(loss_sup.detach()),
            "loss_role": float(loss_role.detach()),
            "loss_align": loss_align_val,
        }
        return total
