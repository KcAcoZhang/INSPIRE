"""Chronological TKG dataset loading, interaction-chain construction, and stream iteration.

Datasets follow the TransFIR / AdaTKG directory layout under ``data/<DATASET>/``:
  - entity2id.txt
  - relation2id.txt
  - train.txt, valid.txt, test.txt
  - <DATASET>_Bert_Entity_Embedding.npy
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

HISTORY_ORDER_TRANSFIR = "transfir"
HISTORY_ORDER_CANONICAL = "canonical"
HISTORY_ORDERS = (HISTORY_ORDER_TRANSFIR, HISTORY_ORDER_CANONICAL)

SPLIT_RATIOS = {
    10: (0.8, 0.1, 0.1),
    30: (0.5, 0.2, 0.3),
    50: (0.3, 0.2, 0.5),
    70: (0.2, 0.1, 0.7),
}


@dataclass
class TemporalGraphData:
    """Chronologically partitioned temporal knowledge graph."""

    name: str
    num_entities: int
    num_relations: int
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    times: np.ndarray
    train_times: np.ndarray
    valid_times: np.ndarray
    test_times: np.ndarray
    split_ratios: tuple[float, float, float]


def _read_id_dictionary(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                mapping[int(parts[1])] = parts[0]
    return mapping


def _read_quadruples(path: Path) -> np.ndarray:
    rows: list[list[int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                rows.append([int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 4)


def load_temporal_graph(
    dataset: str,
    data_root: str | Path = "data",
    split_ratio_key: int = 30,
) -> TemporalGraphData:
    """Load and chronologically split a TKG benchmark into train/valid/test intervals.

    Default ``split_ratio_key=30`` uses the standard 50% / 20% / 30% chronological
    partition of TransFIR and AdaTKG.
    """
    if split_ratio_key not in SPLIT_RATIOS:
        raise ValueError(f"Unsupported split_ratio_key={split_ratio_key}; choose from {sorted(SPLIT_RATIOS)}")

    dataset_dir = Path(data_root) / dataset
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. "
            "Please download datasets from TransFIR (https://github.com/zhaodazhuang2333/TransFIR) "
            "and place them under data/<DATASET>/."
        )

    entity_dict = _read_id_dictionary(dataset_dir / "entity2id.txt")
    relation_dict = _read_id_dictionary(dataset_dir / "relation2id.txt")
    raw_train = _read_quadruples(dataset_dir / "train.txt")
    raw_valid = _read_quadruples(dataset_dir / "valid.txt")
    raw_test = _read_quadruples(dataset_dir / "test.txt")

    all_facts = np.concatenate([raw_train, raw_valid, raw_test], axis=0)
    ratios = SPLIT_RATIOS[split_ratio_key]
    times = np.unique(all_facts[:, 3])

    n_train = int(len(times) * ratios[0])
    n_train_val = int(len(times) * (ratios[0] + ratios[1]))
    train_times = times[:n_train]
    valid_times = times[n_train:n_train_val]
    test_times = times[n_train_val:]

    train_facts = all_facts[all_facts[:, 3] <= train_times[-1]]
    valid_facts = all_facts[(all_facts[:, 3] > train_times[-1]) & (all_facts[:, 3] <= valid_times[-1])]
    test_facts = all_facts[(all_facts[:, 3] > valid_times[-1]) & (all_facts[:, 3] <= test_times[-1])]

    return TemporalGraphData(
        name=dataset,
        num_entities=len(entity_dict),
        num_relations=len(relation_dict),
        train=train_facts,
        valid=valid_facts,
        test=test_facts,
        times=times,
        train_times=train_times,
        valid_times=valid_times,
        test_times=test_times,
        split_ratios=ratios,
    )


def add_inverse_facts(facts: np.ndarray, num_relations: int) -> np.ndarray:
    """Append inverse quadruples (o, r + R, s, t) for bidirectional ranking."""
    inverse = facts[:, [2, 1, 0, 3]].copy()
    inverse[:, 1] += int(num_relations)
    return np.concatenate([facts, inverse], axis=0)


class SnapshotDataset(Dataset):
    """Timestamp-indexed view over directed TKG quadruples."""

    def __init__(self, directed_facts: np.ndarray):
        self.triples = directed_facts
        self.times = np.unique(directed_facts[:, 3])

    def __len__(self) -> int:
        return len(self.times)

    def __getitem__(self, idx: int) -> torch.Tensor:
        t = self.times[idx]
        return torch.tensor(self.triples[self.triples[:, 3] == t], dtype=torch.long)


class OnDemandHistoryIndex:
    """On-demand one-hop local interaction-chain index (14-snapshot window, cap 150).

    Materializes only the chains required at the active timestamp without requiring
    multi-gigabyte precomputed pickle caches.
    """

    def __init__(
        self,
        directed_facts: np.ndarray,
        times: np.ndarray,
        num_entities: int,
        window_snapshots: int = 14,
        history_cap: int = 150,
        history_order: str = HISTORY_ORDER_TRANSFIR,
    ):
        if history_order not in HISTORY_ORDERS:
            raise ValueError(f"history_order must be one of {HISTORY_ORDERS}, got {history_order!r}")
        self.history_order = history_order
        self.times = np.asarray(times, dtype=np.int64)
        self.window = int(window_snapshots)
        self.cap = int(history_cap)
        self.num_entities = int(num_entities)

        facts = np.asarray(directed_facts, dtype=np.int64)
        order = np.argsort(facts[:, 0], kind="stable")
        grouped = facts[order]
        bounds = np.searchsorted(grouped[:, 0], np.arange(self.num_entities + 1))

        self.by_entity: list[np.ndarray] = []
        for entity in range(self.num_entities):
            raw = grouped[bounds[entity] : bounds[entity + 1]]
            if self.history_order == HISTORY_ORDER_CANONICAL:
                ids = np.lexsort((raw[:, 2], raw[:, 1], raw[:, 0], raw[:, 3]))
            else:
                # Matches the released TransFIR / AdaTKG history preprocessor ordering.
                ids = np.argsort(raw[:, 3])
            self.by_entity.append(raw[ids])

        self._cached_time_idx: int | None = None
        self._cache: dict[int, np.ndarray] = {}

    def get_chain(self, time_idx: int, entity: int) -> np.ndarray:
        time_idx, entity = int(time_idx), int(entity)
        if time_idx != self._cached_time_idx:
            self._cached_time_idx = time_idx
            self._cache = {}
        if entity not in self._cache:
            raw = self.by_entity[entity]
            before = raw[raw[:, 3] < self.times[time_idx]]
            if time_idx >= self.window:
                before = before[before[:, 3] >= self.times[time_idx - self.window]]
            self._cache[entity] = before[-self.cap :]
        return self._cache[entity]

    def for_snapshot(self, time_idx: int, triples: np.ndarray | torch.Tensor) -> "SnapshotHistoryView":
        return SnapshotHistoryView(self, time_idx, triples)


class SnapshotHistoryView(Sequence):
    """Row-aligned lazy history view for a single timestamp snapshot."""

    def __init__(self, index: OnDemandHistoryIndex, time_idx: int, triples: np.ndarray | torch.Tensor):
        self.index = index
        self.time_idx = int(time_idx)
        self.triples = np.asarray(triples)

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {"one_hop_chain": self.index.get_chain(self.time_idx, int(self.triples[idx, 0]))}


def build_history_store(
    dataset: str,
    directed_facts: np.ndarray,
    times: np.ndarray,
    num_entities: int,
    data_root: str | Path = "data",
    window_snapshots: int = 14,
    history_backend: str = "ondemand",
    history_order: str = HISTORY_ORDER_TRANSFIR,
    history_cache: str | Path | None = None,
) -> tuple[str, OnDemandHistoryIndex | dict]:
    """Construct either an on-demand history index (recommended) or load a pickle cache."""
    if history_backend == "ondemand":
        index = OnDemandHistoryIndex(
            directed_facts=directed_facts,
            times=times,
            num_entities=num_entities,
            window_snapshots=window_snapshots,
            history_cap=150,
            history_order=history_order,
        )
        return "ondemand", index
    if history_backend == "pickle":
        if history_order != HISTORY_ORDER_TRANSFIR:
            raise ValueError("Pickle caches only support history_order='transfir'; use 'ondemand' for canonical.")
        cache_path = Path(history_cache) if history_cache else Path(data_root) / dataset / f"{dataset}_T_{window_snapshots}.pkl"
        with cache_path.open("rb") as stream:
            return "pickle", pickle.load(stream)
    raise ValueError(f"Unsupported history_backend={history_backend!r}; choose 'ondemand' or 'pickle'.")


def save_history_pickle(
    dataset: str,
    data_root: str | Path = "data",
    window_snapshots: int = 14,
    history_order: str = HISTORY_ORDER_TRANSFIR,
    output: str | Path | None = None,
) -> Path:
    """Optionally materialize a precomputed one-hop history pickle cache."""
    from tqdm import tqdm

    graph = load_temporal_graph(dataset, data_root=data_root)
    all_facts = np.concatenate([graph.train, graph.valid, graph.test], axis=0)
    directed = add_inverse_facts(all_facts, graph.num_relations)
    index = OnDemandHistoryIndex(
        directed_facts=directed,
        times=graph.times,
        num_entities=graph.num_entities,
        window_snapshots=window_snapshots,
        history_cap=150,
        history_order=history_order,
    )
    payload = {}
    for t_idx in tqdm(range(len(graph.times)), desc=f"Building history cache ({dataset})"):
        snapshot = directed[directed[:, 3] == graph.times[t_idx]]
        view = index.for_snapshot(t_idx, snapshot)
        payload[t_idx] = {row_idx: view[row_idx] for row_idx in range(len(view))}

    suffix = "" if history_order == HISTORY_ORDER_TRANSFIR else f".{history_order}"
    out_path = Path(output) if output else Path(data_root) / dataset / f"{dataset}_T_{window_snapshots}{suffix}.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as stream:
        pickle.dump(payload, stream)
    return out_path


class TemporalGraphStream:
    """Chronological stream runner pairing a frozen Stage I predictor with Stage II evaluation.

    Maintains strict-past entity support counts (counting distinct original facts once,
    including self-loops once) and yields complete directional batches per timestamp.
    """

    def __init__(
        self,
        graph: TemporalGraphData,
        predictor: torch.nn.Module,
        embeddings: dict[str, torch.Tensor],
        max_chain_length: int,
        device: torch.device,
        data_root: str | Path = "data",
        window_snapshots: int = 14,
        history_backend: str = "ondemand",
        history_order: str = HISTORY_ORDER_TRANSFIR,
        history_cache: str | Path | None = None,
    ):
        self.graph = graph
        self.name = graph.name
        self.num_entities = graph.num_entities
        self.num_relations = graph.num_relations
        self.train_facts = graph.train
        self.valid_facts = graph.valid
        self.test_facts = graph.test
        self.times = graph.times
        self.device = device
        self.predictor = predictor
        self.embeddings = embeddings
        self.max_chain_length = int(max_chain_length)
        self.entity_text = embeddings["entity_embedding"].detach()
        self.relation_embeddings = embeddings["relation_embedding"].detach()

        all_facts = np.concatenate([self.train_facts, self.valid_facts, self.test_facts], axis=0)
        directed = add_inverse_facts(all_facts, self.num_relations)
        self.snapshots = SnapshotDataset(directed)

        n_train = len(graph.train_times)
        n_train_val = n_train + len(graph.valid_times)
        # Matches the standard TransFIR/AdaTKG evaluation range (excluding the final 2 test timestamps).
        self.split_ranges = {
            "train": range(n_train),
            "validation": range(n_train, n_train_val),
            "test": range(n_train_val, max(n_train_val, len(self.times) - 2)),
        }

        self.history_backend, self.histories = build_history_store(
            dataset=self.name,
            directed_facts=directed,
            times=self.times,
            num_entities=self.num_entities,
            data_root=data_root,
            window_snapshots=window_snapshots,
            history_backend=history_backend,
            history_order=history_order,
            history_cache=history_cache,
        )
        self.support_counts = np.zeros(self.num_entities, dtype=np.int64)
        self.current_time = -1
        self.current_time_index = -1
        self.reset("train")

    def expected_rows(self, split: str) -> int:
        split = "validation" if split == "valid" else split
        allowed_times = self.times[list(self.split_ranges[split])]
        facts = (
            self.train_facts
            if split == "train"
            else (self.valid_facts if split == "validation" else self.test_facts)
        )
        return int(np.isin(facts[:, 3], allowed_times).sum()) * 2

    def _prefix_facts(self, split: str) -> np.ndarray:
        if split == "train":
            return np.empty((0, 4), dtype=np.int64)
        if split in ("valid", "validation"):
            return self.train_facts
        if split == "test":
            return np.concatenate([self.train_facts, self.valid_facts], axis=0)
        raise ValueError(f"Unknown split: {split}")

    def reset(self, split: str) -> None:
        self.predictor.eval()
        self.predictor.reset_memory()
        self.support_counts = np.zeros(self.num_entities, dtype=np.int64)
        self.current_time = -1
        self.current_time_index = -1
        self.observe_support_counts(self._prefix_facts(split))

    def observe_support_counts(self, facts: np.ndarray) -> None:
        if len(facts) == 0:
            return
        src, _, dst, _ = np.asarray(facts, dtype=np.int64).T
        np.add.at(self.support_counts, src, 1)
        np.add.at(self.support_counts, dst[dst != src], 1)

    def commit_timestamp(self, facts: np.ndarray) -> None:
        """Advance strict-past support counts and Stage I entity memory after scoring."""
        self.observe_support_counts(facts)
        self.predictor.advance_time()

    def iter_timestamps(
        self, split: str
    ) -> Iterator[tuple[int, list[tuple[torch.Tensor, torch.Tensor, list[np.ndarray], torch.Tensor]], np.ndarray]]:
        split = "validation" if split == "valid" else split
        for t_idx in self.split_ranges[split]:
            snapshot = self.snapshots[t_idx]
            timestamp = int(snapshot[0, 3])
            self.current_time = timestamp
            self.current_time_index = t_idx
            half = len(snapshot) // 2
            batches = []
            for start, end in ((0, half), (half, len(snapshot))):
                chains = []
                for row_idx in range(start, end):
                    if self.history_backend == "ondemand":
                        chain = self.histories.get_chain(t_idx, int(snapshot[row_idx, 0]))
                    else:
                        entry = self.histories[t_idx][row_idx]
                        chain = np.asarray(entry["one_hop_chain"] if isinstance(entry, dict) else entry).reshape(-1, 4)
                    if len(chain) and (chain[:, 3] >= timestamp).any():
                        raise ValueError("Interaction history contains current or future timestamps")
                    chains.append(chain[chain[:, 3] < timestamp])
                triples = snapshot[start:end]
                queries = triples[:, [0, 1, 3]]
                targets = triples[:, 2].to(self.device)
                batches.append((queries, targets, chains, triples))
            yield timestamp, batches, snapshot[:half].numpy()

    @torch.no_grad()
    def score_with_predictor(
        self,
        queries: torch.Tensor,
        chains: list[np.ndarray],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the frozen Stage I predictor to obtain full-catalog log scores z_theta and query vectors q_theta."""
        from model import encode_interaction_chains, select_topk_chain_by_relation

        dummy_triples = torch.zeros((len(queries), 4), dtype=torch.long)
        dummy_triples[:, 0] = queries[:, 0]
        dummy_triples[:, 1] = queries[:, 1]
        dummy_triples[:, 3] = queries[:, 2]

        packed = np.full((len(queries), self.max_chain_length, 4), -1.0, dtype=np.float64)
        for idx, chain in enumerate(chains):
            if len(chain) > self.max_chain_length:
                topk_idx = select_topk_chain_by_relation(
                    dummy_triples[idx, 1],
                    chain[:, 1],
                    self.embeddings["relation_embedding"],
                    topk=self.max_chain_length,
                )
                chain = chain[topk_idx.squeeze().detach().cpu().numpy()]
            if len(chain) > 0:
                packed[idx, : len(chain), :4] = chain
                packed[idx, : len(chain), 3] = int(queries[idx, 2]) - packed[idx, : len(chain), 3]

        chain_tensor = torch.tensor(packed, device=self.device)
        chain_emb, chain_mask = encode_interaction_chains(
            dummy_triples[:, 0], chain_tensor, self.embeddings, self.predictor
        )
        log_scores, _, query_repr = self.predictor(
            dummy_triples.to(self.device),
            chain_emb,
            chain_mask,
            self.embeddings,
            return_query_repr=True,
        )
        return log_scores, query_repr.detach()
