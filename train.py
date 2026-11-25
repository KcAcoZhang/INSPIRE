"""Training and evaluation pipelines for INSPIRE (Stage I Predictor and Stage II Evidence Adapter)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from data import (
    HISTORY_ORDER_TRANSFIR,
    SnapshotDataset,
    TemporalGraphStream,
    add_inverse_facts,
    build_history_store,
    load_temporal_graph,
)
from metrics import (
    compute_ranks,
    evaluate_emerging_answer_cohort,
    evaluate_role_metrics,
)
from model import (
    EvidenceAdapter,
    SharedPatternPredictor,
    compute_train_prior_log_odds,
    encode_interaction_chains,
    initialize_external_embeddings,
    select_topk_chain_by_relation,
)
from utils import get_device, read_json, set_random_seed, sha256_file, write_json

# Dataset-specific Stage I hyperparameters from Table 2 of the paper.
DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    "ICEWS14": {"hidden_dim": 768, "num_layers": 3, "num_codes": 50, "max_length": 30, "qsm_rate": 0.2, "csm_rate": 0.5},
    "ICEWS18": {"hidden_dim": 768, "num_layers": 2, "num_codes": 50, "max_length": 15, "qsm_rate": 0.2, "csm_rate": 0.5},
    "ICEWS05-15": {"hidden_dim": 1024, "num_layers": 3, "num_codes": 30, "max_length": 10, "qsm_rate": 0.4, "csm_rate": 0.25},
    "GDELT": {"hidden_dim": 768, "num_layers": 3, "num_codes": 100, "max_length": 30, "qsm_rate": 0.2, "csm_rate": 0.0},
}


def _configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"inspire.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def _prepare_batch_chains(
    snapshot: torch.Tensor,
    history_backend: str,
    histories: Any,
    time_idx: int,
    start: int,
    end: int,
    embeddings: dict[str, torch.Tensor],
    predictor: SharedPatternPredictor,
    max_length: int,
    device: torch.device,
    qsm_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack and project one-hop interaction chains for a directional batch."""
    batch_size = end - start
    packed = np.full((batch_size, max_length, 4), -1.0, dtype=np.float64)
    relation_emb = embeddings["relation_embedding"]

    for local_idx in range(batch_size):
        row_idx = start + local_idx
        if qsm_mask is not None and qsm_mask[local_idx]:
            continue  # Query-Side Masking (QSM): empty chain to simulate unseen query head.
        if history_backend == "ondemand":
            chain = histories.get_chain(time_idx, int(snapshot[row_idx, 0]))
        else:
            entry = histories[time_idx][row_idx]
            chain = np.asarray(entry["one_hop_chain"] if isinstance(entry, dict) else entry).reshape(-1, 4)
        if len(chain) > max_length:
            topk_idx = select_topk_chain_by_relation(
                snapshot[row_idx, 1], chain[:, 1], relation_emb, topk=max_length
            )
            chain = chain[topk_idx.squeeze().detach().cpu().numpy()]
        if len(chain) > 0:
            packed[local_idx, : len(chain), :4] = chain
            packed[local_idx, : len(chain), 3] = int(snapshot[row_idx, 3]) - packed[local_idx, : len(chain), 3]

    heads = snapshot[start:end, 0]
    return encode_interaction_chains(heads, torch.tensor(packed, device=device), embeddings, predictor)


def _is_better_adapter(new_metrics: dict[str, Any], old_metrics: dict[str, Any] | None) -> bool:
    """Validation selection rule: Emerging MRR, breaking 1e-6 ties on Answer-new and Both-new."""
    if old_metrics is None:
        return True
    for key in ("emerging", "answer_new", "both_new"):
        a = -1.0 if new_metrics.get(key) is None else new_metrics[key]["mrr"]
        b = -1.0 if old_metrics.get(key) is None else old_metrics[key]["mrr"]
        if abs(a - b) > 1e-6:
            return a > b
    return False


# ==============================================================================
# Stage I: Train Availability-Aware Shared-Pattern Predictor
# ==============================================================================


def train_predictor(args: Any) -> dict[str, Any]:
    """Train Stage I SharedPatternPredictor and export a reproducible manifest."""
    out_dir = Path(args.out).resolve()
    if (out_dir / "manifest.json").exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing predictor run: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _configure_logger(out_dir / "train.log")

    set_random_seed(args.seed)
    device = get_device(args.gpu)
    logger.info("Stage I (Shared-Pattern Predictor) | dataset=%s | device=%s", args.dataset, device)

    graph = load_temporal_graph(args.dataset, data_root=args.data_root, split_ratio_key=args.split_ratio)
    all_facts = np.concatenate([graph.train, graph.valid, graph.test], axis=0)
    directed = add_inverse_facts(all_facts, graph.num_relations)
    snapshots = SnapshotDataset(directed)

    history_backend, histories = build_history_store(
        dataset=args.dataset,
        directed_facts=directed,
        times=graph.times,
        num_entities=graph.num_entities,
        data_root=args.data_root,
        window_snapshots=args.window_snapshots,
        history_backend=args.history_backend,
        history_order=args.history_order,
        history_cache=args.history_cache,
    )

    text_path = Path(args.data_root) / args.dataset / f"{args.dataset}_Bert_Entity_Embedding.npy"
    if not text_path.is_file():
        raise FileNotFoundError(
            f"Entity text embeddings not found: {text_path}. "
            "Obtain them from TransFIR or run `python main.py extract-text --dataset ...`."
        )

    embeddings = initialize_external_embeddings(
        str(text_path), graph.num_entities, graph.num_relations, args.hidden_dim, device
    )
    predictor = SharedPatternPredictor(
        num_entities=graph.num_entities,
        num_relations=graph.num_relations,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_codes=args.num_codes,
        dropout=args.dropout,
        text_embedding_path=str(text_path),
        text_dim=int(embeddings["entity_embedding"].shape[1]),
        codebook_loss_weight=args.codebook_loss_weight,
        readout_scope=args.readout_scope,
    ).to(device)

    set_random_seed(args.seed)
    trainable_params = list(predictor.parameters()) + [
        embeddings["relation_embedding"],
        embeddings["missing_embedding"],
    ]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    n_train = len(graph.train_times)
    stream = TemporalGraphStream(
        graph=graph,
        predictor=predictor,
        embeddings=embeddings,
        max_chain_length=args.max_length,
        device=device,
        data_root=args.data_root,
        window_snapshots=args.window_snapshots,
        history_backend=history_backend,
        history_order=args.history_order,
        history_cache=args.history_cache,
    )

    model_path = out_dir / "predictor.pt"
    emb_path = out_dir / "embeddings.pt"
    best_val_mrr = -1.0
    best_epoch = -1
    stale = 0
    history_log: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        predictor.train()
        predictor.reset_memory()
        epoch_loss = 0.0
        steps = 0

        for t_idx in tqdm(range(n_train), desc=f"Stage I Epoch {epoch}", leave=False):
            snapshot = snapshots[t_idx]
            half = len(snapshot) // 2
            for start, end in ((0, half), (half, len(snapshot))):
                qsm_mask = None
                if args.qsm_rate > 0.0:
                    qsm_mask = np.random.rand(end - start) < args.qsm_rate
                chain_emb, chain_mask = _prepare_batch_chains(
                    snapshot=snapshot,
                    history_backend=history_backend,
                    histories=histories,
                    time_idx=t_idx,
                    start=start,
                    end=end,
                    embeddings=embeddings,
                    predictor=predictor,
                    max_length=args.max_length,
                    device=device,
                    qsm_mask=qsm_mask,
                )
                triples = snapshot[start:end].to(device)
                _, loss = predictor(
                    triples,
                    chain_emb,
                    chain_mask,
                    embeddings,
                    qsm_mask=(torch.as_tensor(qsm_mask, device=device) if qsm_mask is not None else None),
                    csm_rate=args.csm_rate,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                epoch_loss += float(loss.detach())
                steps += 1
            predictor.advance_time()

        val_metrics, _ = evaluate_stream(adapter=None, stream=stream, split="validation", reset=True)
        val_emerging = val_metrics["emerging"]["mrr"]
        elapsed = time.perf_counter() - t0
        improved = val_emerging > best_val_mrr
        if improved:
            best_val_mrr = val_emerging
            best_epoch = epoch
            stale = 0
            torch.save(predictor.clean_state_dict(), model_path)
            torch.save({k: v.detach().cpu().clone() for k, v in embeddings.items()}, emb_path)
        else:
            stale += 1

        logger.info(
            "Epoch %d | train_loss=%.4f | val_emerging_mrr=%.6f | best=%.6f (ep %d) | %.1fs",
            epoch,
            epoch_loss / max(1, steps),
            val_emerging,
            best_val_mrr,
            best_epoch,
            elapsed,
        )
        history_log.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / max(1, steps),
                "validation": val_metrics,
                "improved": improved,
                "best_epoch": best_epoch,
                "seconds": elapsed,
            }
        )
        write_json(out_dir / "history.json", history_log)
        if stale > args.patience:
            logger.info("Early stopping triggered after %d non-improving epochs.", stale)
            break

    # Final validation & test evaluation with the selected checkpoint.
    predictor.load_state_dict(torch.load(model_path, map_location=device), strict=True)
    loaded_emb = {k: v.to(device) for k, v in torch.load(emb_path, map_location=device).items()}
    stream.embeddings = loaded_emb
    stream.entity_text = loaded_emb["entity_embedding"].detach()
    stream.relation_embeddings = loaded_emb["relation_embedding"].detach()

    val_metrics, _ = evaluate_stream(
        adapter=None, stream=stream, split="validation", out_dir=out_dir / "validation_eval", reset=True
    )
    test_metrics = None
    if not args.skip_test:
        test_metrics, _ = evaluate_stream(
            adapter=None,
            stream=stream,
            split="test",
            out_dir=out_dir / "test_eval",
            reset=args.reset_test_memory,
        )
        logger.info(
            "Test (INSPIRE w/o EA) | Emerging MRR=%.4f | Answer-new=%.4f | Query-new=%.4f | Both-new=%.4f",
            test_metrics["emerging"]["mrr"],
            test_metrics["answer_new"]["mrr"],
            test_metrics["query_new"]["mrr"],
            test_metrics["both_new"]["mrr"] if test_metrics["both_new"] else -1.0,
        )

    manifest = {
        "format": "inspire_predictor_v1",
        "dataset": args.dataset,
        "selected_epoch": best_epoch,
        "epochs_completed": len(history_log),
        "checkpoint": str(model_path),
        "embeddings": str(emb_path),
        "checkpoint_sha256": sha256_file(model_path),
        "embeddings_sha256": sha256_file(emb_path),
        "history_order": args.history_order,
        "window_snapshots": args.window_snapshots,
        "split_ratio": args.split_ratio,
        "reset_test_memory": bool(args.reset_test_memory),
        "config": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_codes": args.num_codes,
            "max_length": args.max_length,
            "dropout": args.dropout,
            "text_dim": int(loaded_emb["entity_embedding"].shape[1]),
            "codebook_loss_weight": args.codebook_loss_weight,
            "readout_scope": args.readout_scope,
            "qsm_rate": args.qsm_rate,
            "csm_rate": args.csm_rate,
            "seed": args.seed,
        },
        "validation": val_metrics,
        "test": test_metrics,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


# ==============================================================================
# Shared Stream Loader & Evaluator
# ==============================================================================


def load_frozen_predictor_stream(
    manifest_path: str | Path,
    dataset: str | None,
    data_root: str | Path,
    gpu: int,
    history_backend: str = "ondemand",
    history_cache: str | Path | None = None,
) -> tuple[TemporalGraphStream, dict[str, Any]]:
    """Load a frozen Stage I SharedPatternPredictor from its manifest."""
    manifest = read_json(manifest_path)
    ds_name = manifest["dataset"]
    if dataset is not None and ds_name != dataset:
        raise ValueError(f"Manifest dataset ({ds_name}) does not match requested dataset ({dataset})")

    device = get_device(gpu)
    graph = load_temporal_graph(ds_name, data_root=data_root, split_ratio_key=manifest.get("split_ratio", 30))
    cfg = manifest["config"]
    text_path = Path(data_root) / ds_name / f"{ds_name}_Bert_Entity_Embedding.npy"

    predictor = SharedPatternPredictor(
        num_entities=graph.num_entities,
        num_relations=graph.num_relations,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        num_codes=cfg["num_codes"],
        dropout=cfg["dropout"],
        text_embedding_path=str(text_path),
        text_dim=cfg["text_dim"],
        codebook_loss_weight=cfg.get("codebook_loss_weight", 0.1),
        readout_scope=cfg.get("readout_scope", "full_catalog"),
    ).to(device)

    ckpt_path = Path(manifest["checkpoint"])
    emb_path = Path(manifest["embeddings"])
    predictor.load_state_dict(torch.load(ckpt_path, map_location=device), strict=True)
    embeddings = {k: v.to(device) for k, v in torch.load(emb_path, map_location=device).items()}

    for param in predictor.parameters():
        param.requires_grad_(False)
    for tensor in embeddings.values():
        tensor.requires_grad_(False)
    predictor.eval()
    predictor.reset_memory()

    stream = TemporalGraphStream(
        graph=graph,
        predictor=predictor,
        embeddings=embeddings,
        max_chain_length=cfg["max_length"],
        device=device,
        data_root=data_root,
        window_snapshots=manifest.get("window_snapshots", 14),
        history_backend=history_backend,
        history_order=manifest.get("history_order", HISTORY_ORDER_TRANSFIR),
        history_cache=history_cache,
    )
    return stream, manifest


@torch.no_grad()
def evaluate_stream(
    adapter: EvidenceAdapter | None,
    stream: TemporalGraphStream,
    split: str,
    out_dir: str | Path | None = None,
    reset: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run chronological raw full-catalog evaluation for INSPIRE or INSPIRE w/o EA."""
    if adapter is not None:
        adapter.eval()
    if reset:
        stream.reset(split)
        if adapter is not None:
            adapter.reset(stream.train_facts, stream.valid_facts, split)

    buckets: dict[str, list[np.ndarray]] = {
        "triples": [],
        "ranks": [],
        "predictor_ranks": [],
        "source_count": [],
        "target_count": [],
        "covered": [],
    }
    for timestamp, batches, facts in stream.iter_timestamps(split):
        if adapter is not None:
            adapter.before_timestamp(timestamp)
        for queries, targets, chains, triples in batches:
            z_scores, q_repr = stream.score_with_predictor(queries, chains)
            if adapter is None:
                final_scores = z_scores
            else:
                final_scores = adapter(z_scores, q_repr, queries, stream.entity_text, timestamp)
            if final_scores.shape != z_scores.shape or not bool(torch.isfinite(final_scores).all()):
                raise RuntimeError("Encountered non-finite or malformed candidate scores")

            tr_np = triples.cpu().numpy()
            buckets["triples"].append(tr_np)
            buckets["ranks"].append(compute_ranks(final_scores, targets).cpu().numpy())
            buckets["predictor_ranks"].append(compute_ranks(z_scores, targets).cpu().numpy())
            buckets["source_count"].append(stream.support_counts[tr_np[:, 0]].copy())
            buckets["target_count"].append(stream.support_counts[tr_np[:, 2]].copy())
            buckets["covered"].append(np.isin(tr_np[:, 2], tr_np[:, 0]))

        if adapter is not None:
            adapter.observe(facts)
        stream.commit_timestamp(facts)

    arrays = {k: np.concatenate(v) for k, v in buckets.items()}
    assert len(arrays["ranks"]) == stream.expected_rows(split)

    role_metrics = evaluate_role_metrics(arrays)
    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target_dir / "ranks_and_triples.npz", **arrays)
        pred_arrays = dict(arrays, ranks=arrays["predictor_ranks"])
        cohort = evaluate_emerging_answer_cohort(
            arrays,
            stream.num_entities,
            stream.train_facts,
            stream.valid_facts,
            stream.test_facts,
            split=split,
        )
        write_json(
            target_dir / "evaluation_summary.json",
            {
                "split": split,
                "rows": int(len(arrays["ranks"])),
                "role_metrics": role_metrics,
                "predictor_role_metrics": evaluate_role_metrics(pred_arrays),
                "emerging_answer_cohort": cohort,
            },
        )
    return role_metrics, arrays


# ==============================================================================
# Stage II: Train Correlated Individual Evidence Adapter (EA)
# ==============================================================================


def train_adapter(args: Any) -> dict[str, Any]:
    """Train Stage II EvidenceAdapter on top of a frozen Stage I SharedPatternPredictor."""
    out_dir = Path(args.out).resolve()
    if (out_dir / "results_summary.json").exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing adapter run: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _configure_logger(out_dir / "train.log")

    torch.set_num_threads(args.threads)
    stream, predictor_manifest = load_frozen_predictor_stream(
        manifest_path=args.predictor_manifest,
        dataset=args.dataset,
        data_root=args.data_root,
        gpu=args.gpu,
        history_backend=args.history_backend,
        history_cache=args.history_cache,
    )
    logger.info("Stage II (Evidence Adaptation, EA) | dataset=%s | device=%s", stream.name, stream.device)

    use_rbs = not args.disable_rbs
    use_css = not args.disable_css
    use_train_bias = not args.disable_train_bias
    weighting = "independent" if args.disable_cew else "correlated"
    evidence_scope = "window" if args.disable_lre else "full_prefix"

    prior_stats = compute_train_prior_log_odds(stream, use_rbs=use_rbs) if use_train_bias else None

    set_random_seed(args.seed)
    adapter = EvidenceAdapter(
        entity_text=stream.entity_text,
        relation_embeddings=stream.relation_embeddings,
        num_relations=stream.num_relations,
        times=stream.times,
        latent_dim=args.latent_dim,
        evidence_cap=args.evidence_cap,
        gamma=args.gamma,
        weighting=weighting,
        evidence_scope=evidence_scope,
        window_snapshots=args.window_snapshots,
        use_rbs=use_rbs,
        use_css=use_css,
        use_train_bias=use_train_bias,
        align_weight=args.align_weight,
        init_log_odds=None if prior_stats is None else prior_stats["log_odds"],
    ).to(stream.device)

    logger.info(
        "Adapter config | weighting=%s | scope=%s | RBS=%s | CSS=%s | train_bias=%s | align=%.3f | params=%d",
        weighting,
        evidence_scope,
        use_rbs,
        use_css,
        use_train_bias,
        args.align_weight,
        adapter.inference_parameter_count(),
    )

    if adapter.train_support_bias is not None:
        base_params = [p for name, p in adapter.named_parameters() if name != "train_support_bias"]
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": [adapter.train_support_bias], "lr": args.bias_lr, "weight_decay": 0.0},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_path = out_dir / "adapter.pt"
    best_val, _ = evaluate_stream(adapter, stream, "validation", out_dir=out_dir / "initial_validation")
    best_epoch = 0
    stale = 0
    torch.save(adapter.state_dict(), ckpt_path)
    history_log: list[dict[str, Any]] = [{"epoch": 0, "validation": best_val}]
    write_json(out_dir / "history.json", history_log)
    logger.info("Epoch 0 (init) | val_emerging_mrr=%.6f", best_val["emerging"]["mrr"])

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        adapter.train()
        stream.reset("train")
        adapter.reset(stream.train_facts, stream.valid_facts, "train")

        loss_sum = 0.0
        steps = 0
        comp_totals: dict[str, float] = {}
        for timestamp, batches, facts in stream.iter_timestamps("train"):
            adapter.before_timestamp(timestamp)
            for queries, targets, chains, _ in batches:
                z_scores, q_repr = stream.score_with_predictor(queries, chains)
                scores = adapter(z_scores, q_repr, queries, stream.entity_text, timestamp)
                loss = adapter.compute_loss(scores, targets, queries, stream.support_counts)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, timestamp {timestamp}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                steps += 1
                loss_sum += float(loss.detach())
                for k, v in adapter.last_loss_components.items():
                    comp_totals[k] = comp_totals.get(k, 0.0) + v
            adapter.observe(facts)
            stream.commit_timestamp(facts)

        val_metrics, _ = evaluate_stream(adapter, stream, "validation", reset=True)
        improved = _is_better_adapter(val_metrics, best_val)
        if improved:
            best_val = val_metrics
            best_epoch = epoch
            stale = 0
            torch.save(adapter.state_dict(), ckpt_path)
        else:
            stale += 1

        elapsed = time.perf_counter() - t0
        logger.info(
            "Epoch %d | train_loss=%.4f | val_emerging_mrr=%.6f | best=%.6f (ep %d) | %.1fs",
            epoch,
            loss_sum / max(1, steps),
            val_metrics["emerging"]["mrr"],
            best_val["emerging"]["mrr"],
            best_epoch,
            elapsed,
        )
        history_log.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(1, steps),
                "components": {k: v / max(1, steps) for k, v in comp_totals.items()},
                "validation": val_metrics,
                "improved": improved,
                "best_epoch": best_epoch,
                "seconds": elapsed,
            }
        )
        write_json(out_dir / "history.json", history_log)
        if stale > args.patience:
            logger.info("Early stopping triggered after %d non-improving epochs.", stale)
            break

    # Final evaluation using the validation-selected checkpoint (b_train discarded).
    adapter.load_state_dict(torch.load(ckpt_path, map_location=stream.device), strict=True)
    val_metrics, _ = evaluate_stream(
        adapter, stream, "validation", out_dir=out_dir / "validation_eval", reset=True
    )
    test_metrics = None
    test_cohort = None
    if not args.skip_test:
        reset_test = predictor_manifest.get("reset_test_memory", False)
        test_metrics, test_arrays = evaluate_stream(
            adapter, stream, "test", out_dir=out_dir / "test_eval", reset=reset_test
        )
        test_cohort = evaluate_emerging_answer_cohort(
            test_arrays,
            stream.num_entities,
            stream.train_facts,
            stream.valid_facts,
            stream.test_facts,
            split="test",
        )
        logger.info(
            "Test (INSPIRE) | Emerging MRR=%.4f | Answer-new=%.4f | Query-new=%.4f | "
            "Both-new=%.4f | Cohort micro=%.4f | Cohort macro=%.4f",
            test_metrics["emerging"]["mrr"],
            test_metrics["answer_new"]["mrr"],
            test_metrics["query_new"]["mrr"],
            test_metrics["both_new"]["mrr"] if test_metrics["both_new"] else -1.0,
            test_cohort["overall"]["cohort_micro_mrr"],
            test_cohort["overall"]["cohort_macro_mrr"],
        )

    summary = {
        "dataset": stream.name,
        "selected_epoch": best_epoch,
        "epochs_completed": history_log[-1]["epoch"],
        "inference_parameters": adapter.inference_parameter_count(),
        "adapter_checkpoint": str(ckpt_path),
        "predictor_manifest": str(Path(args.predictor_manifest).resolve()),
        "adapter_config": {
            "latent_dim": args.latent_dim,
            "evidence_cap": args.evidence_cap,
            "gamma": args.gamma,
            "weighting": weighting,
            "evidence_scope": evidence_scope,
            "window_snapshots": args.window_snapshots,
            "use_rbs": use_rbs,
            "use_css": use_css,
            "use_train_bias": use_train_bias,
            "align_weight": args.align_weight,
            "seed": args.seed,
        },
        "validation": val_metrics,
        "test": test_metrics,
        "test_emerging_answer_cohort": test_cohort,
    }
    write_json(out_dir / "results_summary.json", summary)
    return summary


def evaluate_checkpoint(args: Any) -> dict[str, Any]:
    """Evaluate a trained Stage I predictor (INSPIRE w/o EA) or complete INSPIRE model."""
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stream, predictor_manifest = load_frozen_predictor_stream(
        manifest_path=args.predictor_manifest,
        dataset=args.dataset,
        data_root=args.data_root,
        gpu=args.gpu,
        history_backend=args.history_backend,
        history_cache=args.history_cache,
    )

    adapter = None
    if args.adapter_checkpoint:
        cfg = (
            read_json(Path(args.adapter_checkpoint).parent / "results_summary.json")["adapter_config"]
            if (Path(args.adapter_checkpoint).parent / "results_summary.json").is_file()
            else {}
        )
        adapter = EvidenceAdapter(
            entity_text=stream.entity_text,
            relation_embeddings=stream.relation_embeddings,
            num_relations=stream.num_relations,
            times=stream.times,
            latent_dim=cfg.get("latent_dim", args.latent_dim),
            evidence_cap=cfg.get("evidence_cap", args.evidence_cap),
            gamma=cfg.get("gamma", args.gamma),
            weighting=cfg.get("weighting", "independent" if args.disable_cew else "correlated"),
            evidence_scope=cfg.get("evidence_scope", "window" if args.disable_lre else "full_prefix"),
            window_snapshots=cfg.get("window_snapshots", args.window_snapshots),
            use_rbs=cfg.get("use_rbs", not args.disable_rbs),
            use_css=cfg.get("use_css", not args.disable_css),
            use_train_bias=cfg.get("use_train_bias", not args.disable_train_bias),
            align_weight=cfg.get("align_weight", args.align_weight),
        ).to(stream.device)
        adapter.load_state_dict(torch.load(args.adapter_checkpoint, map_location=stream.device), strict=True)

    val_metrics, _ = evaluate_stream(
        adapter, stream, "validation", out_dir=out_dir / "validation_eval", reset=True
    )
    test_metrics, test_arrays = evaluate_stream(
        adapter,
        stream,
        "test",
        out_dir=out_dir / "test_eval",
        reset=predictor_manifest.get("reset_test_memory", False),
    )
    cohort = evaluate_emerging_answer_cohort(
        test_arrays,
        stream.num_entities,
        stream.train_facts,
        stream.valid_facts,
        stream.test_facts,
        split="test",
    )
    summary = {
        "dataset": stream.name,
        "mode": "INSPIRE" if adapter is not None else "INSPIRE w/o EA",
        "validation": val_metrics,
        "test": test_metrics,
        "test_emerging_answer_cohort": cohort,
    }
    write_json(out_dir / "evaluation_results.json", summary)
    return summary
