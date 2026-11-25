"""Command-line entry point for INSPIRE.

Subcommands:
  predictor      Train Stage I availability-aware shared-pattern predictor (INSPIRE w/o EA)
  adapter        Train Stage II correlated individual evidence adapter (full INSPIRE)
  evaluate       Evaluate a trained Stage I predictor or full INSPIRE checkpoint
  extract-text   Extract 768-d BERT [CLS] entity embeddings from entity2id.txt
  build-history  Optionally materialize a precomputed one-hop history pickle cache
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json

from data import HISTORY_ORDER_TRANSFIR, HISTORY_ORDERS, save_history_pickle
from model import SharedPatternPredictor
from train import DATASET_DEFAULTS, evaluate_checkpoint, train_adapter, train_predictor
from utils import extract_bert_entity_embeddings

DATASETS = ("ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="INSPIRE: Integrating Shared Patterns and Individual Evidence for Emerging Entities in TKGs",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Stage I: Availability-Aware Shared-Pattern Predictor ---
    p_pred = subparsers.add_parser("predictor", help="Train Stage I shared-pattern predictor (INSPIRE w/o EA)")
    p_pred.add_argument("--dataset", choices=DATASETS, required=True)
    p_pred.add_argument("--out", required=True, help="Output directory for checkpoints, logs, and manifest.json")
    p_pred.add_argument("--data-root", default="data", help="Root directory containing dataset folders")
    p_pred.add_argument("--gpu", type=int, default=0, help="GPU index (-1 for CPU)")
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.add_argument("--hidden-dim", type=int, default=None, help="Predictor width d_theta (dataset default if omitted)")
    p_pred.add_argument("--num-layers", type=int, default=None, help="Chain encoder layers (dataset default if omitted)")
    p_pred.add_argument("--num-heads", type=int, default=8, help="Attention heads")
    p_pred.add_argument("--num-codes", type=int, default=None, help="Behavioral codebook size (dataset default if omitted)")
    p_pred.add_argument("--max-length", type=int, default=None, help="Max interaction-chain length L_max")
    p_pred.add_argument("--dropout", type=float, default=0.1)
    p_pred.add_argument("--window-snapshots", type=int, default=14, help="Local history window in snapshots")
    p_pred.add_argument("--qsm-rate", type=float, default=None, help="Query-Side Masking (QSM) rate p_H")
    p_pred.add_argument("--csm-rate", type=float, default=None, help="Catalog-Side Masking (CSM) rate p_C")
    p_pred.add_argument(
        "--readout-scope",
        choices=SharedPatternPredictor.READOUT_SCOPES,
        default="full_catalog",
        help="Memory fusion readout: full_catalog (GMF+FCR), query_only (w/o FCR), or none (w/o GMF)",
    )
    p_pred.add_argument("--codebook-loss-weight", type=float, default=0.1, help="Codebook loss coefficient beta")
    p_pred.add_argument("--lr", type=float, default=1e-4)
    p_pred.add_argument("--weight-decay", type=float, default=1e-5)
    p_pred.add_argument("--epochs", type=int, default=1000)
    p_pred.add_argument("--patience", type=int, default=10, help="Early stopping after patience+1 stale epochs")
    p_pred.add_argument("--split-ratio", type=int, choices=(10, 30, 50, 70), default=30)
    p_pred.add_argument("--history-backend", choices=("ondemand", "pickle"), default="ondemand")
    p_pred.add_argument("--history-order", choices=HISTORY_ORDERS, default=HISTORY_ORDER_TRANSFIR)
    p_pred.add_argument("--history-cache", default=None)
    p_pred.add_argument("--reset-test-memory", action="store_true", help="Reset memory before test instead of carrying validation state")
    p_pred.add_argument("--skip-test", action="store_true", help="Skip final test evaluation")
    p_pred.add_argument("--overwrite", action="store_true")

    # --- Stage II: Correlated Individual Evidence Adaptation (EA) ---
    p_ea = subparsers.add_parser("adapter", help="Train Stage II Evidence Adapter (full INSPIRE)")
    p_ea.add_argument("--dataset", choices=DATASETS, required=True)
    p_ea.add_argument("--predictor-manifest", required=True, help="Path to Stage I manifest.json")
    p_ea.add_argument("--out", required=True, help="Output directory for adapter checkpoint and metrics")
    p_ea.add_argument("--data-root", default="data")
    p_ea.add_argument("--gpu", type=int, default=0)
    p_ea.add_argument("--seed", type=int, default=42)
    p_ea.add_argument("--threads", type=int, default=2)
    p_ea.add_argument("--latent-dim", type=int, default=64, help="Adapter latent dimension D")
    p_ea.add_argument("--evidence-cap", type=int, default=32, help="Per-entity evidence queue capacity K")
    p_ea.add_argument("--gamma", type=float, default=0.5, help="CEW correlation strength gamma")
    p_ea.add_argument("--window-snapshots", type=int, default=14, help="Window length when --disable-lre is set")
    p_ea.add_argument("--align-weight", type=float, default=0.2, help="Soft residual alignment weight lambda_align")
    p_ea.add_argument("--disable-cew", action="store_true", help="Ablation (w/o CEW): independent covariance (1+gamma)I")
    p_ea.add_argument("--disable-lre", action="store_true", help="Ablation (w/o LRE): restrict evidence to 14-snapshot window")
    p_ea.add_argument("--disable-rbs", action="store_true", help="Ablation (w/o RBS): drop role-balanced supervision branch")
    p_ea.add_argument("--disable-css", action="store_true", help="Ablation (w/o CSS): replace co-answer set loss with single-answer CE")
    p_ea.add_argument("--disable-train-bias", action="store_true", help="Ablation: disable training-only prior-odds debiasing bias")
    p_ea.add_argument("--lr", type=float, default=3e-4)
    p_ea.add_argument("--bias-lr", type=float, default=3e-3, help="Learning rate for training-only support bias b_train")
    p_ea.add_argument("--weight-decay", type=float, default=1e-4)
    p_ea.add_argument("--epochs", type=int, default=50)
    p_ea.add_argument("--patience", type=int, default=10)
    p_ea.add_argument("--history-backend", choices=("ondemand", "pickle"), default="ondemand")
    p_ea.add_argument("--history-cache", default=None)
    p_ea.add_argument("--skip-test", action="store_true")
    p_ea.add_argument("--overwrite", action="store_true")

    # --- Standalone Evaluation ---
    p_eval = subparsers.add_parser("evaluate", help="Evaluate a trained Stage I predictor or full INSPIRE model")
    p_eval.add_argument("--dataset", choices=DATASETS, required=True)
    p_eval.add_argument("--predictor-manifest", required=True)
    p_eval.add_argument("--adapter-checkpoint", default=None, help="Optional Stage II adapter.pt (omitting evaluates INSPIRE w/o EA)")
    p_eval.add_argument("--out", required=True)
    p_eval.add_argument("--data-root", default="data")
    p_eval.add_argument("--gpu", type=int, default=0)
    p_eval.add_argument("--latent-dim", type=int, default=64)
    p_eval.add_argument("--evidence-cap", type=int, default=32)
    p_eval.add_argument("--gamma", type=float, default=0.5)
    p_eval.add_argument("--window-snapshots", type=int, default=14)
    p_eval.add_argument("--align-weight", type=float, default=0.2)
    p_eval.add_argument("--disable-cew", action="store_true")
    p_eval.add_argument("--disable-lre", action="store_true")
    p_eval.add_argument("--disable-rbs", action="store_true")
    p_eval.add_argument("--disable-css", action="store_true")
    p_eval.add_argument("--disable-train-bias", action="store_true")
    p_eval.add_argument("--history-backend", choices=("ondemand", "pickle"), default="ondemand")
    p_eval.add_argument("--history-cache", default=None)

    # --- Optional Data Preparation Utilities ---
    p_emb = subparsers.add_parser("extract-text", help="Extract 768-d BERT entity text embeddings from entity2id.txt")
    p_emb.add_argument("--dataset", choices=DATASETS, required=True)
    p_emb.add_argument("--bert-model", default="bert-base-uncased", help="HuggingFace model name or local path")
    p_emb.add_argument("--data-root", default="data")
    p_emb.add_argument("--gpu", type=int, default=0)

    p_hist = subparsers.add_parser("build-history", help="Optionally precompute a pickle history cache")
    p_hist.add_argument("--dataset", choices=DATASETS, required=True)
    p_hist.add_argument("--data-root", default="data")
    p_hist.add_argument("--window-snapshots", type=int, default=14)
    p_hist.add_argument("--history-order", choices=HISTORY_ORDERS, default=HISTORY_ORDER_TRANSFIR)
    p_hist.add_argument("--output", default=None)

    return parser


def _apply_dataset_defaults(args: argparse.Namespace) -> None:
    defaults = DATASET_DEFAULTS[args.dataset]
    for field, value in defaults.items():
        if getattr(args, field) is None:
            setattr(args, field, value)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "predictor":
        _apply_dataset_defaults(args)
        result = train_predictor(args)
        print(json.dumps({"selected_epoch": result["selected_epoch"], "test_emerging": (result["test"] or {}).get("emerging")}, indent=2))
    elif args.command == "adapter":
        result = train_adapter(args)
        print(json.dumps({"selected_epoch": result["selected_epoch"], "test_emerging": (result["test"] or {}).get("emerging")}, indent=2))
    elif args.command == "evaluate":
        result = evaluate_checkpoint(args)
        print(json.dumps({"mode": result["mode"], "test_emerging": result["test"]["emerging"]}, indent=2))
    elif args.command == "extract-text":
        out = extract_bert_entity_embeddings(args.dataset, args.bert_model, data_root=args.data_root, gpu=args.gpu)
        print(f"Saved BERT entity embeddings to {out}")
    elif args.command == "build-history":
        out = save_history_pickle(
            args.dataset,
            data_root=args.data_root,
            window_snapshots=args.window_snapshots,
            history_order=args.history_order,
            output=args.output,
        )
        print(f"Saved history cache to {out}")


if __name__ == "__main__":
    main()
