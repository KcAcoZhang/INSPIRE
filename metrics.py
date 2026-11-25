"""Evaluation metrics for emerging-entity TKG reasoning.

Implements the raw, full-catalog bidirectional ranking protocol described in
Section 2 of the INSPIRE paper, including:
  - Emerging, Answer-new, Query-new, and Both-new endpoint-role metrics
  - Context-coverage decomposition (covered vs. uncovered Answer-new)
  - Natural support-stratum breakdown (0, 1, 2-5, 6-10, >10)
  - Longitudinal emerging-answer cohort query-micro and answer-entity macro MRR
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

SUPPORT_STRATA = (
    ("0", 0, 1),
    ("1", 1, 2),
    ("2-5", 2, 6),
    ("6-10", 6, 11),
    (">10", 11, np.inf),
)


def compute_ranks(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute 1-based raw full-catalog ranks for ground-truth target entities."""
    _, sorted_indices = torch.sort(scores, dim=1, descending=True)
    target_indices = targets.unsqueeze(1)
    ranks = (sorted_indices == target_indices).nonzero(as_tuple=False)[:, 1] + 1
    return ranks


def compute_ranking_metrics(ranks: np.ndarray) -> dict[str, Any] | None:
    """Compute count, MRR, Hits@1, Hits@3, and Hits@10 from 1-based ranks."""
    ranks = np.asarray(ranks)
    if len(ranks) == 0:
        return None
    if np.any(~np.isfinite(ranks)) or np.any(ranks < 1):
        raise ValueError("Ranks must be finite and >= 1")
    return {
        "count": int(len(ranks)),
        "mrr": float(np.mean(1.0 / ranks)),
        "hit1": float(np.mean(ranks <= 1)),
        "hit3": float(np.mean(ranks <= 3)),
        "hit10": float(np.mean(ranks <= 10)),
    }


def endpoint_role_masks(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Partition evaluated directed queries by strict-past endpoint support."""
    head_support = np.asarray(arrays["source_count"])
    answer_support = np.asarray(arrays["target_count"])
    covered = np.asarray(arrays["covered"], dtype=bool)
    query_zero = head_support == 0
    answer_zero = answer_support == 0
    return {
        "all": np.ones(len(head_support), dtype=bool),
        "emerging": query_zero | answer_zero,
        "query_new": query_zero & ~answer_zero,
        "answer_new": ~query_zero & answer_zero,
        "both_new": query_zero & answer_zero,
        "answer_new_covered": ~query_zero & answer_zero & covered,
        "answer_new_uncovered": ~query_zero & answer_zero & ~covered,
    }


def evaluate_role_metrics(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Summarize MRR/Hits across endpoint roles and natural support strata."""
    ranks = np.asarray(arrays["ranks"])
    head_support = np.asarray(arrays["source_count"])
    answer_support = np.asarray(arrays["target_count"])

    summary: dict[str, Any] = {
        name: compute_ranking_metrics(ranks[mask])
        for name, mask in endpoint_role_masks(arrays).items()
    }
    summary["target_support"] = {
        label: compute_ranking_metrics(ranks[(answer_support >= lo) & (answer_support < hi)])
        for label, lo, hi in SUPPORT_STRATA
    }
    summary["support_cross"] = {
        f"{h_label}_{a_label}": compute_ranking_metrics(
            ranks[
                (head_support >= h_lo)
                & (head_support < h_hi)
                & (answer_support >= a_lo)
                & (answer_support < a_hi)
            ]
        )
        for h_label, h_lo, h_hi in SUPPORT_STRATA
        for a_label, a_lo, a_hi in SUPPORT_STRATA
    }
    return summary


def first_observation_times(
    num_entities: int,
    train_facts: np.ndarray,
    valid_facts: np.ndarray,
    test_facts: np.ndarray,
) -> np.ndarray:
    """Compute each entity's earliest observation timestamp from original facts."""
    first = np.full(int(num_entities), np.iinfo(np.int64).max, dtype=np.int64)
    for split_facts in (train_facts, valid_facts, test_facts):
        facts = np.asarray(split_facts, dtype=np.int64).reshape(-1, 4)
        if len(facts):
            np.minimum.at(first, facts[:, 0], facts[:, 3])
            np.minimum.at(first, facts[:, 2], facts[:, 3])
    return first


def emerging_answer_cohort_mask(
    arrays: dict[str, np.ndarray],
    num_entities: int,
    train_facts: np.ndarray,
    valid_facts: np.ndarray,
    test_facts: np.ndarray,
    split: str = "test",
) -> np.ndarray:
    """Identify queries whose ground-truth answer first appears in the evaluation split."""
    split_facts = np.asarray(test_facts if split == "test" else valid_facts)
    if len(split_facts) == 0:
        return np.zeros(len(arrays["ranks"]), dtype=bool)
    interval_start = int(split_facts[:, 3].min())
    triples = np.asarray(arrays["triples"], dtype=np.int64)
    first = first_observation_times(num_entities, train_facts, valid_facts, test_facts)
    if len(triples) and np.any(first[triples[:, 2]] > triples[:, 3]):
        raise ValueError("Evaluated answer precedes its recorded first observation")
    return first[triples[:, 2]] >= interval_start


def evaluate_emerging_answer_cohort(
    arrays: dict[str, np.ndarray],
    num_entities: int,
    train_facts: np.ndarray,
    valid_facts: np.ndarray,
    test_facts: np.ndarray,
    split: str = "test",
) -> dict[str, Any]:
    """Compute overall and per-stratum emerging-answer cohort micro and macro MRR.

    Tracks entities whose first interaction occurs in ``split`` from their zero-shot
    debut through subsequent few-shot support strata (0, 1, 2-5, 6-10, >10).
    """
    triples = np.asarray(arrays["triples"], dtype=np.int64)
    targets = triples[:, 2]
    support_counts = np.asarray(arrays["target_count"])
    ranks = np.asarray(arrays["ranks"])
    predictor_ranks = np.asarray(arrays.get("predictor_ranks", ranks))
    cohort = emerging_answer_cohort_mask(
        arrays, num_entities, train_facts, valid_facts, test_facts, split=split
    )

    def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {
                "queries": 0,
                "entities": 0,
                "cohort_micro_mrr": None,
                "cohort_macro_mrr": None,
                "predictor_micro_mrr": None,
                "predictor_macro_mrr": None,
            }
        ids = targets[mask]
        unique_ids = np.unique(ids)
        rr = 1.0 / ranks[mask]
        pr = 1.0 / predictor_ranks[mask]
        return {
            "queries": int(mask.sum()),
            "entities": int(len(unique_ids)),
            "cohort_micro_mrr": float(rr.mean()),
            "cohort_macro_mrr": float(np.mean([rr[ids == e].mean() for e in unique_ids])),
            "predictor_micro_mrr": float(pr.mean()),
            "predictor_macro_mrr": float(np.mean([pr[ids == e].mean() for e in unique_ids])),
        }

    return {
        "overall": _summarize_mask(cohort),
        "by_support_stratum": {
            label: _summarize_mask(cohort & (support_counts >= lo) & (support_counts < hi))
            for label, lo, hi in SUPPORT_STRATA
        },
    }
