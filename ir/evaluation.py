"""
ir/evaluation.py
================
Standard IR evaluation metrics:

  Precision@k    P@k
  Recall@k       R@k
  F1@k
  Average Precision  AP  (and MAP across queries)
  NDCG@k         Normalized Discounted Cumulative Gain
  MRR            Mean Reciprocal Rank
  R-Precision
  11-point interpolated Precision–Recall curve
"""

import numpy as np
from collections import defaultdict


# ── Per-query helpers ─────────────────────────────────────────────────────────

def _ranked_list(scores: dict, k: int = None) -> list:
    """Sort doc IDs by descending score, optionally truncate at k."""
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in (ranked[:k] if k else ranked)]


def precision_at_k(scores: dict, relevant: set, k: int) -> float:
    ranked = _ranked_list(scores, k)
    if not ranked:
        return 0.0
    hits = sum(1 for d in ranked if d in relevant)
    return hits / len(ranked)


def recall_at_k(scores: dict, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    ranked = _ranked_list(scores, k)
    hits   = sum(1 for d in ranked if d in relevant)
    return hits / len(relevant)


def f1_at_k(scores: dict, relevant: set, k: int) -> float:
    p = precision_at_k(scores, relevant, k)
    r = recall_at_k(scores, relevant, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def r_precision(scores: dict, relevant: set) -> float:
    """Precision at rank |R| (number of relevant documents)."""
    R = len(relevant)
    return precision_at_k(scores, relevant, R) if R > 0 else 0.0


def average_precision(scores: dict, relevant: set) -> float:
    """
    Average Precision (area under the P-R curve for one query)::

        AP = (1/|R|) Σ_k P@k · rel(k)
    """
    if not relevant:
        return 0.0
    ranked = _ranked_list(scores)
    hits, ap = 0, 0.0
    for i, doc in enumerate(ranked, 1):
        if doc in relevant:
            hits += 1
            ap   += hits / i
    return ap / len(relevant)


def ndcg_at_k(scores: dict, relevance_grades: dict, k: int) -> float:
    """
    NDCG@k with graded relevance.

    Parameters
    ----------
    relevance_grades : dict {doc_id: grade}
        Grade is typically 0, 1, 2, or 3 (highly relevant).
        Binary relevance: grade = 1 for relevant, 0 otherwise.

    Formula::

        DCG@k  = Σ_{i=1}^{k} (2^rel_i - 1) / log2(i+1)
        NDCG@k = DCG@k / IDCG@k
    """
    ranked = _ranked_list(scores, k)
    dcg    = sum(
        (2 ** relevance_grades.get(doc, 0) - 1) / np.log2(i + 2)
        for i, doc in enumerate(ranked)
    )
    ideal  = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg   = sum(
        (2 ** g - 1) / np.log2(i + 2)
        for i, g in enumerate(ideal)
    )
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(scores: dict, relevant: set) -> float:
    """1 / rank of the first relevant document (0 if none found)."""
    for i, doc in enumerate(_ranked_list(scores), 1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


# ── Precision–Recall curve ────────────────────────────────────────────────────

def pr_curve(scores: dict, relevant: set) -> tuple:
    """
    Compute the full Precision–Recall curve.

    Returns
    -------
    precisions : list[float]
    recalls    : list[float]
    """
    ranked      = _ranked_list(scores)
    hits        = 0
    precisions  = []
    recalls     = []
    R           = len(relevant) or 1

    for i, doc in enumerate(ranked, 1):
        if doc in relevant:
            hits += 1
        precisions.append(hits / i)
        recalls.append(hits / R)

    return precisions, recalls


def interpolated_pr_curve(scores: dict, relevant: set, levels: int = 11) -> tuple:
    """
    11-point interpolated Precision–Recall curve (standard TREC evaluation).

    Returns
    -------
    recall_levels     : np.ndarray  [0.0, 0.1, …, 1.0]
    interp_precisions : np.ndarray
    """
    precisions, recalls = pr_curve(scores, relevant)
    recall_levels = np.linspace(0, 1, levels)
    interp        = np.zeros(levels)

    for i, r_level in enumerate(recall_levels):
        # Max precision at any recall ≥ r_level
        candidates = [p for p, r in zip(precisions, recalls) if r >= r_level]
        interp[i]  = max(candidates) if candidates else 0.0

    return recall_levels, interp


# ── Aggregate over queries ────────────────────────────────────────────────────

def evaluate(
    all_scores:   dict,
    all_relevant: dict,
    ks:           list = (5, 10, 20),
) -> dict:
    """
    Compute all metrics for a set of queries.

    Parameters
    ----------
    all_scores   : dict {query_id: {doc_id: score}}
    all_relevant : dict {query_id: set(doc_ids)}
    ks           : cut-off ranks to evaluate

    Returns
    -------
    dict with keys: MAP, MRR, P@k, R@k, F1@k, NDCG@k for each k,
                    plus per-query AP and per-query RR.
    """
    n_queries = len(all_scores)
    ap_list, rr_list = [], []
    p_at_k   = defaultdict(list)
    r_at_k   = defaultdict(list)
    f1_at_k_ = defaultdict(list)
    ndcg_at_k_ = defaultdict(list)

    for qid, scores in all_scores.items():
        relevant = set(all_relevant.get(qid, []))
        # Graded relevance: binary 0/1 for NDCG
        grades   = {d: 1 for d in relevant}

        ap_list.append(average_precision(scores, relevant))
        rr_list.append(reciprocal_rank(scores, relevant))

        for k in ks:
            p_at_k[k].append(precision_at_k(scores, relevant, k))
            r_at_k[k].append(recall_at_k(scores, relevant, k))
            f1_at_k_[k].append(f1_at_k(scores, relevant, k))
            ndcg_at_k_[k].append(ndcg_at_k(scores, grades, k))

    results = {
        'MAP':  np.mean(ap_list),
        'MRR':  np.mean(rr_list),
        'per_query_AP': dict(zip(all_scores.keys(), ap_list)),
        'per_query_RR': dict(zip(all_scores.keys(), rr_list)),
    }
    for k in ks:
        results[f'P@{k}']    = np.mean(p_at_k[k])
        results[f'R@{k}']    = np.mean(r_at_k[k])
        results[f'F1@{k}']   = np.mean(f1_at_k_[k])
        results[f'NDCG@{k}'] = np.mean(ndcg_at_k_[k])

    return results


def print_evaluation_report(results: dict) -> None:
    """Pretty-print the evaluation results table."""
    print("\n" + "═" * 44)
    print(f"  {'Metric':<20} {'Value':>10}")
    print("─" * 44)
    skip = {'per_query_AP', 'per_query_RR'}
    for key, val in results.items():
        if key in skip:
            continue
        print(f"  {key:<20} {val:>10.4f}")
    print("═" * 44)