"""
ir/inference_model.py
=====================
Inferential (Belief Network) Retrieval Model — Turtle & Croft (1991).

The model treats retrieval as probabilistic inference in a Bayesian network:

    Query node  →  Term nodes  →  Document nodes

P(d | q) ≈ 1 - ∏_{t ∈ q} (1 - P(t|q) · P(d|t))

where:
  P(t | q)  — probability of term t given query q  (uniform or TF-IDF weighted)
  P(d | t)  — probability of document d given term t  (normalised TF-IDF)

This file also implements a simplified Dempster–Shafer variant where
belief and plausibility bounds are computed alongside the point estimate.
"""

import numpy as np


# ── Core Inference Model ──────────────────────────────────────────────────────

def rank_inference(
    query_tokens: list,
    terms:        list,
    docs:         list,
    matrix:       np.ndarray,
    query_weights: dict = None,
) -> dict:
    """
    Rank documents using the inference (belief network) model.

    Parameters
    ----------
    query_tokens  : list[str]  preprocessed query terms
    terms         : list[str]  vocabulary
    docs          : list[str]  document IDs
    matrix        : np.ndarray  shape (T, D) — TF-IDF weighted
    query_weights : dict {term: weight}, optional.
                    If None, uniform weight 1/|Q| is used.

    Returns
    -------
    dict[str, float]  {doc_id: P(d|q)}
    """
    T, D = matrix.shape
    present = [t for t in query_tokens if t in terms]
    if not present:
        return {d: 0.0 for d in docs}

    # P(d | t) — column-normalised per term row
    col_max = matrix.max(axis=1, keepdims=True)
    col_max[col_max == 0] = 1
    P_d_given_t = matrix / col_max   # shape (T, D), values in [0,1]

    # P(t | q) — uniform or custom
    Q = len(present)
    P_t_given_q = {}
    for t in present:
        if query_weights and t in query_weights:
            P_t_given_q[t] = query_weights[t]
        else:
            P_t_given_q[t] = 1.0 / Q

    # P(d | q) = 1 - ∏_t (1 - P(t|q) · P(d|t))
    log_complement = np.zeros(D)
    for t in present:
        idx   = terms.index(t)
        p_tq  = P_t_given_q[t]
        p_dt  = P_d_given_t[idx]            # shape (D,)
        combined = p_tq * p_dt
        combined = np.clip(combined, 0, 1 - 1e-10)
        log_complement += np.log(1.0 - combined + 1e-10)

    scores = 1.0 - np.exp(log_complement)
    return dict(zip(docs, scores))


# ── Dempster–Shafer variant ───────────────────────────────────────────────────

def rank_dempster_shafer(
    query_tokens: list,
    terms:        list,
    docs:         list,
    matrix:       np.ndarray,
) -> dict:
    """
    Simplified Dempster–Shafer evidence combination.

    Each query term provides a mass function:
        m_t({d})   = normalised TF-IDF weight
        m_t(Θ)     = 1 - m_t({d})   (ignorance / uncommitted mass)

    Evidence is combined via Dempster's rule (orthogonal sum).
    Returns the belief Bel(d) as the relevance score.

    Returns
    -------
    dict[str, float]  {doc_id: belief_score}
    """
    T, D = matrix.shape
    present = [t for t in query_tokens if t in terms]
    if not present:
        return {d: 0.0 for d in docs}

    # Normalise each term row to get mass m_t(d)
    col_max = matrix.max(axis=1, keepdims=True)
    col_max[col_max == 0] = 1
    mass = matrix / col_max   # shape (T, D)

    # Combine masses using Dempster's rule (ignoring conflict normalisation
    # since documents are treated independently)
    # Bel(d) = 1 - ∏_t (1 - m_t(d))
    log_plausibility = np.zeros(D)
    for t in present:
        idx = terms.index(t)
        m_t = mass[idx]
        log_plausibility += np.log(np.maximum(1.0 - m_t, 1e-10))

    belief = 1.0 - np.exp(log_plausibility)
    return dict(zip(docs, belief))