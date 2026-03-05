"""
ir/language_model.py
====================
Language Model for Information Retrieval (Ponte & Croft, 1998).

Ranks documents by the query likelihood P(q | M_d), where M_d is the
maximum-likelihood unigram language model of document d, smoothed to
avoid zero probabilities.

Smoothing methods implemented:
  - Jelinek–Mercer (linear interpolation with collection model)
  - Dirichlet (Bayesian smoothing with Dirichlet prior)
  - Absolute discounting
"""

import numpy as np
from collections import Counter


# ── Collection Model ──────────────────────────────────────────────────────────

def build_collection_model(doc_term: dict, terms: list) -> dict:
    """
    Build the background (collection) language model P(t | C).

    Returns
    -------
    dict[str, float]  {term: probability}
    """
    total = Counter()
    for term_data in doc_term.values():
        for term, stats in term_data.items():
            total[term] += stats['freq']

    total_tokens = sum(total.values()) or 1
    return {t: total.get(t, 0) / total_tokens for t in terms}


# ── Jelinek–Mercer Smoothing ──────────────────────────────────────────────────

def rank_jelinek_mercer(
    query_tokens:       list,
    doc_term:           dict,
    terms:              list,
    docs:               list,
    collection_model:   dict = None,
    lam:                float = 0.5,
) -> dict:
    """
    Query-likelihood ranking with Jelinek–Mercer smoothing::

        P(t | M_d) = (1-λ) * P(t | d) + λ * P(t | C)

        score(d, q) = Σ_{t ∈ q} log P(t | M_d)

    Parameters
    ----------
    lam : float ∈ (0,1)
        Smoothing parameter. Higher λ → more collection influence.

    Returns
    -------
    dict[str, float]  {doc_id: log-likelihood score}
    """
    if collection_model is None:
        collection_model = build_collection_model(doc_term, terms)

    scores = {}
    for doc_id in docs:
        term_data   = doc_term.get(doc_id, {})
        doc_length  = sum(v['freq'] for v in term_data.values()) or 1
        log_score   = 0.0

        for t in query_tokens:
            tf_d  = term_data.get(t, {}).get('freq', 0) / doc_length
            p_col = collection_model.get(t, 1e-10)
            p_t   = (1 - lam) * tf_d + lam * p_col
            log_score += np.log(p_t + 1e-10)

        scores[doc_id] = log_score

    return scores


# ── Dirichlet Smoothing ───────────────────────────────────────────────────────

def rank_dirichlet(
    query_tokens:     list,
    doc_term:         dict,
    terms:            list,
    docs:             list,
    collection_model: dict = None,
    mu:               float = 2000.0,
) -> dict:
    """
    Query-likelihood ranking with Dirichlet (Bayesian) smoothing::

        P(t | M_d) = (tf(t,d) + μ·P(t|C)) / (|d| + μ)

    Parameters
    ----------
    mu : float
        Dirichlet prior strength. Typical values: 500–2000.
        Larger μ → more smoothing, better for short queries.

    Returns
    -------
    dict[str, float]  {doc_id: log-likelihood score}
    """
    if collection_model is None:
        collection_model = build_collection_model(doc_term, terms)

    scores = {}
    for doc_id in docs:
        term_data  = doc_term.get(doc_id, {})
        doc_length = sum(v['freq'] for v in term_data.values())
        log_score  = 0.0

        for t in query_tokens:
            tf_d   = term_data.get(t, {}).get('freq', 0)
            p_col  = collection_model.get(t, 1e-10)
            p_t    = (tf_d + mu * p_col) / (doc_length + mu)
            log_score += np.log(p_t + 1e-10)

        scores[doc_id] = log_score

    return scores


# ── Absolute Discounting ──────────────────────────────────────────────────────

def rank_absolute_discounting(
    query_tokens:     list,
    doc_term:         dict,
    terms:            list,
    docs:             list,
    collection_model: dict = None,
    delta:            float = 0.7,
) -> dict:
    """
    Query-likelihood with absolute discounting::

        P(t | M_d) = max(tf(t,d) - δ, 0) / |d|
                     + (δ/|d|) * |{t: tf>0}| * P(t|C)

    Returns
    -------
    dict[str, float]
    """
    if collection_model is None:
        collection_model = build_collection_model(doc_term, terms)

    scores = {}
    for doc_id in docs:
        term_data   = doc_term.get(doc_id, {})
        doc_length  = sum(v['freq'] for v in term_data.values()) or 1
        n_unique    = len(term_data)
        log_score   = 0.0

        for t in query_tokens:
            tf_d   = term_data.get(t, {}).get('freq', 0)
            p_col  = collection_model.get(t, 1e-10)
            p_t    = (max(tf_d - delta, 0) / doc_length
                      + (delta * n_unique / doc_length) * p_col)
            log_score += np.log(p_t + 1e-10)

        scores[doc_id] = log_score

    return scores


# ── Convenience: rank with all three smoothers ────────────────────────────────

def rank_all_smoothers(
    query_tokens: list,
    doc_term:     dict,
    terms:        list,
    docs:         list,
) -> dict:
    """
    Run all three smoothers and return a dict of ranked results.

    Returns
    -------
    dict[str, dict]  {'jelinek_mercer': {...}, 'dirichlet': {...}, 'abs_discount': {...}}
    """
    col = build_collection_model(doc_term, terms)
    return {
        'jelinek_mercer':  rank_jelinek_mercer(query_tokens, doc_term, terms, docs, col),
        'dirichlet':       rank_dirichlet(query_tokens, doc_term, terms, docs, col),
        'abs_discounting': rank_absolute_discounting(query_tokens, doc_term, terms, docs, col),
    }