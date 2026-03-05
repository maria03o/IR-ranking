"""
ir/probabilistic_model.py
=========================
Probabilistic ranking models:

  BIR  — Binary Independence Retrieval (Robertson & Sparck Jones, 1976)
  BM25 — Best Match 25 (Robertson et al., 1994)

Both support:
  - No-feedback mode  (IDF approximation)
  - Relevance feedback mode (Robertson–Sparck Jones weights)
"""

import numpy as np


# ── BIR ───────────────────────────────────────────────────────────────────────

def rank_bir(
    query_tokens:  list,
    matrix:        np.ndarray,
    terms:         list,
    docs:          list,
    relevant_docs: list = None,
) -> dict:
    """
    Binary Independence Retrieval scoring.

    Without feedback, term weight::

        w(t) = log10( (N - n_t + 0.5) / (n_t + 0.5) )

    With relevance feedback (Robertson–Sparck Jones)::

        w(t) = log10( (r_t+0.5)/(R-r_t+0.5) / (n_t-r_t+0.5)/(N-n_t-R+r_t+0.5) )

    Returns
    -------
    dict[str, float]
    """
    term_set  = set(terms)
    indices   = [terms.index(t) for t in query_tokens if t in term_set]
    N         = matrix.shape[1]
    scores    = np.zeros(N)
    ns        = np.sum(matrix > 0, axis=1)

    if relevant_docs is None:
        for idx in indices:
            idf     = np.log10((N - ns[idx] + 0.5) / (ns[idx] + 0.5))
            scores += matrix[idx] * idf
    else:
        R         = len(relevant_docs)
        rel_set   = set(relevant_docs)
        doc_index = {d: i for i, d in enumerate(docs)}
        for idx in indices:
            r_i    = sum(1 for d in rel_set if matrix[idx, doc_index[d]] > 0)
            n_i    = ns[idx]
            num    = (r_i + 0.5) / (R - r_i + 0.5)
            den    = (n_i - r_i + 0.5) / (N - n_i - R + r_i + 0.5)
            scores += matrix[idx] * np.log10(num / den)

    return dict(zip(docs, scores))


# ── BM25 ──────────────────────────────────────────────────────────────────────

def rank_bm25(
    query_tokens:  list,
    doc_term:      dict,
    terms:         list,
    docs:          list,
    relevant_docs: list  = None,
    k1:            float = 1.2,
    b:             float = 0.75,
) -> dict:
    """
    BM25 scoring.

    Term contribution::

        score(t,d) = IDF(t) * (k1+1)*tf / (tf + k1*(1-b+b*|d|/avgdl))

    IDF uses standard Robertson smoothing (no feedback) or the
    Robertson–Sparck Jones update (with feedback).

    Returns
    -------
    dict[str, float]
    """
    N          = len(docs)
    doc_index  = {d: i for i, d in enumerate(docs)}
    term_index = {t: i for i, t in enumerate(terms)}

    doc_lengths = np.array([
        sum(v['freq'] for v in doc_term.get(d, {}).values())
        for d in docs
    ], dtype=float)
    avgdl = doc_lengths.mean() if doc_lengths.mean() > 0 else 1.0

    # Frequency matrix
    freq = np.zeros((len(terms), N))
    for doc_id, term_data in doc_term.items():
        if doc_id not in doc_index:
            continue
        j = doc_index[doc_id]
        for term, stats in term_data.items():
            if term in term_index:
                freq[term_index[term], j] = stats['freq']

    scores  = np.zeros(N)
    indices = [term_index[t] for t in query_tokens if t in term_index]
    ns      = np.sum(freq > 0, axis=1)
    len_norm = doc_lengths / avgdl

    def _tf_norm(idx):
        f = freq[idx]
        return ((k1 + 1) * f) / (f + k1 * (1 - b + b * len_norm))

    if relevant_docs is None:
        for idx in indices:
            idf     = np.log10((N - ns[idx] + 0.5) / (ns[idx] + 0.5))
            scores += idf * _tf_norm(idx) * (freq[idx] > 0)
    else:
        R       = len(relevant_docs)
        rel_set = set(relevant_docs)
        for idx in indices:
            r_i    = sum(1 for d in rel_set if freq[idx, doc_index[d]] > 0)
            n_i    = ns[idx]
            p_t    = (r_i + 0.5) / (R + 1)
            q_t    = (n_i - r_i + 0.5) / (N - R + 1)
            idf_rf = np.log10((p_t * (1 - q_t)) / (q_t * (1 - p_t)))
            scores += idf_rf * _tf_norm(idx) * (freq[idx] > 0)

    return dict(zip(docs, scores))