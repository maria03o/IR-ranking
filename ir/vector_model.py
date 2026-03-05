"""
ir/vector_model.py
==================
Vector Space Model (VSM) with:
  - Cosine similarity ranking
  - Rocchio relevance feedback (query expansion)
  - Dice and Jaccard similarity (alternative measures)
"""

import numpy as np


# ── Core VSM ──────────────────────────────────────────────────────────────────

def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a query vector and all document vectors.

    Parameters
    ----------
    query_vec  : np.ndarray, shape (T,)
    doc_matrix : np.ndarray, shape (T, D)

    Returns
    -------
    np.ndarray  shape (D,) — similarity scores in [0, 1]
    """
    q_norm   = np.linalg.norm(query_vec)
    d_norms  = np.linalg.norm(doc_matrix, axis=0)
    if q_norm == 0:
        return np.zeros(doc_matrix.shape[1])
    denom    = d_norms * q_norm
    denom[denom == 0] = 1e-10
    return (doc_matrix.T @ query_vec) / denom


def rank_vsm(
    query_tokens: list,
    terms:  list,
    docs:   list,
    matrix: np.ndarray,
) -> dict:
    """
    Rank documents against a query using cosine similarity in TF-IDF space.

    Returns
    -------
    dict[str, float]  {doc_id: cosine_score}
    """
    q_vec = np.zeros(len(terms))
    for t in query_tokens:
        if t in terms:
            q_vec[terms.index(t)] += 1.0

    scores = cosine_similarity(q_vec, matrix)
    return dict(zip(docs, scores))


# ── Rocchio Relevance Feedback ────────────────────────────────────────────────

def rocchio_update(
    query_vec:     np.ndarray,
    doc_matrix:    np.ndarray,
    relevant_idx:  list,
    irrelevant_idx: list = None,
    alpha: float = 1.0,
    beta:  float = 0.75,
    gamma: float = 0.15,
) -> np.ndarray:
    """
    Update a query vector using the Rocchio algorithm::

        q_new = alpha*q + beta*(1/|R|)Σ d_r - gamma*(1/|NR|)Σ d_nr

    Parameters
    ----------
    query_vec      : np.ndarray, shape (T,)  original query vector
    doc_matrix     : np.ndarray, shape (T, D)
    relevant_idx   : list[int]  column indices of relevant documents
    irrelevant_idx : list[int]  column indices of irrelevant documents (optional)
    alpha, beta, gamma : Rocchio weights

    Returns
    -------
    np.ndarray  Updated query vector (non-negative, shape (T,))
    """
    q_new = alpha * query_vec.copy()

    if relevant_idx:
        rel_centroid = doc_matrix[:, relevant_idx].mean(axis=1)
        q_new += beta * rel_centroid

    if irrelevant_idx:
        irr_centroid = doc_matrix[:, irrelevant_idx].mean(axis=1)
        q_new -= gamma * irr_centroid

    return np.maximum(q_new, 0)  # clip negative components


def rank_vsm_with_feedback(
    query_tokens:   list,
    terms:  list,
    docs:   list,
    matrix: np.ndarray,
    relevant_docs:   list = None,
    irrelevant_docs: list = None,
    alpha: float = 1.0,
    beta:  float = 0.75,
    gamma: float = 0.15,
) -> dict:
    """
    VSM ranking with optional Rocchio query expansion.

    Returns
    -------
    dict[str, float]  {doc_id: cosine_score}
    """
    doc_index = {d: i for i, d in enumerate(docs)}
    q_vec     = np.zeros(len(terms))
    for t in query_tokens:
        if t in terms:
            q_vec[terms.index(t)] += 1.0

    if relevant_docs or irrelevant_docs:
        rel_idx = [doc_index[d] for d in (relevant_docs or []) if d in doc_index]
        irr_idx = [doc_index[d] for d in (irrelevant_docs or []) if d in doc_index]
        q_vec   = rocchio_update(q_vec, matrix, rel_idx, irr_idx, alpha, beta, gamma)

    scores = cosine_similarity(q_vec, matrix)
    return dict(zip(docs, scores))


# ── Alternative Similarity Measures ──────────────────────────────────────────

def dice_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Dice coefficient: 2|Q∩D| / (|Q| + |D|)
    """
    intersection = doc_matrix.T @ query_vec
    q_sum        = np.sum(query_vec > 0)
    d_sums       = np.sum(doc_matrix > 0, axis=0)
    denom        = q_sum + d_sums
    denom[denom == 0] = 1e-10
    return 2.0 * intersection / denom


def jaccard_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Jaccard coefficient: |Q∩D| / |Q∪D|
    """
    intersection = doc_matrix.T @ query_vec
    q_sum        = np.sum(query_vec > 0)
    d_sums       = np.sum(doc_matrix > 0, axis=0)
    union        = q_sum + d_sums - intersection
    union[union == 0] = 1e-10
    return intersection / union