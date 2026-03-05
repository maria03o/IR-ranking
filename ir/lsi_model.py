"""
ir/lsi_model.py
===============
Latent Semantic Indexing (LSI / LSA) via truncated SVD.

LSI decomposes the TF-IDF matrix M ≈ U_k Σ_k V_k^T,
projecting both documents and queries into a lower-dimensional
"semantic" space where synonyms and related concepts cluster together.
"""

import numpy as np


class LSIModel:
    """
    Latent Semantic Indexing model.

    Parameters
    ----------
    k : int
        Number of latent dimensions to retain (rank of approximation).

    Attributes
    ----------
    U  : np.ndarray, shape (T, k)  — term vectors in latent space
    S  : np.ndarray, shape (k,)    — singular values
    Vt : np.ndarray, shape (k, D)  — document vectors in latent space
    """

    def __init__(self, k: int = 50):
        self.k   = k
        self.U   = None
        self.S   = None
        self.Vt  = None
        self.terms = None
        self.docs  = None

    def fit(self, matrix: np.ndarray, terms: list, docs: list) -> 'LSIModel':
        """
        Decompose the term-document matrix using truncated SVD.

        Parameters
        ----------
        matrix : np.ndarray, shape (T, D)
            TF-IDF (or any weighted) term-document matrix.
        """
        self.terms = terms
        self.docs  = docs
        k_actual   = min(self.k, min(matrix.shape) - 1)

        U, S, Vt   = np.linalg.svd(matrix, full_matrices=False)
        self.U     = U[:, :k_actual]
        self.S     = S[:k_actual]
        self.Vt    = Vt[:k_actual, :]
        return self

    # ── Explained variance ────────────────────────────────────────────────────

    def explained_variance_ratio(self) -> np.ndarray:
        """Fraction of total variance captured by each singular value."""
        total = np.sum(self.S ** 2)
        return (self.S ** 2) / total if total > 0 else self.S * 0

    def cumulative_variance(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio())

    # ── Query projection ──────────────────────────────────────────────────────

    def project_query(self, query_tokens: list) -> np.ndarray:
        """
        Fold a query into the latent space:
            q_lsi = Σ^{-1} U^T q_raw
        """
        q_raw = np.zeros(len(self.terms))
        for t in query_tokens:
            if t in self.terms:
                q_raw[self.terms.index(t)] += 1.0

        q_lsi = (self.U.T @ q_raw) / np.where(self.S > 0, self.S, 1e-10)
        return q_lsi

    # ── Ranking ───────────────────────────────────────────────────────────────

    def rank(self, query_tokens: list) -> dict:
        """
        Rank documents by cosine similarity in the latent space.

        Returns
        -------
        dict[str, float]  {doc_id: cosine_similarity}
        """
        q_lsi   = self.project_query(query_tokens)
        doc_lsi = self.Vt.T                        # shape (D, k)

        q_norm   = np.linalg.norm(q_lsi)
        d_norms  = np.linalg.norm(doc_lsi, axis=1)
        if q_norm == 0:
            return {d: 0.0 for d in self.docs}

        denom  = d_norms * q_norm
        denom[denom == 0] = 1e-10
        scores = (doc_lsi @ q_lsi) / denom
        return dict(zip(self.docs, scores))

    # ── Reconstruction ────────────────────────────────────────────────────────

    def reconstruct(self) -> np.ndarray:
        """Reconstruct the approximate term-document matrix M ≈ U Σ V^T."""
        return self.U @ np.diag(self.S) @ self.Vt

    def term_similarity(self, term1: str, term2: str) -> float:
        """Cosine similarity between two terms in the latent space."""
        if term1 not in self.terms or term2 not in self.terms:
            return 0.0
        i1, i2 = self.terms.index(term1), self.terms.index(term2)
        v1, v2 = self.U[i1], self.U[i2]
        denom  = np.linalg.norm(v1) * np.linalg.norm(v2)
        return float((v1 @ v2) / denom) if denom > 0 else 0.0

    def most_similar_terms(self, term: str, n: int = 5) -> list:
        """Return the n terms most similar to a given term in latent space."""
        if term not in self.terms:
            return []
        sims = [(t, self.term_similarity(term, t)) for t in self.terms if t != term]
        return sorted(sims, key=lambda x: x[1], reverse=True)[:n]