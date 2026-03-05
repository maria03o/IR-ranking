"""
ir/letor.py
===========
Learning to Rank (LETOR) — three paradigms:

  Pointwise  — Ridge regression on relevance labels
  Pairwise   — RankNet-style preference learning
  Listwise   — ListNet cross-entropy over permutation distributions

Feature vector per (query, document) pair:
  [BM25, BIR, VSM_cosine, LM_Dirichlet, doc_length, tf_sum, idf_sum]
"""

import numpy as np


# ── Feature Extraction ────────────────────────────────────────────────────────

def extract_features(query_tokens, doc_term, inverted_index, terms, docs, tfidf_matrix):
    """
    Build feature matrix of shape (D, 7) for one query.

    Features:
      0  BM25 score
      1  BIR score
      2  VSM cosine similarity
      3  Language Model Dirichlet log-likelihood
      4  Log document length
      5  Sum of TF for query terms
      6  Sum of IDF for query terms
    """
    from ir.probabilistic_model import rank_bm25, rank_bir
    from ir.vector_model        import rank_vsm
    from ir.language_model      import rank_dirichlet, build_collection_model
    from ir.indexing            import build_tfidf_matrix

    D = len(docs)

    # Model scores
    bm25_s = rank_bm25(query_tokens, doc_term, terms, docs)
    W, t2, d2 = build_tfidf_matrix(inverted_index)
    bir_s  = rank_bir(query_tokens, W, t2, d2)
    vsm_s  = rank_vsm(query_tokens, terms, docs, tfidf_matrix)
    col    = build_collection_model(doc_term, terms)
    lm_s   = rank_dirichlet(query_tokens, doc_term, terms, docs, col)

    # Document lengths
    doc_lengths = np.array([
        sum(v['freq'] for v in doc_term.get(d, {}).values())
        for d in docs
    ], dtype=float)

    # TF and IDF sums for query terms
    term_index = {t: i for i, t in enumerate(terms)}
    N  = D
    df = np.sum(tfidf_matrix > 0, axis=1)

    tf_sum  = np.zeros(D)
    idf_sum = np.zeros(D)
    for t in query_tokens:
        if t not in term_index:
            continue
        idx = term_index[t]
        if idx < tfidf_matrix.shape[0] and tfidf_matrix.shape[1] == D:
            tf_sum += tfidf_matrix[idx, :]
        idf_val = np.log10((N - df[idx] + 0.5) / (df[idx] + 0.5)) if idx < len(df) else 0.0
        idf_sum += idf_val

    X = np.column_stack([
        np.array([bm25_s.get(d, 0.0) for d in docs]),
        np.array([bir_s.get(d,  0.0) for d in docs]),
        np.array([vsm_s.get(d,  0.0) for d in docs]),
        np.array([lm_s.get(d,   0.0) for d in docs]),
        np.log1p(doc_lengths),
        tf_sum,
        idf_sum,
    ])
    return X   # shape (D, 7)


# ── Pointwise: Ridge Regression ───────────────────────────────────────────────

class PointwiseRanker:
    """Ridge regression: learn w such that w·x(d) ≈ relevance_label(d)."""

    def __init__(self, lam=1e-3):
        self.lam = lam
        self.w   = None

    def fit(self, X, y):
        F      = X.shape[1]
        A      = X.T @ X + self.lam * np.eye(F)
        b      = X.T @ y
        self.w = np.linalg.solve(A, b)
        return self

    def predict(self, X):
        return X @ self.w

    def rank(self, X, docs):
        return dict(zip(docs, self.predict(X)))


# ── Pairwise: RankNet ────────────────────────────────────────────────────────

class PairwiseRanker:
    """Gradient descent on (doc_i > doc_j) preference pairs."""

    def __init__(self, lr=0.01, n_epochs=100, lam=1e-4):
        self.lr       = lr
        self.n_epochs = n_epochs
        self.lam      = lam
        self.w        = None

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    def fit(self, X, y):
        F      = X.shape[1]
        self.w = np.zeros(F)
        N      = len(y)
        pairs  = [(i, j) for i in range(N) for j in range(N) if y[i] > y[j]]
        if not pairs:
            return self
        for _ in range(self.n_epochs):
            grad = np.zeros(F)
            for i, j in pairs:
                diff  = X[i] - X[j]
                p_ij  = self._sigmoid(self.w @ diff)
                grad -= (1 - p_ij) * diff
            grad     += self.lam * self.w
            self.w   -= self.lr * grad / len(pairs)
        return self

    def predict(self, X):
        return X @ self.w

    def rank(self, X, docs):
        return dict(zip(docs, self.predict(X)))


# ── Listwise: ListNet ────────────────────────────────────────────────────────

class ListwiseRanker:
    """KL-divergence between predicted and target top-1 probability distributions."""

    def __init__(self, lr=0.05, n_epochs=200, lam=1e-4):
        self.lr       = lr
        self.n_epochs = n_epochs
        self.lam      = lam
        self.w        = None

    def _softmax(self, z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def fit(self, X, y):
        F      = X.shape[1]
        self.w = np.zeros(F)
        p_y    = self._softmax(y.astype(float))
        for _ in range(self.n_epochs):
            p_s    = self._softmax(X @ self.w)
            grad   = X.T @ (p_s - p_y) + self.lam * self.w
            self.w -= self.lr * grad
        return self

    def predict(self, X):
        return X @ self.w

    def rank(self, X, docs):
        return dict(zip(docs, self.predict(X)))


# ── Train all three at once ───────────────────────────────────────────────────

def train_and_rank_all(X_train, y_train, X_test, docs):
    """
    Train Pointwise, Pairwise, and Listwise rankers and return all rankings.

    Returns
    -------
    dict {'pointwise': {doc: score}, 'pairwise': {...}, 'listwise': {...}}
    """
    return {
        'pointwise': PointwiseRanker().fit(X_train, y_train).rank(X_test, docs),
        'pairwise':  PairwiseRanker().fit(X_train, y_train).rank(X_test, docs),
        'listwise':  ListwiseRanker().fit(X_train, y_train).rank(X_test, docs),
    }