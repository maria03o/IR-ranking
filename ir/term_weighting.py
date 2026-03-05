"""
ir/term_weighting.py
====================
Term weighting schemes — all variants used in IR:

  TF schemes   : raw, log-normalized, boolean, augmented
  IDF schemes  : standard, smooth, probabilistic, max
  Combined     : TF-IDF (all combinations), BM25 term weight
"""

import numpy as np


# ── TF schemes ────────────────────────────────────────────────────────────────

def tf_raw(freq: np.ndarray) -> np.ndarray:
    """Raw term frequency: tf(t,d) = f(t,d)."""
    return freq.astype(float)


def tf_log(freq: np.ndarray) -> np.ndarray:
    """Log-normalized TF: 1 + log10(f) if f > 0, else 0."""
    out = np.zeros_like(freq, dtype=float)
    mask = freq > 0
    out[mask] = 1.0 + np.log10(freq[mask])
    return out


def tf_boolean(freq: np.ndarray) -> np.ndarray:
    """Boolean TF: 1 if term present, 0 otherwise."""
    return (freq > 0).astype(float)


def tf_augmented(freq: np.ndarray) -> np.ndarray:
    """
    Augmented (double-normalized) TF — prevents bias toward longer docs:
        0.5 + 0.5 * f(t,d) / max_f(d)
    Applied per document (column-wise max).
    """
    out  = np.zeros_like(freq, dtype=float)
    maxf = freq.max(axis=0, keepdims=True)
    maxf[maxf == 0] = 1  # avoid divide-by-zero
    mask = freq > 0
    out[mask] = 0.5 + 0.5 * freq[mask] / np.broadcast_to(maxf, freq.shape)[mask]
    return out


# ── IDF schemes ───────────────────────────────────────────────────────────────

def idf_standard(df: np.ndarray, N: int) -> np.ndarray:
    """Standard IDF: log10(N / df)."""
    df_safe = np.where(df == 0, 1, df)
    return np.log10(N / df_safe)


def idf_smooth(df: np.ndarray, N: int) -> np.ndarray:
    """Smooth IDF: log10(1 + N / df)  (never zero for rare terms)."""
    df_safe = np.where(df == 0, 1, df)
    return np.log10(1.0 + N / df_safe)


def idf_probabilistic(df: np.ndarray, N: int) -> np.ndarray:
    """Probabilistic IDF: log10((N - df) / df)  [Robertson 1976]."""
    df_safe = np.where(df == 0, 1, df)
    return np.log10(np.maximum(1, (N - df_safe) / df_safe))


def idf_max(df: np.ndarray, N: int) -> np.ndarray:
    """Max-normalized IDF: log10(max_df / df)."""
    max_df  = df.max() if df.max() > 0 else 1
    df_safe = np.where(df == 0, 1, df)
    return np.log10(max_df / df_safe)


# ── Combined TF-IDF ───────────────────────────────────────────────────────────

TF_SCHEMES  = {'raw': tf_raw, 'log': tf_log, 'bool': tf_boolean, 'aug': tf_augmented}
IDF_SCHEMES = {'standard': idf_standard, 'smooth': idf_smooth,
               'prob': idf_probabilistic, 'max': idf_max}


def compute_tfidf(
    freq_matrix: np.ndarray,
    tf_scheme:   str = 'log',
    idf_scheme:  str = 'smooth',
) -> np.ndarray:
    """
    Compute a TF-IDF matrix from a raw frequency matrix.

    Parameters
    ----------
    freq_matrix : np.ndarray, shape (T, D)
    tf_scheme   : 'raw' | 'log' | 'bool' | 'aug'
    idf_scheme  : 'standard' | 'smooth' | 'prob' | 'max'

    Returns
    -------
    np.ndarray  TF-IDF matrix, shape (T, D)
    """
    if tf_scheme not in TF_SCHEMES:
        raise ValueError(f"tf_scheme must be one of {list(TF_SCHEMES)}")
    if idf_scheme not in IDF_SCHEMES:
        raise ValueError(f"idf_scheme must be one of {list(IDF_SCHEMES)}")

    N   = freq_matrix.shape[1]
    tf  = TF_SCHEMES[tf_scheme](freq_matrix)
    df  = np.sum(freq_matrix > 0, axis=1)          # shape (T,)
    idf = IDF_SCHEMES[idf_scheme](df, N)            # shape (T,)
    return tf * idf[:, np.newaxis]


# ── BM25 term weight (standalone, no full-doc loop) ──────────────────────────

def bm25_term_weight(
    freq_matrix:  np.ndarray,
    doc_lengths:  np.ndarray,
    k1: float = 1.2,
    b:  float = 0.75,
) -> np.ndarray:
    """
    Compute the BM25 TF-normalization factor for every (term, doc) pair.

        tf_bm25(t,d) = (k1+1)*f / ( f + k1*(1 - b + b*|d|/avgdl) )

    Parameters
    ----------
    freq_matrix : np.ndarray, shape (T, D)
    doc_lengths : np.ndarray, shape (D,)  — number of tokens per document
    k1, b       : BM25 hyper-parameters

    Returns
    -------
    np.ndarray  shape (T, D)
    """
    avgdl    = doc_lengths.mean() if doc_lengths.mean() > 0 else 1.0
    norm     = 1 - b + b * (doc_lengths / avgdl)   # shape (D,)
    f        = freq_matrix.astype(float)
    return ((k1 + 1) * f) / (f + k1 * norm[np.newaxis, :])


def normalize_l2(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each column (document vector) in place."""
    norms = np.linalg.norm(matrix, axis=0, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms