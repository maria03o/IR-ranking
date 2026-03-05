"""
ir/boolean_model.py
===================
Boolean retrieval model with AND / OR / NOT query parsing.

Supports:
  - Standard Boolean  (AND, OR, NOT)
  - Extended Boolean  (p-norm model — soft AND/OR with TF-IDF weights)
"""

import re
import numpy as np
from ir.indexing import preprocess


# ── Standard Boolean ──────────────────────────────────────────────────────────

def _term_mask(term: str, terms: list, matrix: np.ndarray) -> np.ndarray:
    """Return a boolean document mask for a single (stemmed) term."""
    if term in terms:
        return matrix[terms.index(term)] > 0
    return np.zeros(matrix.shape[1], dtype=bool)


def boolean_query(
    raw_query: str,
    terms:  list,
    docs:   list,
    matrix: np.ndarray,
) -> list:
    """
    Parse and evaluate a Boolean query.

    Supported syntax (case-insensitive operators)::

        python AND retrieval
        neural OR deep
        information NOT noise
        (language model) AND NOT (binary retrieval)

    Returns
    -------
    list[str]
        Matching document IDs.
    """
    stemmer = __import__('nltk').stem.PorterStemmer()

    def stem(word):
        return stemmer.stem(word.lower())

    # Tokenise the query respecting parentheses
    tokens = re.findall(r'\(|\)|AND|OR|NOT|[A-Za-z]+', raw_query, re.IGNORECASE)

    pos = [0]

    def parse_expr():
        return parse_or()

    def parse_or():
        left = parse_and()
        while pos[0] < len(tokens) and tokens[pos[0]].upper() == 'OR':
            pos[0] += 1
            right = parse_and()
            left  = left | right
        return left

    def parse_and():
        left = parse_not()
        while pos[0] < len(tokens) and tokens[pos[0]].upper() == 'AND':
            pos[0] += 1
            right = parse_not()
            left  = left & right
        return left

    def parse_not():
        if pos[0] < len(tokens) and tokens[pos[0]].upper() == 'NOT':
            pos[0] += 1
            operand = parse_atom()
            return ~operand
        return parse_atom()

    def parse_atom():
        if pos[0] < len(tokens) and tokens[pos[0]] == '(':
            pos[0] += 1
            result = parse_expr()
            if pos[0] < len(tokens) and tokens[pos[0]] == ')':
                pos[0] += 1
            return result
        token = tokens[pos[0]]
        pos[0] += 1
        if token.upper() in ('AND', 'OR', 'NOT'):
            return np.zeros(matrix.shape[1], dtype=bool)
        return _term_mask(stem(token), terms, matrix)

    mask = parse_expr()
    return [d for d, m in zip(docs, mask) if m]


# ── Extended Boolean (p-norm) ─────────────────────────────────────────────────

def extended_boolean_query(
    query_tokens: list,
    terms:  list,
    docs:   list,
    matrix: np.ndarray,
    p: float = 2.0,
    mode: str = 'or',
) -> dict:
    """
    Extended Boolean model (p-norm) — returns a continuous relevance score.

    For OR  (disjunction): sim = ( Σ w_i^p / |Q| ) ^ (1/p)
    For AND (conjunction): sim = 1 - ( Σ (1-w_i)^p / |Q| ) ^ (1/p)

    Here w_i is the normalised TF-IDF weight of query term i in document d.

    Parameters
    ----------
    p : float
        p-norm exponent. p=1 → standard OR/AND, p→∞ → strict OR/AND.
    mode : 'or' | 'and'

    Returns
    -------
    dict[str, float]
        {doc_id: similarity_score}
    """
    indices = [terms.index(t) for t in query_tokens if t in terms]
    if not indices:
        return {d: 0.0 for d in docs}

    Q = len(indices)
    # Normalise weights per column to [0,1]
    col_max = matrix.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1
    W = matrix / col_max   # shape (T, D)

    if mode == 'or':
        scores = (np.sum(W[indices] ** p, axis=0) / Q) ** (1.0 / p)
    else:  # and
        scores = 1.0 - (np.sum((1 - W[indices]) ** p, axis=0) / Q) ** (1.0 / p)

    return dict(zip(docs, scores))