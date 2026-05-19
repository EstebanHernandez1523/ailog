"""Similarity scoring for ailog semantic search."""

from collections.abc import Sequence

import numpy as np


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two vectors; 0.0 if either is a zero vector."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def rank(query_vec: Sequence[float], candidates: list[tuple]) -> list[tuple]:
    """Rank candidates by cosine similarity to `query_vec`.

    `candidates` is a list of (key, vector). Returns (key, score) pairs sorted
    by descending score, scored with a single vectorized matmul.
    """
    if not candidates:
        return []

    keys = [key for key, _ in candidates]
    matrix = np.array([vec for _, vec in candidates], dtype=np.float32)
    query = np.array(query_vec, dtype=np.float32)

    query_norm = float(np.linalg.norm(query))
    row_norms = np.linalg.norm(matrix, axis=1)
    denom = row_norms * query_norm

    scores = np.zeros(len(keys), dtype=np.float32)
    nonzero = denom != 0
    scores[nonzero] = (matrix[nonzero] @ query) / denom[nonzero]

    order = np.argsort(-scores)
    return [(keys[i], float(scores[i])) for i in order]
