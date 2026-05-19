"""Tests for ailog.search — similarity and ranking."""

import pytest

from ailog.search import cosine_similarity, rank


def test_cosine_similarity_identical():
    v = [1.0, 0.0, 0.5]
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    assert cosine_similarity([0.0, 0.0], [1.0, 0.5]) == 0.0


def test_rank_orders_by_descending_similarity():
    query = [1.0, 0.0]
    candidates = [("b", [0.0, 1.0]), ("a", [1.0, 0.0]), ("c", [0.9, 0.1])]
    ranked = rank(query, candidates)
    assert [key for key, _ in ranked] == ["a", "c", "b"]
    assert ranked[0][1] == pytest.approx(1.0)


def test_rank_empty_candidates():
    assert rank([1.0, 0.0], []) == []


def test_rank_handles_zero_vector_candidate():
    ranked = rank([1.0, 0.0], [("zero", [0.0, 0.0]), ("hit", [1.0, 0.0])])
    assert ranked[0][0] == "hit"
    assert dict(ranked)["zero"] == 0.0
