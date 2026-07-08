"""Pure-Python tests for the hybrid retrieval helpers in :mod:`data.retrievers`.

No DB, no OpenAI — just the RRF score function and the reranker rank-reassignment
helper, both factored out of the SQL/LLM calls so they're testable in isolation.
"""

from __future__ import annotations

import math

import pytest

from data.retrievers import RRF_K, SearchHit, _apply_rerank, _rrf_score


def hit(rank: int, ka: str = "KA-x", distance: float = 0.5) -> SearchHit:
    return SearchHit(
        ka_number=ka,
        title=ka,
        category="Health",
        subcategories=[],
        distance=distance,
        rank=rank,
    )


# --- _rrf_score --------------------------------------------------------------


def test_rrf_both_present():
    score = _rrf_score(rank_dense=1, rank_bm25=1, k=60)
    assert math.isclose(score, 2 * (1 / 61))


def test_rrf_dense_only():
    score = _rrf_score(rank_dense=1, rank_bm25=None, k=60)
    assert math.isclose(score, 1 / 61)


def test_rrf_bm25_only():
    score = _rrf_score(rank_dense=None, rank_bm25=3, k=60)
    assert math.isclose(score, 1 / 63)


def test_rrf_both_absent():
    assert _rrf_score(rank_dense=None, rank_bm25=None, k=60) == 0.0


def test_rrf_uses_default_k_constant():
    # Default k should match the module RRF_K constant (60).
    score_default = _rrf_score(rank_dense=1, rank_bm25=None)
    score_explicit = _rrf_score(rank_dense=1, rank_bm25=None, k=RRF_K)
    assert math.isclose(score_default, score_explicit)


def test_rrf_higher_rank_scores_higher():
    s1 = _rrf_score(rank_dense=1, rank_bm25=None)
    s2 = _rrf_score(rank_dense=10, rank_bm25=None)
    assert s1 > s2


# --- _apply_rerank -----------------------------------------------------------


def test_apply_rerank_full_reorder():
    hits = [hit(1, "KA-a"), hit(2, "KA-b"), hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[3, 1, 2], k=3)
    assert [h.ka_number for h in out] == ["KA-c", "KA-a", "KA-b"]
    # ranks reassigned 1..k in new order
    assert [h.rank for h in out] == [1, 2, 3]
    # original distances preserved
    assert out[0].distance == hits[2].distance


def test_apply_rerank_partial_order_fills_from_original():
    """LLM returns fewer than k indices — remaining slots keep hybrid order."""
    hits = [hit(1, "KA-a"), hit(2, "KA-b"), hit(3, "KA-c"), hit(4, "KA-d")]
    out = _apply_rerank(hits, order=[4, 2], k=4)
    assert [h.ka_number for h in out] == ["KA-d", "KA-b", "KA-a", "KA-c"]


def test_apply_rerank_truncates_to_k():
    hits = [hit(1, "KA-a"), hit(2, "KA-b"), hit(3, "KA-c"), hit(4, "KA-d")]
    out = _apply_rerank(hits, order=[3, 1, 4, 2], k=2)
    assert len(out) == 2
    assert [h.ka_number for h in out] == ["KA-c", "KA-a"]


def test_apply_rerank_ignores_invalid_indices():
    hits = [hit(1, "KA-a"), hit(2, "KA-b")]
    out = _apply_rerank(hits, order=[99, 1, 1, 2], k=2)
    # 99 ignored, duplicate 1 ignored
    assert [h.ka_number for h in out] == ["KA-a", "KA-b"]


def test_apply_rerank_empty_order_keeps_original_order():
    hits = [hit(1, "KA-a"), hit(2, "KA-b"), hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[], k=3)
    assert [h.ka_number for h in out] == ["KA-a", "KA-b", "KA-c"]
    assert [h.rank for h in out] == [1, 2, 3]


def test_apply_rerank_ranks_are_sequential():
    hits = [hit(5, "KA-a"), hit(12, "KA-b"), hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[3, 5, 12], k=3)
    assert [h.rank for h in out] == [1, 2, 3]