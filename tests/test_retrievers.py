"""Tests for :mod:`data.retrievers`.

Two concerns, both pure-Python (no DB, no OpenAI):

1. ``classify_query_multi`` — the classifier parses LLM JSON, filters by
   confidence, validates subcategories, dedupes, and caps at 2. These mock
   the OpenAI client and the DB-backed ``_load_known_categories``.
2. Hybrid retrieval helpers — the RRF score function and the reranker
   rank-reassignment helper, factored out of the SQL/LLM calls.
"""

from __future__ import annotations

import json
import math
from unittest.mock import MagicMock, patch

import pytest

from data.retrievers import RRF_K, SearchHit, _apply_rerank, _rrf_score


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


KNOWN_CATEGORIES = ["Noise", "Sanitation", "Housing & Buildings"]
KNOWN_SUBS: dict[str, list[str]] = {
    "Noise": ["Loud Music", "Barking Dogs"],
    "Sanitation": ["Recycling", "Trash"],
    "Housing & Buildings": ["Repairs", "Heat"],
}


def _mock_client(response_payload: dict) -> MagicMock:
    """A fake OpenAI client whose chat.completions.create returns payload."""
    client = MagicMock()
    message = MagicMock()
    message.content = json.dumps(response_payload)
    choice = MagicMock()
    choice.message = message
    resp = MagicMock()
    resp.choices = [choice]
    client.chat.completions.create.return_value = resp
    return client


@pytest.fixture()
def patched_categories():
    with patch(
        "data.retrievers._load_known_categories",
        return_value=(KNOWN_CATEGORIES, KNOWN_SUBS),
    ):
        yield


def _classify(client: MagicMock, payload: dict):
    from data.retrievers import classify_query_multi
    return classify_query_multi("some query", client=client, prompt_override=None)


def _hit(rank: int, ka: str = "KA-x", distance: float = 0.5) -> SearchHit:
    return SearchHit(
        ka_number=ka,
        title=ka,
        category="Health",
        subcategories=[],
        distance=distance,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# classify_query_multi
# ---------------------------------------------------------------------------


class TestClassifyQueryMultiHappyPath:
    def test_single_confident_category_with_subcategory(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.9},
        ]})
        out = _classify(client, {})
        assert out == [("Noise", "Loud Music")]

    def test_two_categories_returned_in_confidence_order(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Sanitation", "subcategory": "Recycling", "confidence": 0.7},
            {"category": "Noise", "subcategory": None, "confidence": 0.9},
        ]})
        out = _classify(client, {})
        # Sorted by confidence descending → Noise first.
        assert out == [("Noise", None), ("Sanitation", "Recycling")]

    def test_category_without_subcategory(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": None, "confidence": 0.8},
        ]})
        assert _classify(client, {}) == [("Noise", None)]


class TestClassifyQueryMultiFiltering:
    def test_drops_entries_below_confidence_threshold(self, patched_categories):
        # Threshold is 0.4.
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.3},
        ]})
        assert _classify(client, {}) == []

    def test_drops_unknown_category(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Wildlife", "subcategory": None, "confidence": 0.9},
        ]})
        assert _classify(client, {}) == []

    def test_nulls_subcategory_not_in_known_list(self, patched_categories):
        # "Barking" is not a known subcategory of Noise → subcategory becomes None.
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Barking", "confidence": 0.9},
        ]})
        out = _classify(client, {})
        assert out == [("Noise", None)]

    def test_dedupes_duplicate_categories(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.9},
            {"category": "Noise", "subcategory": "Barking Dogs", "confidence": 0.8},
        ]})
        out = _classify(client, {})
        # Second Noise entry is dropped (seen_cats dedupe).
        assert out == [("Noise", "Loud Music")]

    def test_caps_at_two_entries(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.9},
            {"category": "Sanitation", "subcategory": "Recycling", "confidence": 0.8},
            {"category": "Housing & Buildings", "subcategory": "Heat", "confidence": 0.7},
        ]})
        out = _classify(client, {})
        assert len(out) == 2
        # The [:2] happens before confidence sorting, so the first two raw
        # entries are kept. Pin this behavior.
        assert ("Noise", "Loud Music") in out
        assert ("Sanitation", "Recycling") in out

    def test_second_entry_below_0_5_confidence_still_included_if_first_passes(self, patched_categories):
        # The code only filters on the 0.4 threshold; the "above 0.5" rule
        # is prompt instruction, not enforced in code.
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.9},
            {"category": "Sanitation", "subcategory": None, "confidence": 0.45},
        ]})
        out = _classify(client, {})
        assert len(out) == 2  # 0.45 > 0.4 so it passes


class TestClassifyQueryMultiAbstain:
    def test_empty_categories_array_abstains(self, patched_categories):
        client = _mock_client({"categories": []})
        assert _classify(client, {}) == []

    def test_all_entries_filtered_out_abstains(self, patched_categories):
        client = _mock_client({"categories": [
            {"category": "Noise", "subcategory": "Loud Music", "confidence": 0.1},  # below threshold
            {"category": "Wildlife", "subcategory": None, "confidence": 0.9},       # unknown cat
        ]})
        assert _classify(client, {}) == []


class TestClassifyQueryMultiPromptOverride:
    def test_prompt_override_forwarded_to_client(self, patched_categories):
        client = _mock_client({"categories": []})
        from data.retrievers import classify_query_multi
        override = {"system": "custom system", "user_instruction": "custom user"}
        classify_query_multi("q", client=client, prompt_override=override)
        kwargs = client.chat.completions.create.call_args.kwargs
        messages = kwargs["messages"]
        assert messages[0]["content"] == "custom system"
        assert "custom user" in messages[1]["content"]

    def test_default_prompt_used_when_no_override(self, patched_categories):
        client = _mock_client({"categories": []})
        from data.retrievers import DEFAULT_SYSTEM, classify_query_multi
        classify_query_multi("q", client=client, prompt_override=None)
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        assert messages[0]["content"] == DEFAULT_SYSTEM


class TestHitsFromRows:
    def test_caps_at_k(self):
        from data.retrievers import SearchHit as SH, _hits_from_rows
        rows = [
            (MagicMock(ka_number=f"KA-{i}", title=f"T{i}", category="Noise", subcategories=[]), 0.1 * i)
            for i in range(5)
        ]
        out = _hits_from_rows(rows, k=3)
        assert len(out) == 3
        assert [h.rank for h in out] == [1, 2, 3]
        assert all(isinstance(h, SH) for h in out)

    def test_empty_rows_returns_empty(self):
        from data.retrievers import _hits_from_rows
        assert _hits_from_rows([], k=5) == []


# ---------------------------------------------------------------------------
# Hybrid retrieval helpers (RRF + rerank)
# ---------------------------------------------------------------------------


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


def test_apply_rerank_full_reorder():
    hits = [_hit(1, "KA-a"), _hit(2, "KA-b"), _hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[3, 1, 2], k=3)
    assert [h.ka_number for h in out] == ["KA-c", "KA-a", "KA-b"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert out[0].distance == hits[2].distance


def test_apply_rerank_partial_order_fills_from_original():
    hits = [_hit(1, "KA-a"), _hit(2, "KA-b"), _hit(3, "KA-c"), _hit(4, "KA-d")]
    out = _apply_rerank(hits, order=[4, 2], k=4)
    assert [h.ka_number for h in out] == ["KA-d", "KA-b", "KA-a", "KA-c"]


def test_apply_rerank_truncates_to_k():
    hits = [_hit(1, "KA-a"), _hit(2, "KA-b"), _hit(3, "KA-c"), _hit(4, "KA-d")]
    out = _apply_rerank(hits, order=[3, 1, 4, 2], k=2)
    assert len(out) == 2
    assert [h.ka_number for h in out] == ["KA-c", "KA-a"]


def test_apply_rerank_ignores_invalid_indices():
    hits = [_hit(1, "KA-a"), _hit(2, "KA-b")]
    out = _apply_rerank(hits, order=[99, 1, 1, 2], k=2)
    assert [h.ka_number for h in out] == ["KA-a", "KA-b"]


def test_apply_rerank_empty_order_keeps_original_order():
    hits = [_hit(1, "KA-a"), _hit(2, "KA-b"), _hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[], k=3)
    assert [h.ka_number for h in out] == ["KA-a", "KA-b", "KA-c"]
    assert [h.rank for h in out] == [1, 2, 3]


def test_apply_rerank_ranks_are_sequential():
    hits = [_hit(5, "KA-a"), _hit(12, "KA-b"), _hit(3, "KA-c")]
    out = _apply_rerank(hits, order=[3, 5, 12], k=3)
    assert [h.rank for h in out] == [1, 2, 3]