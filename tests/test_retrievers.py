"""Unit tests for ``data.retrievers.classify_query_multi``.

The classifier is the highest-complexity pure-ish logic in the retrieval
pipeline: it parses LLM JSON, filters by confidence threshold, validates
subcategories against the known list, dedupes categories, and caps at 2
entries. These tests mock the OpenAI client and the DB-backed
``_load_known_categories`` so they run with no network and no Postgres.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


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
        from data.retrievers import SearchHit, _hits_from_rows
        rows = [
            (MagicMock(ka_number=f"KA-{i}", title=f"T{i}", category="Noise", subcategories=[]), 0.1 * i)
            for i in range(5)
        ]
        out = _hits_from_rows(rows, k=3)
        assert len(out) == 3
        assert [h.rank for h in out] == [1, 2, 3]
        assert all(isinstance(h, SearchHit) for h in out)

    def test_empty_rows_returns_empty(self):
        from data.retrievers import _hits_from_rows
        assert _hits_from_rows([], k=5) == []