"""Tests for the search API router.

The retrievers (``naive_search`` / ``category_enhanced_search`` /
``hybrid_search`` / ``hybrid_reranked_search``) are mocked at the router's
import boundary so no DB or OpenAI calls happen. Uses ``api_client_no_db``
so these run even without docker compose up.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from data.retrievers import SearchHit


def _hit(ka: str = "KA-1", title: str = "Recycling Collection", category: str = "Sanitation") -> SearchHit:
    return SearchHit(
        ka_number=ka,
        title=title,
        category=category,
        subcategories=["Recycling"],
        distance=0.123,
        rank=1,
    )


@pytest.fixture()
def patched_retrievers():
    """Patch all four retriever functions in the search router module."""
    hits = [_hit()]
    classification = [("Sanitation", "Recycling")]
    with patch(
        "api.routers.search.naive_search", return_value=hits
    ) as naive_mock, patch(
        "api.routers.search.category_enhanced_search",
        return_value=(hits, classification),
    ) as cat_mock, patch(
        "api.routers.search.hybrid_search", return_value=hits
    ) as hybrid_mock, patch(
        "api.routers.search.hybrid_reranked_search", return_value=hits
    ) as reranked_mock:
        yield naive_mock, cat_mock, hybrid_mock, reranked_mock


class TestSearchOk:
    def test_hybrid_reranked_default_strategy(self, api_client_no_db, patched_retrievers):
        _naive, _cat, _hybrid, reranked_mock = patched_retrievers
        resp = api_client_no_db.get("/api/search?q=loud+music")
        assert resp.status_code == 200
        body = resp.json()
        assert body["query"] == "loud music"
        assert body["strategy"] == "hybrid-reranked"
        assert len(body["hits"]) == 1
        assert body["hits"][0]["ka_number"] == "KA-1"
        assert body["hits"][0]["agency"] == "DSNY"  # inferred from "Recycling Collection"
        assert body["classification"] == []  # hybrid-reranked produces no classification
        reranked_mock.assert_called_once()
        _naive.assert_not_called()
        _cat.assert_not_called()
        _hybrid.assert_not_called()

    def test_naive_strategy_does_not_classify(self, api_client_no_db, patched_retrievers):
        naive_mock, _cat, _hybrid, _reranked = patched_retrievers
        resp = api_client_no_db.get("/api/search?q=noise&strategy=naive")
        assert resp.status_code == 200
        body = resp.json()
        assert body["strategy"] == "naive"
        assert body["classification"] == []  # naive path produces no classification
        naive_mock.assert_called_once()

    def test_hybrid_strategy_does_not_classify(self, api_client_no_db, patched_retrievers):
        _naive, _cat, hybrid_mock, _reranked = patched_retrievers
        resp = api_client_no_db.get("/api/search?q=noise&strategy=hybrid")
        assert resp.status_code == 200
        body = resp.json()
        assert body["strategy"] == "hybrid"
        assert body["classification"] == []
        hybrid_mock.assert_called_once()

    def test_category_enhanced_strategy_classifies(self, api_client_no_db, patched_retrievers):
        _naive, cat_mock, _hybrid, _reranked = patched_retrievers
        resp = api_client_no_db.get("/api/search?q=noise&strategy=category-enhanced")
        assert resp.status_code == 200
        body = resp.json()
        assert body["strategy"] == "category-enhanced"
        assert body["classification"] == [{"category": "Sanitation", "subcategory": "Recycling"}]
        cat_mock.assert_called_once()

    def test_k_param_forwarded(self, api_client_no_db, patched_retrievers):
        api_client_no_db.get("/api/search?q=noise&k=15")
        _naive, _cat, _hybrid, reranked_mock = patched_retrievers
        assert reranked_mock.call_args.kwargs["k"] == 15

    def test_query_is_stripped_before_search(self, api_client_no_db, patched_retrievers):
        api_client_no_db.get("/api/search?q=%20%20noise%20%20")
        _naive, _cat, _hybrid, reranked_mock = patched_retrievers
        assert reranked_mock.call_args.args[0] == "noise"


class TestSearchValidation:
    def test_missing_q_returns_422(self, api_client_no_db):
        # q is required (Query(...))
        assert api_client_no_db.get("/api/search").status_code == 422

    def test_empty_q_returns_422(self, api_client_no_db):
        # min_length=1 on the validator
        assert api_client_no_db.get("/api/search?q=").status_code == 422

    def test_whitespace_only_q_returns_400(self, api_client_no_db):
        # passes min_length=1 (" "), then stripped to empty → explicit 400
        resp = api_client_no_db.get("/api/search?q=%20")
        assert resp.status_code == 400
        assert resp.headers.get("X-What-To-Do") is not None

    def test_invalid_strategy_returns_422(self, api_client_no_db):
        # pattern="^(naive|category-enhanced|hybrid|hybrid-reranked)$"
        assert api_client_no_db.get("/api/search?q=x&strategy=bogus").status_code == 422

    def test_k_below_min_returns_422(self, api_client_no_db):
        assert api_client_no_db.get("/api/search?q=x&k=0").status_code == 422

    def test_k_above_max_returns_422(self, api_client_no_db):
        assert api_client_no_db.get("/api/search?q=x&k=999").status_code == 422


class TestSearchFailures:
    def test_503_when_default_retriever_raises(self, api_client_no_db, patched_retrievers):
        _naive, _cat, _hybrid, reranked_mock = patched_retrievers
        reranked_mock.side_effect = RuntimeError("db connection lost")
        resp = api_client_no_db.get("/api/search?q=noise")
        assert resp.status_code == 503
        assert "RuntimeError" in resp.json()["detail"]
        assert resp.headers.get("X-What-To-Do") is not None

    def test_503_on_naive_strategy_error(self, api_client_no_db, patched_retrievers):
        naive_mock, _cat, _hybrid, _reranked = patched_retrievers
        naive_mock.side_effect = ConnectionError("openai down")
        resp = api_client_no_db.get("/api/search?q=noise&strategy=naive")
        assert resp.status_code == 503
        assert "ConnectionError" in resp.json()["detail"]


@pytest.mark.db
def test_health_endpoint(api_client):
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}