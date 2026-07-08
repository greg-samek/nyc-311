"""Tests for the deterministic evaluators in :mod:`data.eval_core`.

These are pure-Python tests — no DB, no OpenAI — that construct
`EvaluatorContext` dummies and assert the metric values for the three
deterministic evaluators (RecallAtK, ReciprocalRank, TopHitCategoryCorrect)
plus the `_aggregate` / `_case_record` summary key shape.
"""

from __future__ import annotations

import math

import pytest
from pydantic_evals.evaluators import EvaluatorContext
from pydantic_evals.otel import SpanTree

from data.eval_core import (
    CaseMeta,
    GroundTruth,
    HitDetail,
    RecallAtK,
    ReciprocalRank,
    SearchResult,
    TopHitCategoryCorrect,
    _aggregate,
    _case_record,
)


GT = GroundTruth(ka_number="KA-1", title="T", category="Health", help_text_preview="x")
META = CaseMeta(ka_number="KA-1", title="T", category="Health", query_type="direct")
SPAN_TREE = SpanTree()


def make_ctx(output: SearchResult, expected: GroundTruth | None = GT) -> EvaluatorContext:
    """Construct a minimal EvaluatorContext with dummies for the span tree/attrs."""
    return EvaluatorContext(
        name="c",
        inputs="query",
        metadata=META,
        expected_output=expected,
        output=output,
        duration=0.0,
        _span_tree=SPAN_TREE,
        attributes={},
        metrics={},
    )


def hit(ka: str, rank: int, category: str = "Health") -> HitDetail:
    return HitDetail(ka_number=ka, title=ka, category=category, rank=rank, distance=0.1)


# --- RecallAtK ---------------------------------------------------------------


def test_recall_hit_at_1():
    out = SearchResult(strategy="naive", hits=[hit("KA-1", 1)])
    assert RecallAtK().evaluate(make_ctx(out)) == {"recall_at_k": 1.0}


def test_recall_hit_at_3():
    out = SearchResult(
        strategy="naive",
        hits=[hit("KA-9", 1), hit("KA-2", 2), hit("KA-1", 3)],
    )
    assert RecallAtK().evaluate(make_ctx(out)) == {"recall_at_k": 1.0}


def test_recall_miss():
    out = SearchResult(strategy="naive", hits=[hit("KA-9", 1), hit("KA-2", 2)])
    assert RecallAtK().evaluate(make_ctx(out)) == {"recall_at_k": 0.0}


def test_recall_empty_hits():
    out = SearchResult(strategy="naive", hits=[])
    assert RecallAtK().evaluate(make_ctx(out)) == {"recall_at_k": 0.0}


def test_recall_no_expected_output():
    out = SearchResult(strategy="naive", hits=[hit("KA-1", 1)])
    assert RecallAtK().evaluate(make_ctx(out, expected=None)) == {"recall_at_k": 0.0}


# --- ReciprocalRank ----------------------------------------------------------


def test_reciprocal_rank_hit_at_1():
    out = SearchResult(strategy="naive", hits=[hit("KA-1", 1)])
    assert ReciprocalRank().evaluate(make_ctx(out)) == {"reciprocal_rank": 1.0}


def test_reciprocal_rank_hit_at_3():
    out = SearchResult(
        strategy="naive",
        hits=[hit("KA-9", 1), hit("KA-2", 2), hit("KA-1", 3)],
    )
    result = ReciprocalRank().evaluate(make_ctx(out))
    assert math.isclose(result["reciprocal_rank"], 1 / 3)


def test_reciprocal_rank_miss():
    out = SearchResult(strategy="naive", hits=[hit("KA-9", 1)])
    assert ReciprocalRank().evaluate(make_ctx(out)) == {"reciprocal_rank": 0.0}


def test_reciprocal_rank_empty_hits():
    out = SearchResult(strategy="naive", hits=[])
    assert ReciprocalRank().evaluate(make_ctx(out)) == {"reciprocal_rank": 0.0}


def test_reciprocal_rank_no_expected_output():
    out = SearchResult(strategy="naive", hits=[hit("KA-1", 1)])
    assert ReciprocalRank().evaluate(make_ctx(out, expected=None)) == {"reciprocal_rank": 0.0}


# --- TopHitCategoryCorrect ---------------------------------------------------


def test_top_hit_category_correct_match():
    out = SearchResult(strategy="naive", hits=[hit("KA-9", 1, category="Health")])
    assert TopHitCategoryCorrect().evaluate(make_ctx(out)) == {"top_hit_category_correct": True}


def test_top_hit_category_correct_mismatch():
    out = SearchResult(strategy="naive", hits=[hit("KA-9", 1, category="Housing")])
    assert TopHitCategoryCorrect().evaluate(make_ctx(out)) == {"top_hit_category_correct": False}


def test_top_hit_category_correct_empty_hits():
    out = SearchResult(strategy="naive", hits=[])
    assert TopHitCategoryCorrect().evaluate(make_ctx(out)) == {"top_hit_category_correct": False}


def test_top_hit_category_correct_no_expected_output():
    out = SearchResult(strategy="naive", hits=[hit("KA-9", 1, category="Health")])
    assert TopHitCategoryCorrect().evaluate(make_ctx(out, expected=None)) == {
        "top_hit_category_correct": False
    }


# --- _aggregate / _case_record key shape -------------------------------------


def _dummy_report_case(
    recall: float = 1.0,
    rr: float = 1.0,
    top_cat: bool = True,
    judge_correct: bool = True,
    judge_score: float = 1.0,
    judge_reasoning: str = "ok",
    classified: list[tuple[str, str | None]] | None = None,
) -> object:
    """Build an object shaped like a ReportCase with the dicts _case_record reads."""
    from dataclasses import dataclass, field as dc_field
    from typing import Any

    @dataclass
    class FakeEvalResult:
        value: Any
        reason: str | None = None

    @dataclass
    class FakeReportCase:
        name: str
        inputs: str
        metadata: CaseMeta
        output: SearchResult
        scores: dict
        assertions: dict
        task_duration: float = 0.1

    out = SearchResult(
        strategy="category_enhanced",
        hits=[hit("KA-1", 1)],
        classified_categories=classified or [],
    )
    return FakeReportCase(
        name="KA-1:direct",
        inputs="query",
        metadata=META,
        output=out,
        scores={
            "recall_at_k": FakeEvalResult(recall),
            "reciprocal_rank": FakeEvalResult(rr),
            "judge_score": FakeEvalResult(judge_score),
        },
        assertions={
            "top_hit_category_correct": FakeEvalResult(top_cat),
            "judge_correct": FakeEvalResult(judge_correct, judge_reasoning),
        },
    )


def test_case_record_keys_and_types():
    rc = _dummy_report_case()
    row = _case_record(rc, "category_enhanced")
    expected_keys = {
        "case_name", "ka_number", "title", "category", "query_type", "query",
        "hits", "classified_categories", "recall_at_k", "reciprocal_rank",
        "top_hit_category_correct", "judge_correct", "judge_score",
        "judge_reasoning", "error", "duration",
    }
    assert set(row.keys()) == expected_keys
    assert row["ka_number"] == "KA-1"
    assert row["query_type"] == "direct"
    assert row["recall_at_k"] == 1
    assert row["reciprocal_rank"] == 1.0
    assert row["top_hit_category_correct"] is True
    assert row["judge_correct"] is True
    assert row["judge_score"] == 1.0
    assert row["judge_reasoning"] == "ok"
    assert isinstance(row["hits"], list)
    assert row["hits"][0]["ka_number"] == "KA-1"
    assert row["classified_categories"] == []


def test_case_record_carries_classified_categories():
    rc = _dummy_report_case(classified=[("Health", None), ("Housing", "Repairs")])
    row = _case_record(rc, "category_enhanced")
    assert row["classified_categories"] == [("Health", None), ("Housing", "Repairs")]


def test_aggregate_key_shape_and_values():
    rows = [
        {"recall_at_k": 1, "reciprocal_rank": 1.0, "top_hit_category_correct": True,
         "judge_correct": True, "judge_score": 1.0},
        {"recall_at_k": 0, "reciprocal_rank": 0.0, "top_hit_category_correct": False,
         "judge_correct": False, "judge_score": 0.0},
    ]
    agg = _aggregate(rows)
    assert set(agg.keys()) == {
        "n", "recall_at_k", "mrr", "top_hit_category_correct",
        "judge_correct", "judge_avg_score",
    }
    assert agg["n"] == 2
    assert agg["recall_at_k"] == 0.5
    assert agg["mrr"] == 0.5
    assert agg["top_hit_category_correct"] == 0.5
    assert agg["judge_correct"] == 0.5
    assert agg["judge_avg_score"] == 0.5


def test_aggregate_empty():
    agg = _aggregate([])
    assert agg["n"] == 0
    assert agg["recall_at_k"] == 0.0


def test_case_record_reciprocal_rank_zero_is_valid():
    """A miss should produce recall 0 and reciprocal_rank 0, not raise."""
    rc = _dummy_report_case(recall=0.0, rr=0.0, top_cat=False, judge_correct=False, judge_score=0.0, judge_reasoning="")
    row = _case_record(rc, "naive")
    assert row["recall_at_k"] == 0
    assert row["reciprocal_rank"] == 0.0