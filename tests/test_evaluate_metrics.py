"""Pure unit tests for eval-harness functions.

Covers ``data.evaluate.mechanical_metrics`` / ``aggregate`` and
``data.auto_eval.extract_failures`` / ``format_failure_report``. These
are the pure functions that turn LLM eval output into metrics — easy to
break silently and easy to test.
"""

from __future__ import annotations

import statistics

import pytest

from data.auto_eval import FailureReport, extract_failures, format_failure_report
from data.evaluate import QueryResult, aggregate, mechanical_metrics
from data.retrievers import SearchHit


def _hit(ka: str, rank: int, category: str = "Noise") -> SearchHit:
    return SearchHit(
        ka_number=ka,
        title=f"Title for {ka}",
        category=category,
        subcategories=[],
        distance=0.1 * rank,
        rank=rank,
    )


# ── mechanical_metrics ────────────────────────────────────────────────


class TestMechanicalMetrics:
    def test_recall_and_rr_when_gt_at_rank_1(self):
        hits = [_hit("KA-1", 1), _hit("KA-2", 2)]
        recall, rr, top_cat = mechanical_metrics(hits, "KA-1", "Noise")
        assert recall == 1
        assert rr == 1.0
        assert top_cat is True  # hits[0].category matches gt category

    def test_recall_and_rr_when_gt_at_rank_3(self):
        hits = [_hit("KA-9", 1), _hit("KA-8", 2), _hit("KA-1", 3)]
        recall, rr, _ = mechanical_metrics(hits, "KA-1", "Noise")
        assert recall == 1
        assert rr == pytest.approx(1 / 3)

    def test_no_recall_when_gt_absent(self):
        hits = [_hit("KA-9", 1), _hit("KA-8", 2)]
        recall, rr, _ = mechanical_metrics(hits, "KA-1", "Noise")
        assert recall == 0
        assert rr == 0.0

    def test_empty_hits_zero_recall(self):
        recall, rr, top_cat = mechanical_metrics([], "KA-1", "Noise")
        assert recall == 0
        assert rr == 0.0
        assert top_cat is False  # bool([]) is False

    def test_top_cat_correct_uses_first_hit_category(self):
        hits = [_hit("KA-1", 1, category="Sanitation"), _hit("KA-2", 2, category="Noise")]
        _, _, top_cat = mechanical_metrics(hits, "KA-1", "Noise")
        assert top_cat is False  # hits[0].category is Sanitation, gt is Noise


# ── aggregate ─────────────────────────────────────────────────────────


def _result(**overrides) -> QueryResult:
    base = dict(
        ka_number="KA-1", title="T", category="Noise", query_type="direct", query="q",
        recall_at_k=0, reciprocal_rank=0.0, top_hit_category_correct=False,
        judge_correct=False, judge_score=0,
    )
    base.update(overrides)
    return QueryResult(**base)


class TestAggregate:
    def test_empty_list_raises(self):
        # aggregate divides by len(results); empty list would divide by zero.
        # Pin the current behavior (it raises) so a future guard is noticed.
        with pytest.raises(ZeroDivisionError):
            aggregate([])

    def test_single_perfect_result(self):
        r = _result(recall_at_k=1, reciprocal_rank=1.0, top_hit_category_correct=True,
                    judge_correct=True, judge_score=5)
        out = aggregate([r])
        assert out["n"] == 1
        assert out["recall_at_k"] == 1.0
        assert out["mrr"] == 1.0
        assert out["top_hit_category_correct"] == 1.0
        assert out["judge_correct"] == 1.0
        assert out["judge_avg_score"] == 5.0

    def test_mixed_results_averaged(self):
        results = [
            _result(recall_at_k=1, reciprocal_rank=1.0, top_hit_category_correct=True,
                    judge_correct=True, judge_score=5),
            _result(recall_at_k=0, reciprocal_rank=0.0, top_hit_category_correct=False,
                    judge_correct=False, judge_score=1),
        ]
        out = aggregate(results)
        assert out["n"] == 2
        assert out["recall_at_k"] == 0.5
        assert out["mrr"] == 0.5
        assert out["judge_avg_score"] == statistics.mean([5, 1])


# ── extract_failures ──────────────────────────────────────────────────


def _per_query(*, ka="KA-1", category="Noise", classified=None, recall=0, query="q", qtype="direct"):
    return {
        "ka_number": ka,
        "category": category,
        "classified_categories": classified or [],
        "recall_at_k": recall,
        "query": query,
        "query_type": qtype,
        "hits": [],
    }


class TestExtractFailures:
    def test_empty_input_yields_empty_report(self):
        fr = extract_failures([])
        assert fr.total == 0
        assert fr.wrong_category == []
        assert fr.correct_category_miss == []
        assert fr.null_count == 0

    def test_null_classification_counted(self):
        # Empty classified_categories → null (abstain).
        per_query = [_per_query(classified=[])]
        fr = extract_failures(per_query)
        assert fr.null_count == 1
        assert fr.wrong_category == []
        assert fr.correct_category_miss == []

    def test_wrong_category_miss(self):
        # Recall=0, classifier picked a category that isn't gt.
        per_query = [_per_query(category="Noise", classified=[("Sanitation", None)], recall=0)]
        fr = extract_failures(per_query)
        assert len(fr.wrong_category) == 1
        assert fr.correct_category_miss == []

    def test_correct_category_but_missed(self):
        # Recall=0, but gt category IS in the top-2.
        per_query = [_per_query(category="Noise", classified=[("Noise", None), ("Sanitation", None)], recall=0)]
        fr = extract_failures(per_query)
        assert fr.correct_category_miss == [per_query[0]]
        assert fr.wrong_category == []

    def test_recall_hit_is_not_a_miss(self):
        # Recall=1 → not a failure even if classifier was wrong.
        per_query = [_per_query(classified=[("Sanitation", None)], recall=1)]
        fr = extract_failures(per_query)
        assert fr.wrong_category == []
        assert fr.correct_category_miss == []

    def test_mix_classified_correctly(self):
        per_query = [
            _per_query(ka="KA-1", category="Noise", classified=[], recall=0),                  # null + miss
            _per_query(ka="KA-2", category="Noise", classified=[("Sanitation", None)], recall=0),  # wrong cat
            _per_query(ka="KA-3", category="Noise", classified=[("Noise", None)], recall=0),   # correct cat miss
            _per_query(ka="KA-4", category="Noise", classified=[("Noise", None)], recall=1),   # hit
        ]
        fr = extract_failures(per_query)
        assert fr.total == 4
        assert fr.null_count == 1
        assert len(fr.wrong_category) == 1
        assert len(fr.correct_category_miss) == 1
        assert fr.wrong_category[0]["ka_number"] == "KA-2"
        assert fr.correct_category_miss[0]["ka_number"] == "KA-3"


# ── format_failure_report ─────────────────────────────────────────────


class TestFormatFailureReport:
    def test_empty_report_renders_without_error(self):
        fr = FailureReport(total=10)
        out = format_failure_report(fr)
        assert "Wrong-category misses: 0" in out
        assert "Never abstained" in out  # null_count == 0 → "Never abstained"

    def test_renders_wrong_category_confusion(self):
        fr = FailureReport(total=5, null_count=1)
        fr.wrong_category = [
            {"category": "Noise", "classified_categories": [("Sanitation", None)],
             "query": "loud music at night", "query_type": "direct", "hits": []},
            {"category": "Noise", "classified_categories": [("Sanitation", None)],
             "query": "another noise", "query_type": "noisy", "hits": []},
        ]
        out = format_failure_report(fr)
        assert "Wrong-category misses: 2" in out
        assert "2x  gt=Noise" in out
        assert "Sanitation" in out
        assert "Abstained 1 times" in out

    def test_renders_correct_category_miss(self):
        fr = FailureReport(total=3)
        fr.correct_category_miss = [
            {"category": "Noise", "classified_categories": [("Noise", None)],
             "query": "loud", "query_type": "direct", "hits": [{"ka_number": "KA-X"}]},
        ]
        out = format_failure_report(fr)
        assert "Correct category in top-2" in out
        assert "KA-X" in out