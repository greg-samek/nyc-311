"""Shared core for the NYC 311 retrieval evaluation harness.

Built on `pydantic-evals`: one `Dataset` of 400 cases (200 golden entries ×
{direct, noisy} query types) is run twice — once with a naive retrieval task,
once with a category-enhanced task — yielding two `EvaluationReport`s keyed by
strategy. Strategy is the identity of the report, never inferred from the
results (fixing the legacy bug where category-enhanced queries whose
classifier abstained were misfiled into the naive bucket).

Deterministic metrics (recall@k, reciprocal rank, top-hit-category correct)
are custom `Evaluator`s; the LLM-as-judge is the built-in `LLMJudge`
(`openai:gpt-4o-mini`, 0–1 score scale — accepted break from the legacy 0–5
scale). Both the `data.evaluate` CLI and `data.auto_eval` call `run_eval`
in-process so there is no subprocess/tempfile coupling.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Literal

import anyio
import os
from openai import OpenAI
from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, EvaluatorOutput
from pydantic_evals.evaluators.common import LLMJudge, ModelSettings
from pydantic_evals.reporting import EvaluationReport
from sqlalchemy import select

from data.retrievers import (
    RERANK_CANDIDATES,
    SearchHit,
    category_enhanced_search,
    hybrid_reranked_search,
    hybrid_search,
    naive_search,
)
from shared.database import SessionLocal
from shared.models import Article


HELP_TEXT_PREVIEW_CHARS = 600
JUDGE_MODEL = "openai:gpt-4o-mini"

RETRIEVAL_RUBRIC = (
    "You are grading an NYC 311 retrieval system. The Output is a JSON object "
    "describing the retrieved articles (each with ka_number, title, category, "
    "and a help_text_preview). The ExpectedOutput is the ground-truth article "
    "that should have been retrieved. The Input is the resident's query.\n\n"
    "Pass (pass=true, score=1.0) if the retrieved set would let a resident "
    "answer their question — the ground-truth article (by ka_number) is "
    "present, OR the retrieved articles collectively cover the same information "
    "as the ground-truth help_text_preview. Fail (pass=false, score=0.0) if the "
    "retrieved set is missing the ground-truth article AND does not cover the "
    "same information. Use intermediate scores (e.g. 0.5) only when the "
    "retrieved set partially addresses the question."
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class HitDetail(BaseModel):
    """One retrieved hit, with help_text_preview embedded for the judge."""

    ka_number: str | None = None
    title: str | None = None
    category: str | None = None
    subcategories: list[str] = field(default_factory=list)
    distance: float = 0.0
    rank: int = 0
    help_text_preview: str = ""


class SearchResult(BaseModel):
    """Task output for one (strategy, query) pair.

    `strategy` is carried explicitly so reports are keyed by strategy identity,
    not inferred from `classified_categories` being non-empty.
    """

    strategy: Literal["naive", "category_enhanced", "hybrid", "hybrid_reranked"]
    hits: list[HitDetail] = []
    classified_categories: list[tuple[str, str | None]] = []
    error: str | None = None


class GroundTruth(BaseModel):
    """The expected output for a case — the golden article metadata."""

    ka_number: str
    title: str
    category: str
    help_text_preview: str


class CaseMeta(BaseModel):
    """Per-case metadata: identity of the golden entry + query variant."""

    ka_number: str
    title: str
    category: str
    query_type: Literal["direct", "noisy"]


# ---------------------------------------------------------------------------
# Deterministic evaluators
# ---------------------------------------------------------------------------


@dataclass(repr=False)
class RecallAtK(Evaluator[str, SearchResult, CaseMeta]):
    """1.0 if the ground-truth ka_number is in the top-k hits, else 0.0."""

    def evaluate(self, ctx: EvaluatorContext[str, SearchResult, CaseMeta]) -> EvaluatorOutput:
        gt = ctx.expected_output
        if gt is None or not ctx.output.hits:
            return {"recall_at_k": 0.0}
        hit_kas = {h.ka_number for h in ctx.output.hits}
        return {"recall_at_k": 1.0 if gt.ka_number in hit_kas else 0.0}


@dataclass(repr=False)
class ReciprocalRank(Evaluator[str, SearchResult, CaseMeta]):
    """1/rank of the first hit matching the ground-truth ka_number, else 0.0."""

    def evaluate(self, ctx: EvaluatorContext[str, SearchResult, CaseMeta]) -> EvaluatorOutput:
        gt = ctx.expected_output
        if gt is None:
            return {"reciprocal_rank": 0.0}
        for h in ctx.output.hits:
            if h.ka_number == gt.ka_number:
                return {"reciprocal_rank": 1.0 / h.rank if h.rank else 0.0}
        return {"reciprocal_rank": 0.0}


@dataclass(repr=False)
class TopHitCategoryCorrect(Evaluator[str, SearchResult, CaseMeta]):
    """True if the top hit's category matches the ground-truth category."""

    def evaluate(self, ctx: EvaluatorContext[str, SearchResult, CaseMeta]) -> EvaluatorOutput:
        gt = ctx.expected_output
        if gt is None or not ctx.output.hits:
            return {"top_hit_category_correct": False}
        return {"top_hit_category_correct": ctx.output.hits[0].category == gt.category}


def build_judge() -> LLMJudge:
    """The LLM-as-judge: assertion `judge_correct` (with reason) + score `judge_score`."""
    return LLMJudge(
        rubric=RETRIEVAL_RUBRIC,
        model=JUDGE_MODEL,
        include_input=True,
        include_expected_output=True,
        model_settings=ModelSettings(temperature=0),
        assertion={"evaluation_name": "judge_correct", "include_reason": True},
        score={"evaluation_name": "judge_score", "include_reason": False},
    )


# ---------------------------------------------------------------------------
# Help-text / classifier-prompt loaders (moved from evaluate.py)
# ---------------------------------------------------------------------------


def load_help_texts_by_ka(ka_numbers: list[str]) -> dict[str, str]:
    """Batch-load ``help_text`` for many articles by ``ka_number`` in one query.

    Preloaded once before evaluation so neither the task nor the judge opens a
    DB session per hit/case.
    """
    if not ka_numbers:
        return {}
    with SessionLocal() as session:
        rows = session.execute(
            select(Article.ka_number, Article.help_text).where(Article.ka_number.in_(ka_numbers))
        ).all()
    return {ka: (ht or "") for ka, ht in rows}


def load_classifier_prompt(path: str | None) -> dict | None:
    """Load a classifier prompt override from a JSON file. Returns None if no path."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    payload = json.loads(p.read_text())
    if "system" in payload and "user_instruction" in payload:
        return {"system": payload["system"], "user_instruction": payload["user_instruction"]}
    return None


# ---------------------------------------------------------------------------
# Task factories
# ---------------------------------------------------------------------------


def _hits_to_details(hits: list[SearchHit], help_texts: dict[str, str]) -> list[HitDetail]:
    return [
        HitDetail(
            ka_number=h.ka_number,
            title=h.title,
            category=h.category,
            subcategories=list(h.subcategories or []),
            distance=round(h.distance, 4),
            rank=h.rank,
            help_text_preview=help_texts.get(h.ka_number or "", "")[:HELP_TEXT_PREVIEW_CHARS],
        )
        for h in hits
    ]


def make_task(
    strategy: Literal["naive", "category_enhanced", "hybrid", "hybrid_reranked"],
    client: OpenAI,
    k: int,
    help_texts: dict[str, str],
    classifier_prompt: dict | None,
) -> Callable[[str], Awaitable[SearchResult]]:
    """Build an async task that offloads the sync retriever to a worker thread.

    The retrievers are sync and open their own per-call ``SessionLocal``; anyio
    (a transitive dep of openai) offloads them so ``Dataset.evaluate`` can run
    many cases concurrently without blocking the event loop.
    """
    if strategy == "naive":
        def run_sync(query: str) -> SearchResult:
            try:
                hits = naive_search(query, k=k, client=client)
                return SearchResult(
                    strategy="naive",
                    hits=_hits_to_details(hits, help_texts),
                )
            except Exception as e:  # noqa: BLE001 - surface as case error, not crash
                return SearchResult(strategy="naive", error=f"{type(e).__name__}: {e}")
    elif strategy == "hybrid":
        def run_sync(query: str) -> SearchResult:
            try:
                hits = hybrid_search(query, k=k, client=client)
                return SearchResult(
                    strategy="hybrid",
                    hits=_hits_to_details(hits, help_texts),
                )
            except Exception as e:  # noqa: BLE001 - surface as case error, not crash
                return SearchResult(strategy="hybrid", error=f"{type(e).__name__}: {e}")
    elif strategy == "hybrid_reranked":
        def run_sync(query: str) -> SearchResult:
            try:
                hits = hybrid_reranked_search(
                    query, k=k, candidate_k=RERANK_CANDIDATES, client=client, help_texts=help_texts
                )
                return SearchResult(
                    strategy="hybrid_reranked",
                    hits=_hits_to_details(hits, help_texts),
                )
            except Exception as e:  # noqa: BLE001 - surface as case error, not crash
                return SearchResult(strategy="hybrid_reranked", error=f"{type(e).__name__}: {e}")
    else:  # category_enhanced
        def run_sync(query: str) -> SearchResult:
            try:
                hits, classification = category_enhanced_search(
                    query, k=k, client=client, prompt_override=classifier_prompt
                )
                return SearchResult(
                    strategy="category_enhanced",
                    hits=_hits_to_details(hits, help_texts),
                    classified_categories=classification,
                )
            except Exception as e:  # noqa: BLE001 - surface as case error, not crash
                return SearchResult(strategy="category_enhanced", error=f"{type(e).__name__}: {e}")

    async def task(query: str) -> SearchResult:
        return await anyio.to_thread.run_sync(partial(run_sync, query))

    return task


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def build_dataset(
    entries: list[dict],
    help_texts: dict[str, str],
) -> Dataset[str, SearchResult, CaseMeta]:
    """Build the 400-case dataset (one case per (entry × query_type)).

    Case names are ``"{ka_number}:{query_type}"`` and stay identical across the
    two strategy runs so reports can be diffed. ``inputs`` is the plain query
    string (clean for ``LLMJudge(include_input=True)``); ``expected_output`` is
    the ``GroundTruth``; ``metadata`` is ``CaseMeta``.
    """
    cases: list[Case[str, SearchResult, CaseMeta]] = []
    for entry in entries:
        ka = entry["ka_number"]
        title = entry["title"]
        category = entry["category"]
        gt_preview = entry.get("help_text_preview", "") or help_texts.get(ka, "")
        ground_truth = GroundTruth(
            ka_number=ka,
            title=title,
            category=category,
            help_text_preview=gt_preview[:HELP_TEXT_PREVIEW_CHARS],
        )
        for qtype, qkey in (("direct", "direct_query"), ("noisy", "noisy_query")):
            query = entry[qkey]
            if not query:
                continue
            cases.append(
                Case(
                    name=f"{ka}:{qtype}",
                    inputs=query,
                    expected_output=ground_truth,
                    metadata=CaseMeta(ka_number=ka, title=title, category=category, query_type=qtype),
                    evaluators=[RecallAtK(), ReciprocalRank(), TopHitCategoryCorrect(), build_judge()],
                )
            )
    return Dataset(name="nyc311-retrieval", cases=cases)


# ---------------------------------------------------------------------------
# Report → summary
# ---------------------------------------------------------------------------


def _case_record(rc, strategy: str) -> dict:
    """Flatten a ReportCase into the legacy per_query row shape auto_eval reads."""
    meta: CaseMeta | None = rc.metadata
    scores = {k: v.value for k, v in rc.scores.items()}
    assertions = {k: v.value for k, v in rc.assertions.items()}
    reasons = {k: v.reason for k, v in rc.assertions.items()}
    output: SearchResult | None = rc.output
    recall = int(scores.get("recall_at_k", 0.0))
    rr = float(scores.get("reciprocal_rank", 0.0))
    top_cat = bool(assertions.get("top_hit_category_correct", False))
    judge_correct = bool(assertions.get("judge_correct", False))
    judge_score = float(scores.get("judge_score", 0.0))
    judge_reasoning = reasons.get("judge_correct") or ""
    return {
        "case_name": rc.name,
        "ka_number": meta.ka_number if meta else None,
        "title": meta.title if meta else None,
        "category": meta.category if meta else None,
        "query_type": meta.query_type if meta else None,
        "query": rc.inputs,
        "hits": (
            [h.model_dump() for h in output.hits] if output and output.hits else []
        ),
        "classified_categories": (
            list(output.classified_categories) if output and output.classified_categories else []
        ),
        "recall_at_k": recall,
        "reciprocal_rank": rr,
        "top_hit_category_correct": top_cat,
        "judge_correct": judge_correct,
        "judge_score": judge_score,
        "judge_reasoning": judge_reasoning,
        "error": output.error if output else None,
        "duration": round(rc.task_duration, 4),
    }


def _aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "top_hit_category_correct": 0.0,
            "judge_correct": 0.0,
            "judge_avg_score": 0.0,
        }
    return {
        "n": n,
        "recall_at_k": round(sum(r["recall_at_k"] for r in rows) / n, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / n, 4),
        "top_hit_category_correct": round(sum(1 for r in rows if r["top_hit_category_correct"]) / n, 4),
        "judge_correct": round(sum(1 for r in rows if r["judge_correct"]) / n, 4),
        "judge_avg_score": round(statistics.mean(r["judge_score"] for r in rows), 3),
    }


def _by_query_type(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for qtype in ("direct", "noisy"):
        subset = [r for r in rows if r.get("query_type") == qtype]
        if subset:
            out[qtype] = _aggregate(subset)
    return out


def build_summary(
    reports: dict[str, EvaluationReport],
    metadata: dict,
) -> dict:
    """Build the results-JSON summary from the per-strategy EvaluationReports."""
    strategies: dict[str, dict] = {}
    for strat, report in reports.items():
        rows = [_case_record(rc, strat) for rc in report.cases]
        strategies[strat] = {
            "aggregate": _aggregate(rows),
            "by_query_type": _by_query_type(rows),
            "per_query": rows,
        }
    return {"metadata": metadata, "strategies": strategies}


# ---------------------------------------------------------------------------
# Log rendering (ported from evaluate.py to consume the new summary)
# ---------------------------------------------------------------------------


def render_log(summary: dict, log_path: Path) -> None:
    meta = summary["metadata"]
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"NYC 311 retrieval evaluation — {meta['timestamp']}")
    lines.append(
        f"k={meta['k']}  total queries={meta['n_queries']}  judge={meta['judge_model']} "
        f"(scale {meta['judge_scale']})"
    )
    lines.append("=" * 78)
    lines.append("")
    lines.append("STRATEGY SUMMARY")
    lines.append("-" * 78)
    header = f"{'strategy':<22}{'recall@k':>10}{'mrr':>8}{'top-cat':>10}{'judge-ok':>10}{'judge-avg':>12}"
    lines.append(header)
    for strat, body in summary["strategies"].items():
        agg = body["aggregate"]
        lines.append(
            f"{strat:<22}"
            f"{agg['recall_at_k']:>10.3f}"
            f"{agg['mrr']:>8.3f}"
            f"{agg['top_hit_category_correct']:>10.3f}"
            f"{agg['judge_correct']:>10.3f}"
            f"{agg['judge_avg_score']:>12.3f}"
        )

    lines.append("")
    lines.append("PER-QUERY-TYPE BREAKDOWN")
    lines.append("-" * 78)
    for strat, body in summary["strategies"].items():
        lines.append(f"\n  [{strat}]")
        bqt = body.get("by_query_type", {})
        for qtype in ("direct", "noisy"):
            if qtype not in bqt:
                continue
            agg = bqt[qtype]
            lines.append(
                f"    {qtype:<8} n={agg['n']:<3} recall={agg['recall_at_k']:.3f}  "
                f"mrr={agg['mrr']:.3f}  judge-ok={agg['judge_correct']:.3f}  "
                f"judge-avg={agg['judge_avg_score']:.2f}"
            )

    lines.append("")
    lines.append("PER-QUERY DETAIL (judge reasoning)")
    lines.append("-" * 78)
    for strat, body in summary["strategies"].items():
        lines.append(f"\n### {strat}\n")
        for r in body["per_query"]:
            mark = "OK " if r["recall_at_k"] else "MISS"
            j_mark = "JOK" if r["judge_correct"] else "JNO"
            rank_found = int(1 / r["reciprocal_rank"]) if r["reciprocal_rank"] else "N/A"
            lines.append(
                f"[{mark} {j_mark} jscore={r['judge_score']:.2f}] "
                f"ka={r['ka_number']} type={r['query_type']} rank_found={rank_found}  "
                f"top_hit_cat_correct={r['top_hit_category_correct']}"
            )
            if strat == "category_enhanced":
                lines.append(f"    classified as: {r['classified_categories']}")
            lines.append(f"    query: {r['query']}")
            if r.get("error"):
                lines.append(f"    error: {r['error']}")
            lines.append(f"    judge: {r['judge_reasoning']}")
            lines.append("")
    log_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@dataclass
class EvalRun:
    reports: dict[str, EvaluationReport]
    summary: dict
    json_path: Path | None
    log_path: Path | None


def run_eval(
    golden_path: Path = Path("data/golden.json"),
    k: int = 5,
    classifier_prompt: dict | None = None,
    max_concurrency: int = 8,
    limit: int | None = None,
    out_dir: Path | None = Path("data/results"),
    print_reports: bool = False,
    client: OpenAI | None = None,
    strategies: tuple[str, ...] = ("naive", "category_enhanced", "hybrid", "hybrid_reranked"),
) -> EvalRun:
    """Run the retrieval strategies over the golden dataset.

    Loads golden (apply ``limit``), preloads help texts once, builds the shared
    dataset, runs ``Dataset.evaluate_sync`` once per strategy in ``strategies``
    (default all four), builds the summary, and writes ``run-{ts}.json`` +
    + ``.log`` when ``out_dir`` is set. Returns an `EvalRun` with the reports and
    summary for in-process callers (`auto_eval`).
    """
    entries = json.loads(golden_path.read_text())
    if limit:
        entries = entries[:limit]
    n_queries = len(entries) * 2

    if client is None:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    print(f"Loaded {len(entries)} golden entries ({n_queries} queries total).", flush=True)
    print(f"Using max_concurrency={max_concurrency}.", flush=True)
    if classifier_prompt:
        print("Using classifier prompt override.", flush=True)

    # Preload help_text for golden entries (for GroundTruth.help_text_preview)
    # and for every article in the KB (so the judge sees hit previews without
    # per-case DB access).
    golden_kas = [e["ka_number"] for e in entries if e.get("ka_number")]
    golden_help = load_help_texts_by_ka(golden_kas)
    for e in entries:
        e["help_text_preview"] = golden_help.get(e["ka_number"], "")[:HELP_TEXT_PREVIEW_CHARS]

    with SessionLocal() as session:
        all_kas = [r[0] for r in session.execute(select(Article.ka_number)).all() if r[0]]
    help_texts = load_help_texts_by_ka(all_kas)
    print(f"Preloaded help_text for {len(help_texts)} articles.", flush=True)

    dataset = build_dataset(entries, help_texts)

    reports: dict[str, EvaluationReport] = {}
    start = time.time()
    for strat in strategies:
        task = make_task(strat, client, k, help_texts, classifier_prompt)
        t0 = time.time()
        reports[strat] = dataset.evaluate_sync(
            task,
            name=f"nyc311-retrieval-{strat}",
            max_concurrency=max_concurrency,
            progress=True,
        )
        print(f"  {strat} done in {time.time() - t0:.0f}s", flush=True)
    elapsed = time.time() - start
    print(f"Evaluated {len(entries)} entries ({n_queries} queries) in {elapsed:.0f}s", flush=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    metadata = {
        "k": k,
        "n_queries": n_queries,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "judge_model": JUDGE_MODEL,
        "judge_scale": "0-1",
        "framework": "pydantic-evals",
        "golden_path": str(golden_path),
        "classifier_prompt": classifier_prompt,
        "max_concurrency": max_concurrency,
    }
    summary = build_summary(reports, metadata)

    json_path: Path | None = None
    log_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"run-{ts}.json"
        log_path = out_dir / f"run-{ts}.log"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        render_log(summary, log_path)
        print(f"\nWrote {json_path}", flush=True)
        print(f"Wrote {log_path}", flush=True)

    if print_reports:
        print()
        for strat, report in reports.items():
            print(f"=== {strat} ===")
            report.print()
            print()

    print()
    print("STRATEGY SUMMARY")
    for strat, body in summary["strategies"].items():
        agg = body["aggregate"]
        print(
            f"  {strat:<22} recall@k={agg['recall_at_k']:.3f}  mrr={agg['mrr']:.3f}  "
            f"judge-ok={agg['judge_correct']:.3f}  judge-avg={agg['judge_avg_score']:.3f}"
        )

    return EvalRun(reports=reports, summary=summary, json_path=json_path, log_path=log_path)