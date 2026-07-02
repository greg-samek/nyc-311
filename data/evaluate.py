"""Evaluate naive and category-enhanced retrievers on the golden dataset.

For each entry in ``data/golden.json``, runs both retrievers with top-k,
records mechanical metrics (recall@k, MRR, top-hit-category correct), and
asks ``gpt-4o-mini`` (LLM-as-judge) to score whether the retrieved docs
answer the user's question and explain why.

Outputs:
  data/results/run-YYYYMMDD-HHMMSS.json  (machine-readable)
  data/results/run-YYYYMMDD-HHMMSS.log   (human-readable summary + judge reasoning)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import select

from data.retrievers import (
    naive_search,
    category_enhanced_search,
    SearchHit,
)
from shared.database import SessionLocal
from shared.models import Article


load_dotenv()

JUDGE_MODEL = "gpt-4o-mini"
HELP_TEXT_PREVIEW_CHARS = 600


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


@dataclass
class QueryResult:
    ka_number: str
    title: str
    category: str
    query_type: str  # "direct" or "noisy"
    query: str
    hits: list[dict] = field(default_factory=list)
    recall_at_k: int = 0
    reciprocal_rank: float = 0.0
    top_hit_category_correct: bool = False
    classified_categories: list[tuple[str, str | None]] = field(default_factory=list)
    judge_correct: bool = False
    judge_score: int = 0
    judge_reasoning: str = ""


def load_help_texts(pks: list[int]) -> dict[int, str]:
    with SessionLocal() as session:
        rows = session.execute(
            select(Article.pk, Article.help_text).where(Article.pk.in_(pks))
        ).all()
    return {pk: (ht or "") for pk, ht in rows}


def mechanical_metrics(
    hits: list[SearchHit],
    ground_truth_ka: str,
    ground_truth_category: str,
) -> tuple[int, float, bool]:
    recall = 0
    rr = 0.0
    for h in hits:
        if h.ka_number == ground_truth_ka:
            recall = 1
            rr = 1.0 / h.rank
            break
    top_cat_correct = bool(hits) and (hits[0].category == ground_truth_category)
    return recall, rr, top_cat_correct


def judge(
    client: OpenAI,
    query: str,
    ground_truth: dict,
    hits: list[SearchHit],
    help_texts: dict[int, str],
) -> tuple[bool, int, str]:
    """Returns (correct, score 1-5, reasoning)."""
    hit_blocks = []
    for h in hits[:5]:
        # The retriever doesn't return pk, so we look up help_text by ka_number.
        ht = ""
        if h.ka_number:
            with SessionLocal() as session:
                row = session.execute(
                    select(Article.help_text).where(Article.ka_number == h.ka_number)
                ).first()
            ht = (row[0] if row else "") or ""
        hit_blocks.append({
            "ka_number": h.ka_number,
            "title": h.title,
            "category": h.category,
            "distance": round(h.distance, 4),
            "help_text_preview": ht[:HELP_TEXT_PREVIEW_CHARS],
        })

    system = (
        "You are an evaluation judge for an NYC 311 retrieval system. "
        "Given a user query, the ground-truth article (what should be retrieved), "
        "and the top retrieved articles, decide if the retrieved set would let a "
        "user answer their question. Return JSON only."
    )
    user = json.dumps({
        "user_query": query,
        "ground_truth_article": {
            "ka_number": ground_truth["ka_number"],
            "title": ground_truth["title"],
            "help_text_preview": ground_truth.get("help_text_preview", ""),
        },
        "retrieved_articles": hit_blocks,
    }, ensure_ascii=False)

    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "judgement",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "correct": {"type": "boolean"},
                        "score": {"type": "integer", "minimum": 0, "maximum": 5},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["correct", "score", "reasoning"],
                },
            },
        },
        temperature=0,
    )
    payload = json.loads(resp.choices[0].message.content)
    correct = bool(payload.get("correct"))
    score = int(payload.get("score") or 0)
    score = max(0, min(5, score))
    reasoning = (payload.get("reasoning") or "").strip()
    return correct, score, reasoning


def evaluate_query(
    entry: dict,
    client: OpenAI,
    k: int,
    help_texts: dict[int, str],
    classifier_prompt: dict | None = None,
) -> tuple[QueryResult, QueryResult]:
    """Returns (naive_result, category_enhanced_result) for both query types combined."""
    ground_truth = {
        "ka_number": entry["ka_number"],
        "title": entry["title"],
        "category": entry["category"],
        "help_text_preview": entry.get("help_text_preview", ""),
    }

    results = {}
    for qtype, query_key in (("direct", "direct_query"), ("noisy", "noisy_query")):
        query = entry[query_key]

        for strat_name, strat_fn in (
            ("naive", lambda: naive_search(query, k=k, client=client)),
            ("category_enhanced", lambda: category_enhanced_search(query, k=k, client=client, prompt_override=classifier_prompt)),
        ):
            if strat_name == "category_enhanced":
                hits, classification = strat_fn()
            else:
                hits = strat_fn()
                classification = []

            recall, rr, top_cat_correct = mechanical_metrics(
                hits, entry["ka_number"], entry["category"]
            )
            correct, score, reasoning = judge(
                client, query, ground_truth, hits, help_texts
            )

            r = QueryResult(
                ka_number=entry["ka_number"],
                title=entry["title"],
                category=entry["category"],
                query_type=qtype,
                query=query,
                hits=[h.to_dict() for h in hits],
                recall_at_k=recall,
                reciprocal_rank=rr,
                top_hit_category_correct=top_cat_correct,
                classified_categories=classification,
                judge_correct=correct,
                judge_score=score,
                judge_reasoning=reasoning,
            )
            results[(strat_name, qtype)] = r
    return results


def aggregate(results: list[QueryResult]) -> dict:
    return {
        "n": len(results),
        "recall_at_k": round(sum(r.recall_at_k for r in results) / len(results), 4),
        "mrr": round(sum(r.reciprocal_rank for r in results) / len(results), 4),
        "top_hit_category_correct": round(sum(r.top_hit_category_correct for r in results) / len(results), 4),
        "judge_correct": round(sum(r.judge_correct for r in results) / len(results), 4),
        "judge_avg_score": round(statistics.mean(r.judge_score for r in results), 3),
    }


def render_log(results_by_strategy: dict[str, list[QueryResult]], log_path: Path, meta: dict) -> None:
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"NYC 311 retrieval evaluation — {meta['timestamp']}")
    lines.append(f"k={meta['k']}  total queries={meta['n_queries']}  judge={JUDGE_MODEL}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("STRATEGY SUMMARY")
    lines.append("-" * 78)
    header = f"{'strategy':<22}{'recall@k':>10}{'mrr':>8}{'top-cat':>10}{'judge-ok':>10}{'judge-avg':>12}"
    lines.append(header)
    for strat, results in results_by_strategy.items():
        agg = aggregate(results)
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
    for strat, results in results_by_strategy.items():
        lines.append(f"\n  [{strat}]")
        for qtype in ("direct", "noisy"):
            subset = [r for r in results if r.query_type == qtype]
            if not subset:
                continue
            agg = aggregate(subset)
            lines.append(
                f"    {qtype:<8} n={agg['n']:<3} recall={agg['recall_at_k']:.3f}  "
                f"mrr={agg['mrr']:.3f}  judge-ok={agg['judge_correct']:.3f}  "
                f"judge-avg={agg['judge_avg_score']:.2f}"
            )

    lines.append("")
    lines.append("PER-QUERY DETAIL (judge reasoning)")
    lines.append("-" * 78)
    for strat, results in results_by_strategy.items():
        lines.append(f"\n### {strat}\n")
        for r in results:
            mark = "OK " if r.recall_at_k else "MISS"
            j_mark = "JOK" if r.judge_correct else "JNO"
            lines.append(
                f"[{mark} {j_mark} jscore={r.judge_score}] "
                f"ka={r.ka_number} type={r.query_type} rank_found="
                f"{int(1/r.reciprocal_rank) if r.reciprocal_rank else 'N/A'}  "
                f"top_hit_cat_correct={r.top_hit_category_correct}"
            )
            if strat == "category_enhanced":
                lines.append(
                    f"    classified as: {r.classified_categories}"
                )
            lines.append(f"    query: {r.query}")
            lines.append(f"    judge: {r.judge_reasoning}")
            lines.append("")
    log_path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrievers on golden.json.")
    parser.add_argument("--golden", type=str, default="data/golden.json", help="Path to golden dataset.")
    parser.add_argument("--k", type=int, default=5, help="Top-k for retrieval.")
    parser.add_argument("--out-dir", type=str, default="data/results", help="Directory for run artifacts.")
    parser.add_argument("--log-file", type=str, default=None, help="Redirect all output to this file.")
    parser.add_argument("--classifier-prompt", type=str, default=None, help="Path to JSON file with {system, user_instruction} overriding the classifier prompt.")
    args = parser.parse_args()

    if args.log_file:
        log = open(args.log_file, "a", buffering=1)
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())

    golden_path = Path(args.golden)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = json.loads(golden_path.read_text())
    n = len(entries) * 2  # direct + noisy

    print(f"Loaded {len(entries)} golden entries ({n} queries total).", flush=True)

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    classifier_prompt = load_classifier_prompt(args.classifier_prompt)
    if classifier_prompt:
        print(f"Using classifier prompt override from {args.classifier_prompt}", flush=True)

    # Enrich entries with help_text_preview for the judge (read once).
    with SessionLocal() as session:
        for e in entries:
            row = session.execute(
                select(Article.help_text).where(Article.ka_number == e["ka_number"])
            ).first()
            e["help_text_preview"] = (row[0] if row else "")[:HELP_TEXT_PREVIEW_CHARS]
    help_texts = {}  # not used directly; judge looks up via ka_number

    results_by_strategy: dict[str, list[QueryResult]] = {
        "naive": [],
        "category_enhanced": [],
    }

    total = len(entries)
    for i, entry in enumerate(entries, 1):
        try:
            results = evaluate_query(entry, client, args.k, help_texts, classifier_prompt=classifier_prompt)
            for (strat, _qtype), r in results.items():
                results_by_strategy[strat].append(r)
        except Exception as e:
            print(f"  [{i}/{total}] {entry['ka_number']} — FAILED: {e}", file=sys.stderr, flush=True)
            continue

        if i % 5 == 0 or i == total:
            done = i * 2
            agg_n = aggregate(results_by_strategy["naive"])
            agg_c = aggregate(results_by_strategy["category_enhanced"])
            print(
                f"  [{i}/{total}] queries={done}/{n}  "
                f"naive: recall={agg_n['recall_at_k']:.3f} mrr={agg_n['mrr']:.3f}  "
                f"cat:   recall={agg_c['recall_at_k']:.3f} mrr={agg_c['mrr']:.3f}",
                flush=True,
            )

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"run-{ts}.json"
    log_path = out_dir / f"run-{ts}.log"

    summary = {
        "metadata": {
            "k": args.k,
            "n_queries": n,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "judge_model": JUDGE_MODEL,
            "golden_path": str(golden_path),
            "classifier_prompt_path": args.classifier_prompt,
        },
        "strategies": {
            strat: {
                "aggregate": aggregate(results),
                "per_query": [r.__dict__ for r in results],
            }
            for strat, results in results_by_strategy.items()
        },
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    render_log(results_by_strategy, log_path, summary["metadata"])

    print(f"\nWrote {json_path}", flush=True)
    print(f"Wrote {log_path}", flush=True)
    print()
    print("STRATEGY SUMMARY")
    for strat, results in results_by_strategy.items():
        agg = aggregate(results)
        print(
            f"  {strat:<22} recall@k={agg['recall_at_k']:.3f}  mrr={agg['mrr']:.3f}  "
            f"judge-ok={agg['judge_correct']:.3f}  judge-avg={agg['judge_avg_score']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())