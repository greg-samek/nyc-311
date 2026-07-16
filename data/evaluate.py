"""CLI for the NYC 311 retrieval evaluation harness.

Thin wrapper around :func:`data.eval_core.run_eval` — parses args, optionally
redirects output to a log file, and runs the configured strategies over
``data/golden.json`` via pydantic-evals. The heavy lifting (models,
evaluators, LLMJudge, dataset construction, summary, log rendering) lives in
:mod:`data.eval_core` so :mod:`data.auto_eval` can call it in-process without
shelling out.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from data.eval_core import load_classifier_prompt, run_eval


load_dotenv()

ALL_STRATEGIES = ("naive", "category_enhanced", "hybrid", "hybrid_reranked")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrievers on golden.json (pydantic-evals).")
    parser.add_argument("--golden", type=str, default="data/golden.json", help="Path to golden dataset.")
    parser.add_argument("--k", type=int, default=5, help="Top-k for retrieval.")
    parser.add_argument("--out-dir", type=str, default="data/results", help="Directory for run artifacts.")
    parser.add_argument("--log-file", type=str, default=None, help="Redirect all output to this file.")
    parser.add_argument("--classifier-prompt", type=str, default=None, help="Path to JSON file with {system, user_instruction} overriding the classifier prompt.")
    parser.add_argument("--workers", type=int, default=8, help="Max concurrency for pydantic-evals (default: 8).")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N golden entries (smoke testing).")
    parser.add_argument(
        "--strategies",
        type=str,
        default=None,
        help="Comma-separated strategy subset to run (default: all). "
             f"Choices: {', '.join(ALL_STRATEGIES)}",
    )
    args = parser.parse_args()

    if args.log_file:
        log = open(args.log_file, "a", buffering=1)
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())

    strategies = ALL_STRATEGIES
    if args.strategies:
        chosen = tuple(s.strip() for s in args.strategies.split(",") if s.strip())
        unknown = [s for s in chosen if s not in ALL_STRATEGIES]
        if unknown:
            parser.error(f"unknown strategy(ies): {unknown}. choices: {', '.join(ALL_STRATEGIES)}")
        strategies = chosen

    classifier_prompt = load_classifier_prompt(args.classifier_prompt)
    run_eval(
        golden_path=Path(args.golden),
        k=args.k,
        classifier_prompt=classifier_prompt,
        max_concurrency=args.workers,
        limit=args.limit,
        out_dir=Path(args.out_dir),
        print_reports=True,
        strategies=strategies,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())