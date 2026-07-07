"""Auto-research loop that improves the category-enhanced classifier prompt.

Runs the eval harness, analyzes classifier failures, asks gpt-4o to revise
the classifier prompt, validates on the failure subset, and gates on a full
eval. Iterates until category-enhanced ``judge_correct`` matches or beats
naive, or ``--max-iters`` is hit. Persists the winning prompt to
``data/classifier_prompt.json`` (tracked in git) so the improvement is
durable.

Pipeline:
  1. Baseline full eval with the current prompt.
  2. Extract failures (wrong-category, correct-category-but-miss, null-rate).
  3. gpt-4o meta-prompt: revise system + user_instruction given the failures.
  4. Subset eval: run category_enhanced_search on the failure set only
     (no judge, no naive) — fast signal on whether the revision helps.
  5. If subset recall improves, run full eval (the gate).
  6. Accept if cat judge_correct >= naive judge_correct; otherwise accept
     as new best if improved and continue; revert if worse.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from data.retrievers import (
    DEFAULT_SYSTEM,
    DEFAULT_USER_INSTRUCTION,
    category_enhanced_search,
)


load_dotenv()

META_MODEL = "gpt-4o"
MAX_ITERS = 5
SUBSET_K = 5
MAX_SUBSET_ENTRIES = 60
SUBSET_SEED = 1234
WORKERS = 8
PROMPT_OUT_PATH = Path(__file__).parent / "classifier_prompt.json"
RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class FailureReport:
    wrong_category: list[dict] = field(default_factory=list)
    correct_category_miss: list[dict] = field(default_factory=list)
    null_count: int = 0
    total: int = 0
    cat_judge_correct: float = 0.0
    naive_judge_correct: float = 0.0


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def default_prompt() -> dict:
    return {"system": DEFAULT_SYSTEM, "user_instruction": DEFAULT_USER_INSTRUCTION}


def write_prompt_json(path: Path, prompt: dict, iteration: int, cat_jc: float, naive_jc: float) -> None:
    payload = {
        "system": prompt["system"],
        "user_instruction": prompt["user_instruction"],
        "meta": {
            "iteration": iteration,
            "cat_judge_correct": round(cat_jc, 4),
            "naive_judge_correct": round(naive_jc, 4),
            "created": datetime.now(timezone.utc).isoformat(),
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def run_full_eval(classifier_prompt_path: str | None, log_file: str | None = None, workers: int = WORKERS) -> dict:
    """Run ``python -m data.evaluate`` as a subprocess and return the parsed JSON."""
    cmd = [sys.executable, "-m", "data.evaluate", "--classifier-prompt", classifier_prompt_path, "--workers", str(workers)]
    if log_file:
        cmd += ["--log-file", log_file]
    print(f"  running: {' '.join(cmd)}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    elapsed = time.time() - start
    print(f"  eval finished in {elapsed:.0f}s", flush=True)
    # Find the newest run-*.json in results dir.
    json_files = sorted(RESULTS_DIR.glob("run-*.json"), key=lambda p: p.stat().st_mtime)
    if not json_files:
        raise RuntimeError("No eval output found after subprocess run.")
    return json.loads(json_files[-1].read_text())


def extract_failures(per_query: list[dict]) -> FailureReport:
    """Parse category_enhanced per_query results into a FailureReport.

    A miss is "wrong_category" when the ground-truth category is not in the
    classifier's top-2 at all. "correct_category_miss" when the ground-truth
    category IS in the top-2 but the article still wasn't retrieved.
    """
    fr = FailureReport(total=len(per_query))
    for r in per_query:
        classified_cats = [c[0] for c in r.get("classified_categories", [])]
        gt_cat = r.get("category")
        if not classified_cats:
            fr.null_count += 1
        if not r.get("recall_at_k"):
            if gt_cat in classified_cats:
                fr.correct_category_miss.append(r)
            elif classified_cats:
                fr.wrong_category.append(r)
    return fr


def format_failure_report(fr: FailureReport) -> str:
    """Compact text table of classifier failures for the meta-prompt."""
    lines: list[str] = []
    lines.append(f"Current metrics: cat judge_correct={fr.cat_judge_correct:.3f}  naive judge_correct={fr.naive_judge_correct:.3f}")
    lines.append(f"Target: cat judge_correct >= {fr.naive_judge_correct:.3f}")
    lines.append("")
    lines.append(f"Null classifications: {fr.null_count}/{fr.total} (classifier abstaining rate)")
    lines.append(f"Wrong-category misses: {len(fr.wrong_category)}")
    lines.append(f"Correct-category-but-miss: {len(fr.correct_category_miss)}")
    lines.append("")

    if fr.wrong_category:
        lines.append("Classifier confusion patterns (gt_category NOT in top-2, predicted: ...): count")
        confusions = Counter()
        examples_by_confusion: dict[tuple, list[dict]] = {}
        for r in fr.wrong_category:
            gt = r["category"]
            predicted = [c[0] for c in r.get("classified_categories", [])]
            key = (gt, tuple(predicted))
            confusions[key] += 1
            examples_by_confusion.setdefault(key, []).append(r)

        for (gt, predicted_tuple), n in confusions.most_common():
            pred_str = ", ".join(predicted_tuple)
            lines.append(f"  {n}x  gt={gt}  predicted=[{pred_str}]")
            for ex in examples_by_confusion[(gt, predicted_tuple)][:2]:
                q = ex["query"][:140]
                lines.append(f"      - [{ex['query_type']}] \"{q}\"")
                lines.append(f"        classified as: {ex.get('classified_categories', [])}")
        lines.append("")

    if fr.correct_category_miss:
        lines.append("Correct category in top-2 but still missed (subcategory filter or ranking issue):")
        for r in fr.correct_category_miss[:8]:
            q = r["query"][:140]
            lines.append(f"  - [{r['query_type']}] \"{q}\"")
            lines.append(f"    gt_cat={r['category']} classified={r.get('classified_categories', [])}")
            lines.append(f"    hit ka_numbers: {[h['ka_number'] for h in r['hits']]}")
        lines.append("")

    lines.append("Never abstained" if fr.null_count == 0 else f"Abstained {fr.null_count} times")
    return "\n".join(lines)


def meta_revise_prompt(
    client: OpenAI,
    current_prompt: dict,
    failure_report_str: str,
) -> dict:
    """Ask gpt-4o to revise the classifier prompt given the failure report."""
    system = (
        "You improve a classifier prompt for an NYC 311 retrieval system. "
        "The classifier assigns user queries to up to 2 of 18 categories so "
        "retrieval can be narrowed. When the correct category is not in the "
        "top-2, the correct article is excluded by a SQL WHERE filter — the "
        "error is unrecoverable. When it abstains (returns an empty array), "
        "retrieval falls back to the full table cosine search (which works "
        "well).\n\n"
        "Below are the current prompts and a report of where the classifier "
        "is failing. Revise the system and user instructions to avoid these "
        "failures.\n"
        "  1. Add disambiguation guidance for each observed confusion — the "
        "correct category doesn't need to be #1, but it MUST appear in the "
        "top-2. Explain WHY the correct category is relevant for that topic.\n"
        "  2. Reinforce when to abstain (return an empty array) — if the "
        "classifier never abstains, tell it explicitly to abstain when truly "
        "uncertain rather than guessing.\n"
        "  3. Keep the JSON format instructions (the Return JSON: {...} part) "
        "intact so the code can still parse the output.\n"
        "  4. Keep it concise — the prompt is sent with every classification "
        "call.\n"
        "  5. Write GENERAL rules (e.g. 'lead paint is filed under Health, "
        "not Housing & Buildings'), not fixes for specific queries.\n"
        "Return JSON only: {\"system\": \"...\", \"user_instruction\": \"...\"}."
    )
    user = (
        f"=== CURRENT SYSTEM PROMPT ===\n{current_prompt['system']}\n\n"
        f"=== CURRENT USER INSTRUCTION ===\n{current_prompt['user_instruction']}\n\n"
        f"=== FAILURE REPORT ===\n{failure_report_str}\n\n"
        "Return the revised {\"system\": \"...\", \"user_instruction\": \"...\"}."
    )

    resp = client.chat.completions.create(
        model=META_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    content = resp.choices[0].message.content
    if content is None:
        raise ValueError("Meta-prompt returned empty content.")
    payload = json.loads(content)
    return {
        "system": (payload.get("system") or "").strip(),
        "user_instruction": (payload.get("user_instruction") or "").strip(),
    }


def subset_eval(
    prompt: dict,
    failing_entries: list[dict],
    k: int = SUBSET_K,
    workers: int = WORKERS,
) -> dict:
    """Run category_enhanced_search on the failure subset only (no judge, no naive).

    Runs the ``(entry, qtype)`` pairs through a thread pool for speed. Returns
    aggregate metrics: recall_at_k, mrr, n.
    """
    from openai import OpenAI as _OpenAI
    client = _OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    pairs: list[tuple[dict, str, str]] = []
    for entry in failing_entries:
        for qtype, qkey in (("direct", "direct_query"), ("noisy", "noisy_query")):
            query = entry.get(qkey)
            if not query:
                continue
            pairs.append((entry, qtype, query))

    def run_one(pair: tuple[dict, str, str]) -> tuple[int, float] | None:
        entry, _qtype, query = pair
        gt_ka = entry["ka_number"]
        try:
            hits, _ = category_enhanced_search(query, k=k, client=client, prompt_override=prompt)
        except Exception as e:
            print(f"    subset_eval error on {gt_ka}: {e}", file=sys.stderr, flush=True)
            return None
        for h in hits:
            if h.ka_number == gt_ka:
                return 1, 1.0 / h.rank
        return 0, 0.0

    recalls: list[int] = []
    rrs: list[float] = []
    if workers <= 1 or len(pairs) <= 1:
        it = (run_one(p) for p in pairs)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            it = pool.map(run_one, pairs)
    for res in it:
        if res is None:
            continue
        recalls.append(res[0])
        rrs.append(res[1])

    n = len(recalls)
    if not n:
        return {"recall_at_k": 0.0, "mrr": 0.0, "n": 0}
    return {
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "n": n,
    }


def entries_from_golden_with_failures(
    golden_path: Path,
    failing_ka_numbers: set[str],
    max_subset: int = MAX_SUBSET_ENTRIES,
    seed: int = SUBSET_SEED,
) -> list[dict]:
    """Load golden entries for the failing ka_numbers, capped to ``max_subset``.

    Sampling is deterministic (seeded) so the subset-eval signal stays stable
    across iterations and the comparison between baseline-subset and candidate-
    subset is apples-to-apples. When the failure set is smaller than the cap,
    returns everything.
    """
    all_entries = json.loads(golden_path.read_text())
    matching = [e for e in all_entries if e["ka_number"] in failing_ka_numbers]
    if len(matching) <= max_subset:
        return matching
    rng = random.Random(seed)
    return rng.sample(matching, max_subset)


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-research loop to improve the classifier prompt.")
    parser.add_argument("--max-iters", type=int, default=MAX_ITERS, help="Maximum loop iterations (default: 5).")
    parser.add_argument("--golden", type=str, default="data/golden.json", help="Path to golden dataset.")
    parser.add_argument("--dry-run", action="store_true", help="Run baseline + one meta-prompt + subset eval only (no full-eval gate).")
    parser.add_argument("--workers", type=int, default=WORKERS, help="Worker threads for eval + subset_eval (default: 8).")
    parser.add_argument("--max-subset", type=int, default=MAX_SUBSET_ENTRIES, help="Cap on failing entries used for subset_eval (default: 60).")
    args = parser.parse_args()

    golden_path = Path(args.golden)
    if not golden_path.exists():
        print(f"Golden set not found: {golden_path}", file=sys.stderr)
        return 1

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # --- Step 1: baseline full eval with the default prompt ---
    print(f"=== Auto-eval loop (max {args.max_iters} iterations, workers={args.workers}, max-subset={args.max_subset}) ===", flush=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        json.dump(default_prompt(), tmp)
        baseline_prompt_path = tmp.name
    print("\n[Baseline] Running full eval with default classifier prompt...", flush=True)
    baseline = run_full_eval(baseline_prompt_path, log_file=None, workers=args.workers)
    os.unlink(baseline_prompt_path)

    baseline_cat = baseline["strategies"]["category_enhanced"]["aggregate"]
    baseline_naive = baseline["strategies"]["naive"]["aggregate"]
    baseline_cat_jc = baseline_cat["judge_correct"]
    naive_jc = baseline_naive["judge_correct"]
    baseline_cat_recall = baseline_cat["recall_at_k"]
    print(f"[Baseline] cat judge_correct={baseline_cat_jc:.3f} recall@k={baseline_cat_recall:.3f}", flush=True)
    print(f"[Baseline] naive judge_correct={naive_jc:.3f} recall@k={baseline_naive['recall_at_k']:.3f}", flush=True)

    if baseline_cat_jc >= naive_jc:
        print("Already matching naive — no loop needed.", flush=True)
        return 0

    # Extract failures + build the failure subset for subset_eval
    fr = extract_failures(baseline["strategies"]["category_enhanced"]["per_query"])
    fr.cat_judge_correct = baseline_cat_jc
    fr.naive_judge_correct = naive_jc
    failing_kas = {r["ka_number"] for r in baseline["strategies"]["category_enhanced"]["per_query"] if not r.get("recall_at_k")}
    failing_entries = entries_from_golden_with_failures(golden_path, failing_kas, max_subset=args.max_subset)
    print(f"[Baseline] {len(failing_kas)} failing ka_numbers, {len(failing_entries)} entries loaded for subset eval (cap={args.max_subset})", flush=True)

    # Baseline subset metrics (the thing we compare against)
    current_prompt = default_prompt()
    best_prompt = current_prompt
    best_jc = baseline_cat_jc
    last_subset = subset_eval(current_prompt, failing_entries, k=SUBSET_K, workers=args.workers)
    print(f"[Baseline] subset recall@k={last_subset['recall_at_k']:.3f} mrr={last_subset['mrr']:.3f} n={last_subset['n']}", flush=True)

    no_improvement_streak = 0

    for iteration in range(1, args.max_iters + 1):
        print(f"\n=== Iteration {iteration} ===", flush=True)

        # --- Step 2: meta-revise the prompt ---
        failure_str = format_failure_report(fr)
        try:
            new_prompt = meta_revise_prompt(client, current_prompt, failure_str)
        except Exception as e:
            print(f"  meta-prompt FAILED: {e}", file=sys.stderr, flush=True)
            continue

        if not new_prompt["system"] or not new_prompt["user_instruction"]:
            print("  meta-prompt returned empty prompt — skipping.", file=sys.stderr, flush=True)
            continue

        print(f"  revised system prompt: {new_prompt['system'][:120]}...", flush=True)

        if args.dry_run:
            print("\n[Dry-run] Skipping subset + full eval. Exiting.", flush=True)
            return 0

        # --- Step 3: subset eval (fast signal) ---
        subset = subset_eval(new_prompt, failing_entries, k=SUBSET_K, workers=args.workers)
        print(f"  subset recall@k={subset['recall_at_k']:.3f} mrr={subset['mrr']:.3f} (was {last_subset['recall_at_k']:.3f})", flush=True)

        if subset["recall_at_k"] <= last_subset["recall_at_k"]:
            no_improvement_streak += 1
            print(f"  no subset improvement (streak={no_improvement_streak})", flush=True)
            if no_improvement_streak >= 2:
                print("  stopping after 2 consecutive non-improvements.", flush=True)
                break
            continue
        no_improvement_streak = 0

        # --- Step 4: full eval (the gate) ---
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(new_prompt, tmp)
            candidate_prompt_path = tmp.name
        try:
            full = run_full_eval(candidate_prompt_path, workers=args.workers)
        finally:
            os.unlink(candidate_prompt_path)

        full_cat = full["strategies"]["category_enhanced"]["aggregate"]
        full_naive = full["strategies"]["naive"]["aggregate"]
        cat_jc = full_cat["judge_correct"]
        naive_jc_full = full_naive["judge_correct"]
        print(f"  full eval: cat judge_correct={cat_jc:.3f}  naive judge_correct={naive_jc_full:.3f}", flush=True)

        if cat_jc >= naive_jc_full:
            # Success!
            write_prompt_json(PROMPT_OUT_PATH, new_prompt, iteration, cat_jc, naive_jc_full)
            print(f"\n=== TARGET REACHED at iteration {iteration} ===", flush=True)
            print(f"  cat judge_correct={cat_jc:.3f} >= naive={naive_jc_full:.3f}", flush=True)
            print(f"  saved winning prompt to {PROMPT_OUT_PATH}", flush=True)
            return 0

        if cat_jc > best_jc:
            # Improved but not yet matching — accept and continue
            print(f"  improved: {best_jc:.3f} -> {cat_jc:.3f} (target {naive_jc_full:.3f})", flush=True)
            best_jc = cat_jc
            best_prompt = new_prompt
            current_prompt = new_prompt
            last_subset = subset
            fr = extract_failures(full["strategies"]["category_enhanced"]["per_query"])
            fr.cat_judge_correct = cat_jc
            fr.naive_judge_correct = naive_jc_full
            failing_kas = {r["ka_number"] for r in full["strategies"]["category_enhanced"]["per_query"] if not r.get("recall_at_k")}
            failing_entries = entries_from_golden_with_failures(golden_path, failing_kas, max_subset=args.max_subset)
        else:
            print(f"  no full-eval improvement (best={best_jc:.3f}, this={cat_jc:.3f}) — reverting.", flush=True)
            # current_prompt stays as-is, failures stay as-is

    # Save best-so-far even if target not reached
    if best_jc > baseline_cat_jc:
        write_prompt_json(PROMPT_OUT_PATH, best_prompt, -1, best_jc, naive_jc)
        print(f"\n=== Loop ended without reaching target ===", flush=True)
        print(f"  best cat judge_correct={best_jc:.3f} (baseline={baseline_cat_jc:.3f}, naive={naive_jc:.3f})", flush=True)
        print(f"  saved best-so-far prompt to {PROMPT_OUT_PATH}", flush=True)
    else:
        print(f"\n=== Loop ended with no improvement ===", flush=True)
        print(f"  baseline={baseline_cat_jc:.3f} naive={naive_jc:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())