"""Generate the golden evaluation dataset.

Picks ``--n`` articles stratified across the 18 top-level categories, asks
``gpt-4o-mini`` to invent two queries for each (one direct, one noisy with
misdirection), and writes ``data/golden.json``.

The generator is reproducible: same ``--seed`` + same DB state produces the
same golden.json. Use ``--force`` to overwrite.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import func, select

from shared.database import SessionLocal
from shared.models import Article


load_dotenv()

DEFAULT_PATH = Path(__file__).parent / "golden.json"
GENERATE_MODEL = "gpt-4o-mini"

HELP_TEXT_PREVIEW_CHARS = 1200


def stratified_sample(n: int, seed: int) -> list[int]:
    """Return ``n`` article primary keys stratified across categories.

    Distributes ``n`` roughly evenly across the 18 categories (rounding up
    small categories to >= 1). Within each category, samples random PKs
    seeded by ``seed``.
    """
    rng = random.Random(seed)
    with SessionLocal() as session:
        cat_counts: dict[str, int] = dict(
            (cat, count) for cat, count in session.execute(
                select(Article.category, func.count(Article.pk))
                .where(Article.category.is_not(None))
                .group_by(Article.category)
            ).all()
        )
        pks_by_cat: dict[str, list[int]] = {}
        for cat in cat_counts:
            pks = [
                pk for (pk,) in session.execute(
                    select(Article.pk).where(Article.category == cat)
                ).all()
            ]
            pks_by_cat[cat] = pks

    selected: list[int] = []
    cats = sorted(cat_counts.keys(), key=lambda c: (-cat_counts[c], c))

    per_cat = max(1, n // len(cats))
    leftover = n - per_cat * len(cats)

    quotas: dict[str, int] = {}
    for i, cat in enumerate(cats):
        quotas[cat] = per_cat + (1 if i < leftover else 0)

    for cat in cats:
        want = min(quotas[cat], len(pks_by_cat[cat]))
        if want <= 0:
            continue
        chosen = rng.sample(pks_by_cat[cat], want)
        selected.extend(chosen)
    return selected


def fetch_articles(pks: list[int]) -> list[dict]:
    with SessionLocal() as session:
        rows = session.execute(
            select(Article).where(Article.pk.in_(pks))
        ).scalars().all()
    by_pk: dict[int, Article] = {int(r.pk): r for r in rows}
    out: list[dict] = []
    for pk in pks:
        r = by_pk.get(pk)
        if r is None:
            continue
        out.append({
            "pk": r.pk,
            "ka_number": r.ka_number,
            "title": r.title,
            "category": r.category,
            "subcategories": list(r.subcategories or []),
            "help_text_preview": (r.help_text or "")[:HELP_TEXT_PREVIEW_CHARS],
        })
    return out


SYSTEM_PROMPT = (
    "You generate synthetic user questions that an NYC resident might type into "
    "a search box to find a specific 311 help article. For each article you "
    "produce TWO queries:\n"
    "  1. 'direct' — terse, uses the same terminology as the article, names the "
    "agency or service where appropriate, would clearly retrieve this article.\n"
    "  2. 'noisy' — same underlying need, but written in the first-person "
    "complaint voice of a real NYC resident (e.g. \"my landlord won't fix…\", "
    "\"there's a pile of trash on my block\"). Include at least one concrete "
    "scenario detail (building type, neighborhood, or family situation) and use "
    "real NYC agency abbreviations where a resident would (HPD, DOF, DOT, DEP, "
    "DSNY, DCWP). Introduce plausible misdirection by naming a wrong-but-related "
    "agency, using slightly wrong terminology, or describing a neighboring "
    "scenario. Must NOT read as a clean paraphrase of the article title — no "
    "\"How do I report X in NYC?\" templates. Still realistically findable by "
    "semantic search but harder.\n"
    "Return JSON only: {\"direct\": \"...\", \"noisy\": \"...\"}."
)


def generate_queries_for_article(
    client: OpenAI,
    article: dict,
) -> dict:
    user = (
        f"Article:\n"
        f"  ka_number: {article['ka_number']}\n"
        f"  title: {article['title']}\n"
        f"  category: {article['category']}\n"
        f"  subcategories: {article['subcategories']}\n"
        f"  help_text (preview): {article['help_text_preview']}\n\n"
        f"Generate the two queries."
    )

    resp = client.chat.completions.create(
        model=GENERATE_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    content = resp.choices[0].message.content
    if content is None:
        raise ValueError("LLM returned empty content; cannot parse JSON.")
    payload = json.loads(content)
    return {
        "direct": (payload.get("direct") or "").strip(),
        "noisy": (payload.get("noisy") or "").strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the golden evaluation dataset.")
    parser.add_argument("--n", type=int, default=50, help="Number of articles to sample (default: 50).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--path", type=str, default=str(DEFAULT_PATH), help="Output JSON path.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing golden.json.")
    parser.add_argument("--log-file", type=str, default=None, help="Redirect all output to this file (default: stdout).")
    args = parser.parse_args()

    if args.log_file:
        log = open(args.log_file, "a", buffering=1)
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())

    out_path = Path(args.path)
    if out_path.exists() and not args.force:
        existing = json.loads(out_path.read_text())
        print(f"Found existing golden.json with {len(existing)} entries; pass --force to overwrite.", flush=True)
        return 0

    pks = stratified_sample(args.n, args.seed)
    print(f"Sampled {len(pks)} article PKs across categories.", flush=True)
    articles = fetch_articles(pks)
    print(f"Fetched {len(articles)} article records.", flush=True)

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    golden: list[dict] = []
    for i, art in enumerate(articles, 1):
        try:
            queries = generate_queries_for_article(client, art)
        except Exception as e:
            print(f"  [{i}/{len(articles)}] {art['ka_number']} — FAILED: {e}", file=sys.stderr, flush=True)
            continue

        entry: dict = {
            "ka_number": art["ka_number"],
            "title": art["title"],
            "category": art["category"],
            "subcategories": art["subcategories"],
            "direct_query": queries["direct"],
            "noisy_query": queries["noisy"],
        }

        golden.append(entry)
        print(f"  [{i}/{len(articles)}] {art['ka_number']} — generated", flush=True)

    out_path.write_text(json.dumps(golden, indent=2, ensure_ascii=False))
    print(f"\nWrote {len(golden)} entries to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())