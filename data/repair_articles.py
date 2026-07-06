"""Repair articles already in the DB.

Re-fetches each top-level article, re-extracts summary + accordion
children directly from ``.ka-content`` (no LLM), re-embeds every record
(parent + children) with OpenAI, and upserts. Stale children of a
re-crawled parent (headings that no longer exist) are deleted inside
``upsert_records``.

Fixes the two known classes of corruption:

  - KA-02964-style ``</think>`` tag pollution from the old nemotron pipeline
  - KA-03688-style dropped accordion subsections

Usage:
  python -m data.repair_articles                # repair every top-level article
  python -m data.repair_articles --ka KA-03688  # repair a single article
"""

from __future__ import annotations

import argparse
import os
import sys

import requests
from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import select

from data.crawl import ArticleRef, embed_and_upsert, http_get, records_for_ref, sleep
from shared.database import SessionLocal
from shared.models import Article


def _load_target_refs(target_ka: str | None) -> list[Article]:
    """Return Article rows to repair (top-level parents, or a single KA)."""
    with SessionLocal() as session:
        if target_ka:
            rows = session.execute(
                select(Article).where(Article.ka_number == target_ka)
            ).scalars().all()
        else:
            rows = session.execute(
                select(Article).where(Article.parent_ka.is_(None))
            ).scalars().all()
    return rows


def repair(target_ka: str | None) -> tuple[int, int, int]:
    load_dotenv()
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    embed_model = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-large")

    rows = _load_target_refs(target_ka)
    print(f"Repairing {len(rows)} top-level article(s){' (' + target_ka + ')' if target_ka else ''}…", flush=True)

    repaired = 0
    skipped = 0
    failed = 0
    for row in rows:
        if not row.url:
            skipped += 1
            continue
        # Build a minimal ArticleRef from the existing row so records_for_ref
        # can re-derive children with the parent's category/subcategories.
        ref = ArticleRef(
            url=row.url.split("#")[0],  # strip any stale fragment
            ka_number=row.ka_number,
            category=row.category or "Unknown",
            subcategories=list(row.subcategories or []),
            title=row.title,
            parent_ka=None,
        )
        try:
            html = http_get(ref.url)
            sleep()
            records, _kalinks = records_for_ref(ref, html)
            embed_and_upsert(openai_client, embed_model, records)
            repaired += 1
            print(f"  {row.ka_number} — repaired ({len(records)-1} children)", flush=True)
        except requests.HTTPError as e:
            failed += 1
            print(f"  ! {row.ka_number}: HTTP {e.response.status_code} on {ref.url}", file=sys.stderr, flush=True)
        except Exception as e:
            failed += 1
            print(f"  ! {row.ka_number}: {e}", file=sys.stderr, flush=True)

    return repaired, skipped, failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-extract + re-embed existing articles (no LLM).")
    parser.add_argument("--ka", type=str, default=None, help="Only repair the article with this KA number.")
    args = parser.parse_args()

    repaired, skipped, failed = repair(args.ka)
    print(f"\nDone. repaired={repaired} skipped={skipped} failed={failed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())