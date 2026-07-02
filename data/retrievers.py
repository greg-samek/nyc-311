"""Retrieval strategies over the NYC 311 ``articles`` table.

Two strategies:

- ``naive_search`` — embed the query with OpenAI ``text-embedding-3-large``
  and return the top-k articles by cosine distance (``<=>``) over
  ``articles.embedding``.
- ``category_enhanced_search`` — first use ``gpt-4o-mini`` to classify the
  query into one of the known ``(category, subcategory)`` pairs, narrow the
  candidate pool by that pair, then cosine-rank inside it. Falls back to
  category-only (or unscoped) when the classifier is unsure.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI
from pgvector.utils import Vector
from sqlalchemy import func, select

from shared.database import SessionLocal
from shared.models import Article


load_dotenv()

EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-large")
CLASSIFY_MODEL = "gpt-4o-mini"

DEFAULT_SYSTEM = (
    "You classify a user question into up to 2 of the known NYC 311 categories "
    "(and optionally subcategories) so that retrieval can be narrowed. "
    "Return the most likely category first. Include a second category only if "
    "it is a plausible alternative (confidence above 0.5). If the question "
    "doesn't clearly fit any known category, abstain by returning an empty "
    "categories array. Return JSON only."
)

DEFAULT_USER_INSTRUCTION = (
    "Return JSON: {\"categories\": [{\"category\": <one of the known categories>, "
    "\"subcategory\": <one of the known subcategories for that category, or null>, "
    "\"confidence\": <0.0-1.0>}, ...]}. Return at most 2 entries, most confident first. "
    "Include a second entry only if its confidence is above 0.5. If the question "
    "doesn't clearly fit a known category, return an empty array."
)


@dataclass
class SearchHit:
    ka_number: str | None
    title: str | None
    category: str | None
    subcategories: list[str]
    distance: float
    rank: int

    def to_dict(self) -> dict:
        return {
            "ka_number": self.ka_number,
            "title": self.title,
            "category": self.category,
            "subcategories": list(self.subcategories or []),
            "distance": self.distance,
            "rank": self.rank,
        }


def _openai_client() -> OpenAI:
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def embed_query(text: str, client: OpenAI | None = None) -> list[float]:
    client = client or _openai_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=text[:28_000] or " ")
    return resp.data[0].embedding


def _hits_from_rows(rows, k: int) -> list[SearchHit]:
    out: list[SearchHit] = []
    for i, (r, d) in enumerate(rows[:k]):
        out.append(SearchHit(
            ka_number=r.ka_number,
            title=r.title,
            category=r.category,
            subcategories=list(r.subcategories or []),
            distance=float(d),
            rank=i + 1,
        ))
    return out


def naive_search(query: str, k: int = 5, client: OpenAI | None = None) -> list[SearchHit]:
    """Cosine nearest neighbors over the whole articles table."""
    embedding = embed_query(query, client=client)
    distance = Article.embedding.cosine_distance(Vector(embedding))
    stmt = (
        select(Article, distance.label("distance"))
        .where(Article.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    with SessionLocal() as session:
        return _hits_from_rows(session.execute(stmt).all(), k)


def _load_known_categories() -> tuple[list[str], dict[str, list[str]]]:
    """Returns (categories, {category: [subcategories]})."""
    with SessionLocal() as session:
        rows = session.execute(
            select(Article.category, func.jsonb_array_elements_text(Article.subcategories).label("sub"))
            .where(Article.category.is_not(None))
        ).all()
    cat_to_subs: dict[str, set[str]] = {}
    for cat, sub in rows:
        if cat is None:
            continue
        cat_to_subs.setdefault(cat, set()).add(sub)
    categories = sorted(cat_to_subs.keys())
    cat_to_subs_lists = {c: sorted(s) for c, s in cat_to_subs.items()}
    return categories, cat_to_subs_lists


def classify_query_multi(
    query: str,
    client: OpenAI | None = None,
    prompt_override: dict | None = None,
) -> list[tuple[str, str | None]]:
    """Return up to 2 ``(category, subcategory)`` pairs, sorted by confidence.

    Empty list means abstain (no confident match). ``prompt_override`` may
    contain ``{"system": str, "user_instruction": str}`` to replace the
    default classifier prompts.
    """
    client = client or _openai_client()
    categories, cat_to_subs = _load_known_categories()

    cat_list = "\n".join(f"- {c}" for c in categories)
    sub_list = "\n".join(f"  - {c}: {', '.join(subs)}" for c, subs in cat_to_subs.items())

    system = (prompt_override or {}).get("system") or DEFAULT_SYSTEM
    user_instruction = (prompt_override or {}).get("user_instruction") or DEFAULT_USER_INSTRUCTION
    user = (
        f"Known top-level categories:\n{cat_list}\n\n"
        f"Known (category -> subcategories):\n{sub_list}\n\n"
        f"User question:\n{query}\n\n"
        f"{user_instruction}"
    )

    resp = client.chat.completions.create(
        model=CLASSIFY_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "classification",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "categories": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "category": {"type": ["string", "null"]},
                                    "subcategory": {"type": ["string", "null"]},
                                    "confidence": {"type": "number"},
                                },
                                "required": ["category", "subcategory", "confidence"],
                            },
                        }
                    },
                    "required": ["categories"],
                },
            },
        },
        temperature=0,
    )
    payload = json.loads(resp.choices[0].message.content)
    raw_entries = payload.get("categories") or []

    seen_cats: set[str] = set()
    out: list[tuple[str, str | None, float]] = []
    for entry in raw_entries[:2]:
        cat = entry.get("category")
        sub = entry.get("subcategory")
        confidence = float(entry.get("confidence") or 0.0)

        if cat is None or cat not in categories or cat in seen_cats:
            continue
        if confidence < 0.4:
            continue
        if sub and sub not in cat_to_subs.get(cat, []):
            sub = None
        seen_cats.add(cat)
        out.append((cat, sub, confidence))

    out.sort(key=lambda t: t[2], reverse=True)
    return [(cat, sub) for cat, sub, _ in out[:2]]


def category_enhanced_search(
    query: str,
    k: int = 5,
    client: OpenAI | None = None,
    prompt_override: dict | None = None,
) -> tuple[list[SearchHit], list[tuple[str, str | None]]]:
    """Classify into up to 2 categories, narrow the pool, then cosine-rank inside.

    Returns (hits, classification) where classification is a list of up to 2
    ``(category, subcategory)`` pairs. ``prompt_override`` is forwarded to
    ``classify_query_multi``.

    Retrieval logic:
      - 0 categories (abstain): full table cosine (same as naive).
      - 1 category + subcategory: filter by both.
      - 1 category, no sub: filter by category only.
      - 2 categories: filter by ``category IN (cat1, cat2)``, no subcategory
        filter (too narrow when spanning categories).
    """
    classification = classify_query_multi(query, client=client, prompt_override=prompt_override)
    embedding = embed_query(query, client=client)
    distance = Article.embedding.cosine_distance(Vector(embedding))

    stmt = (
        select(Article, distance.label("distance"))
        .where(Article.embedding.is_not(None))
    )

    if not classification:
        pass  # abstain → full table
    elif len(classification) == 1:
        cat, sub = classification[0]
        if sub:
            stmt = stmt.where(
                Article.category == cat,
                Article.subcategories.op("@>")(f'["{sub}"]'),
            )
        else:
            stmt = stmt.where(Article.category == cat)
    else:  # 2 categories
        cats = [classification[0][0], classification[1][0]]
        stmt = stmt.where(Article.category.in_(cats))

    stmt = stmt.order_by(distance).limit(k)

    with SessionLocal() as session:
        hits = _hits_from_rows(session.execute(stmt).all(), k)
    return hits, classification