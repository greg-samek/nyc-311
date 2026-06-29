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


def classify_query(query: str, client: OpenAI | None = None) -> tuple[str | None, str | None]:
    """Return (category, subcategory) where each may be None if not confident."""
    client = client or _openai_client()
    categories, cat_to_subs = _load_known_categories()

    cat_list = "\n".join(f"- {c}" for c in categories)
    sub_list = "\n".join(f"  - {c}: {', '.join(subs)}" for c, subs in cat_to_subs.items())

    system = (
        "You classify a user question into one of the known NYC 311 categories "
        "(and optionally subcategories) so that retrieval can be narrowed. "
        "Return JSON only."
    )
    user = (
        f"Known top-level categories:\n{cat_list}\n\n"
        f"Known (category -> subcategories):\n{sub_list}\n\n"
        f"User question:\n{query}\n\n"
        "Return JSON: {\"category\": <one of the known categories, or null>, "
        "\"subcategory\": <one of the known subcategories for that category, or null>, "
        "\"confidence\": <0.0-1.0>}. "
        "If the question doesn't clearly fit a known category, set category and subcategory "
        "to null and confidence below 0.5."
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
                        "category": {"type": ["string", "null"]},
                        "subcategory": {"type": ["string", "null"]},
                        "confidence": {"type": "number"},
                    },
                    "required": ["category", "subcategory", "confidence"],
                },
            },
        },
        temperature=0,
    )
    payload = json.loads(resp.choices[0].message.content)

    cat = payload.get("category")
    sub = payload.get("subcategory")
    confidence = float(payload.get("confidence") or 0.0)

    if cat not in categories:
        cat = None
        sub = None
    if cat and sub and sub not in cat_to_subs.get(cat, []):
        sub = None
    if confidence < 0.4:
        cat = None
        sub = None
    return cat, sub


def category_enhanced_search(
    query: str, k: int = 5, client: OpenAI | None = None
) -> tuple[list[SearchHit], tuple[str | None, str | None]]:
    """Classify, narrow by subcategory (or category), then cosine-rank inside.

    Returns (hits, (category, subcategory)) so the caller can record which
    classification was applied.
    """
    cat, sub = classify_query(query, client=client)
    embedding = embed_query(query, client=client)
    distance = Article.embedding.cosine_distance(Vector(embedding))

    stmt = (
        select(Article, distance.label("distance"))
        .where(Article.embedding.is_not(None))
    )

    if sub:
        stmt = stmt.where(
            Article.category == cat,
            Article.subcategories.op("@>")(f'["{sub}"]'),
        )
    elif cat:
        stmt = stmt.where(Article.category == cat)

    stmt = stmt.order_by(distance).limit(k)

    with SessionLocal() as session:
        hits = _hits_from_rows(session.execute(stmt).all(), k)
    return hits, (cat, sub)