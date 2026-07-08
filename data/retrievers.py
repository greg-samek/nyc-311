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
from sqlalchemy import func, select, text

from shared.database import SessionLocal
from shared.models import Article


load_dotenv()

EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-large")
CLASSIFY_MODEL = "gpt-4o-mini"
RERANK_MODEL = "gpt-4o-mini"
RRF_K = 60
RERANK_CANDIDATES = 20
RERANK_HELP_TEXT_PREVIEW_CHARS = 600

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
    """Default OpenAI client with retry/backoff for 429 rate-limit responses.

    The SDK retries on 429/5xx with exponential backoff automatically; the
    default of 2 wasn't enough for the gpt-4o-mini TPM ceiling during batch
    eval, so we raise it to 5.
    """
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=5)


def _load_help_texts_for_hits(hits: list[SearchHit]) -> dict[str, str]:
    """Batch-load help_text for the ka_numbers in ``hits`` (one query).

    Used by ``hybrid_reranked_search`` when called without preloaded texts
    (the live API path); the eval harness preloads and passes ``help_texts``
    so the DB is hit once for the whole run, not once per case.
    """
    kas = [h.ka_number for h in hits if h.ka_number]
    if not kas:
        return {}
    with SessionLocal() as session:
        rows = session.execute(
            select(Article.ka_number, Article.help_text).where(Article.ka_number.in_(kas))
        ).all()
    return {ka: (ht or "") for ka, ht in rows}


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


# ---------------------------------------------------------------------------
# Hybrid BM25 + cosine retrieval (RRF fusion)
# ---------------------------------------------------------------------------


def _rrf_score(rank_dense: int | None, rank_bm25: int | None, k: int = RRF_K) -> float:
    """Reciprocal Rank Fusion score from per-list ranks (list-miss = None).

    RRF(d) = 1/(k + r_dense) + 1/(k + r_bm25); canonical constant k=60.
    Factored out of the SQL so it's testable without a DB.
    """
    s = 0.0
    if rank_dense is not None:
        s += 1.0 / (k + rank_dense)
    if rank_bm25 is not None:
        s += 1.0 / (k + rank_bm25)
    return s


def hybrid_search(query: str, k: int = 5, client: OpenAI | None = None) -> list[SearchHit]:
    """Hybrid retrieval: dense cosine + BM25 full-text fused via RRF.

    Runs both rankings in one SQL query and fuses with Reciprocal Rank
    Fusion (parameter-free combiner). No hard filter — a BM25 miss just
    contributes no points, it never excludes — so wrong-category queries
    recover (unlike ``category_enhanced_search``'s SQL ``WHERE``).
    """
    embedding = embed_query(query, client=client)
    # Serialize to pgvector text format so psycopg2 can bind it; cast in SQL.
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"

    sql = text(
        """
        WITH dense AS (
            SELECT pk, ROW_NUMBER() OVER (ORDER BY embedding <=> (:embedding)::vector) AS r_dense
            FROM articles
            WHERE embedding IS NOT NULL
        ),
        bm25 AS (
            SELECT pk, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_vector, q) DESC) AS r_bm25
            FROM articles, websearch_to_tsquery('english', :query) q
            WHERE search_vector @@ q
        ),
        fused AS (
            SELECT
                COALESCE(d.pk, b.pk) AS pk,
                COALESCE(1.0 / (:rrf_k + d.r_dense), 0.0)
                  + COALESCE(1.0 / (:rrf_k + b.r_bm25), 0.0) AS rrf
            FROM dense d
            FULL OUTER JOIN bm25 b ON d.pk = b.pk
        )
        SELECT a.pk, a.ka_number, a.title, a.category, a.subcategories,
               a.embedding <=> (:embedding)::vector AS distance
        FROM fused f
        JOIN articles a ON a.pk = f.pk
        ORDER BY f.rrf DESC
        LIMIT :k
        """
    )

    with SessionLocal() as session:
        rows = session.execute(sql, {
            "embedding": embedding_str,
            "query": query,
            "rrf_k": RRF_K,
            "k": k,
        }).all()

    out: list[SearchHit] = []
    for i, r in enumerate(rows[:k]):
        out.append(SearchHit(
            ka_number=r.ka_number,
            title=r.title,
            category=r.category,
            subcategories=list(r.subcategories or []),
            distance=float(r.distance) if r.distance is not None else 0.0,
            rank=i + 1,
        ))
    return out


# ---------------------------------------------------------------------------
# Hybrid retrieval + LLM reranker (two-stage)
# ---------------------------------------------------------------------------


def _rerank_prompt(query: str, hits: list[SearchHit], help_texts: dict[str, str]) -> str:
    """Build the reranker user prompt: query + each candidate's preview."""
    blocks = []
    for h in hits:
        preview = help_texts.get(h.ka_number or "", "")[:RERANK_HELP_TEXT_PREVIEW_CHARS]
        blocks.append(
            f"[{h.rank}] ka_number={h.ka_number}\n"
            f"title={h.title}\ncategory={h.category}\n"
            f"help_text_preview={preview}"
        )
    return f"User query:\n{query}\n\nCandidates:\n" + "\n---\n".join(blocks)


def rerank_candidates(
    client: OpenAI,
    query: str,
    hits: list[SearchHit],
    help_texts: dict[str, str],
) -> list[int]:
    """Ask the LLM to reorder candidate indices by relevance. Returns ranks (1-based)."""
    system = (
        "You are a relevance reranker for an NYC 311 retrieval system. "
        "Given a user query and candidate articles (each with ka_number, title, "
        "category, and a help_text_preview), return the candidate indices (the "
        "[N] numbers) in order of how well each article answers the query, most "
        "relevant first. Return JSON only."
    )
    user = _rerank_prompt(query, hits, help_texts)
    resp = client.chat.completions.create(
        model=RERANK_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "rerank",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "order": {
                            "type": "array",
                            "items": {"type": "integer"},
                        },
                    },
                    "required": ["order"],
                },
            },
        },
        temperature=0,
    )
    payload = json.loads(resp.choices[0].message.content)
    order = [int(i) for i in payload.get("order") or []]
    return order


def _apply_rerank(hits: list[SearchHit], order: list[int], k: int) -> list[SearchHit]:
    """Reorder hits by the LLM's rank order, keep top-k, reassign ranks 1..k.

    ``order`` is a list of the candidate [N] indices in relevance order. Invalid
    indices are dropped. If fewer than k valid indices remain, the unfilled
    slots keep their original order (degrade to the hybrid ranking).
    """
    by_rank = {h.rank: h for h in hits}
    out: list[SearchHit] = []
    used: set[int] = set()
    for idx in order:
        if idx in by_rank and idx not in used:
            out.append(by_rank[idx])
            used.add(idx)
        if len(out) >= k:
            break
    # Fill any remaining slots from the original hybrid order (LLM didn't cover all)
    for h in hits:
        if len(out) >= k:
            break
        if h.rank not in used:
            out.append(h)
            used.add(h.rank)
    # Reassign ranks 1..k in the new order, preserve original distance
    return [
        SearchHit(
            ka_number=h.ka_number,
            title=h.title,
            category=h.category,
            subcategories=h.subcategories,
            distance=h.distance,
            rank=i + 1,
        )
        for i, h in enumerate(out[:k])
    ]


def hybrid_reranked_search(
    query: str,
    k: int = 5,
    candidate_k: int = RERANK_CANDIDATES,
    client: OpenAI | None = None,
    help_texts: dict[str, str] | None = None,
) -> list[SearchHit]:
    """Two-stage: hybrid top-``candidate_k`` → ``gpt-4o-mini`` rerank to ``k``.

    One LLM call per query (same per-query budget as ``category_enhanced_search``),
    but spent reranking 20 candidates (high signal) instead of classifying the
    query (which, when wrong, excludes the answer). If the LLM call fails,
    degrades to the hybrid top-``k`` ranking.

    ``help_texts`` (keyed by ka_number) is optional; when None the preview is
    omitted from the reranker prompt — the eval harness preloads and passes it.
    """
    client = client or _openai_client()
    candidates = hybrid_search(query, k=candidate_k, client=client)
    if len(candidates) <= k:
        return candidates[:k]
    if help_texts is None:
        help_texts = _load_help_texts_for_hits(candidates)
    try:
        order = rerank_candidates(client, query, candidates, help_texts)
    except Exception as e:  # noqa: BLE001 - degrade to hybrid ranking
        print(f"  rerank failed ({type(e).__name__}), using hybrid order: {e}", flush=True)
        return candidates[:k]
    return _apply_rerank(candidates, order, k)