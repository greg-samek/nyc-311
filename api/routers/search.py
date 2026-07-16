"""Search endpoints wrapping the retrievers in data.retrievers."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.agency import agency_for
from api.deps import get_db
from api.schemas import ClassificationEntry, SearchHitOut, SearchResponse
from data.retrievers import (
    category_enhanced_search,
    hybrid_reranked_search,
    hybrid_search,
    naive_search,
)


router = APIRouter(prefix="/api", tags=["search"])


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="The resident's complaint or question in plain language."),
    k: int = Query(6, ge=1, le=20),
    strategy: str = Query("hybrid-reranked", pattern="^(naive|category-enhanced|hybrid|hybrid-reranked)$"),
    db: Session = Depends(get_db),  # noqa: ARG001 - keeps the request bound to a session
) -> SearchResponse:
    q = q.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query is empty.", headers={"X-What-To-Do": "Describe what's happening in a few words."})

    try:
        if strategy == "naive":
            hits = naive_search(q, k=k)
            classification: list[tuple[str, str | None]] = []
        elif strategy == "hybrid":
            hits = hybrid_search(q, k=k)
            classification = []
        elif strategy == "hybrid-reranked":
            hits = hybrid_reranked_search(q, k=k)
            classification = []
        else:
            hits, classification = category_enhanced_search(q, k=k)
    except Exception as e:  # noqa: BLE001 - surface retrieval failures to the client
        raise HTTPException(
            status_code=503,
            detail=f"Search is unavailable right now: {e.__class__.__name__}.",
            headers={"X-What-To-Do": "Try again in a moment. If it keeps failing, the embedding service may be down."},
        ) from e

    return SearchResponse(
        query=q,
        strategy=strategy,
        hits=[
            SearchHitOut(
                ka_number=h.ka_number,
                title=h.title,
                category=h.category,
                subcategories=list(h.subcategories or []),
                agency=agency_for(h.title or ""),
                distance=h.distance,
                rank=h.rank,
            )
            for h in hits
        ],
        classification=[ClassificationEntry(category=c, subcategory=s) for c, s in classification],
    )