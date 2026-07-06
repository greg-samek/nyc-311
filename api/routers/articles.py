"""Articles + categories endpoints."""

from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.agency import agency_for
from api.deps import get_db
from api.schemas import ArticleChild, ArticleOut, CategoryOut
from shared.models import Article


router = APIRouter(prefix="/api", tags=["articles"])


@router.get("/categories", response_model=list[CategoryOut])
def list_categories(db: Session = Depends(get_db)) -> list[CategoryOut]:
    rows = db.execute(
        select(Article.category, func.jsonb_array_elements_text(Article.subcategories).label("sub"))
        .where(Article.category.is_not(None), Article.parent_ka.is_(None))
    ).all()

    cat_to_subs: dict[str, set[str]] = defaultdict(set)
    cat_counts: dict[str, int] = defaultdict(int)

    # Count distinct parent articles per category (children inherit the
    # parent's category but shouldn't inflate the browse counts).
    cat_rows = db.execute(
        select(Article.category, func.count(Article.pk))
        .where(Article.category.is_not(None), Article.parent_ka.is_(None))
        .group_by(Article.category)
    ).all()
    for cat, cnt in cat_rows:
        cat_counts[cat] = int(cnt)

    for cat, sub in rows:
        if cat is None:
            continue
        cat_to_subs[cat].add(sub)

    return [
        CategoryOut(category=cat, subcategories=sorted(cat_to_subs[cat]), article_count=cat_counts.get(cat, 0))
        for cat in sorted(cat_to_subs.keys())
    ]


@router.get("/articles", response_model=list[ArticleOut])
def list_articles(
    category: str | None = Query(None),
    subcategory: str | None = Query(None),
    q: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[ArticleOut]:
    stmt = select(Article).where(Article.ka_number.is_not(None), Article.parent_ka.is_(None))
    if category:
        stmt = stmt.where(Article.category == category)
    if subcategory:
        stmt = stmt.where(Article.subcategories.op("@>")(f'["{subcategory}"]'))
    if q:
        like = f"%{q}%"
        stmt = stmt.where(Article.title.ilike(like) | Article.ka_number.ilike(like))
    stmt = stmt.order_by(Article.title).limit(limit).offset(offset)
    rows = db.execute(stmt).scalars().all()
    return [_article_out_summary(r) for r in rows]


@router.get("/articles/{ka}", response_model=ArticleOut)
def get_article(ka: str, db: Session = Depends(get_db)) -> ArticleOut:
    row = db.execute(select(Article).where(Article.ka_number == ka)).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No article with number {ka}.",
            headers={"X-What-To-Do": "Check the KA number and try again, or browse the knowledge base."},
        )
    return _article_out_full(row, db)


def _article_out_summary(r: Article) -> ArticleOut:
    """Lean shape for list endpoints — no children, no parent_title lookup."""
    return ArticleOut(
        ka_number=r.ka_number,
        title=r.title,
        category=r.category,
        subcategories=list(r.subcategories or []),
        agency=agency_for(r.title or ""),
        help_text=r.help_text,
        parent_ka=r.parent_ka,
        url=r.url,
    )


def _article_out_full(r: Article, db: Session) -> ArticleOut:
    """Detail shape: loads children (for parents) or parent_title (for children)."""
    children: list[ArticleChild] = []
    parent_title: str | None = None

    if r.parent_ka is None:
        # Parent — load its children ordered by pk (card order).
        child_rows = db.execute(
            select(Article.ka_number, Article.title)
            .where(Article.parent_ka == r.ka_number)
            .order_by(Article.pk)
        ).all()
        children = [ArticleChild(ka_number=c_ka, title=c_title) for c_ka, c_title in child_rows]
    elif r.parent_ka:
        parent_row = db.execute(
            select(Article.title).where(Article.ka_number == r.parent_ka)
        ).first()
        parent_title = parent_row[0] if parent_row else None

    return ArticleOut(
        ka_number=r.ka_number,
        title=r.title,
        category=r.category,
        subcategories=list(r.subcategories or []),
        agency=agency_for(r.title or ""),
        help_text=r.help_text,
        parent_ka=r.parent_ka,
        parent_title=parent_title,
        children=children,
        url=r.url,
    )