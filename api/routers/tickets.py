"""Tickets endpoints — create and inspect filed 311 service tickets."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.agency import agency_for
from api.deps import get_db
from api.schemas import TicketIn, TicketOut
from shared.models import Article, Ticket


router = APIRouter(prefix="/api", tags=["tickets"])


def _generate_ticket_number() -> str:
    # TKT-####, 4 digits, zero-padded.
    return f"TKT-{secrets.randbelow(9000) + 1000:04d}"


def _ticket_out(t: Ticket) -> TicketOut:
    return TicketOut(
        ticket_number=t.ticket_number,
        ka_number=t.ka_number,
        query=t.query,
        category=t.category,
        borough=t.borough,
        agency=t.agency,
        status=t.status,
        created_at=t.created_at,
        updated_at=t.updated_at,
    )


@router.post("/tickets", response_model=TicketOut, status_code=201)
def create_ticket(body: TicketIn, db: Session = Depends(get_db)) -> TicketOut:
    if not (body.ka_number or body.category or body.query):
        raise HTTPException(
            status_code=422,
            detail="A ticket needs at least a category, an article, or a description.",
            headers={"X-What-To-Do": "Describe the problem above, or pick a category first."},
        )

    agency: str | None = None
    if body.ka_number:
        article = db.execute(select(Article).where(Article.ka_number == body.ka_number)).scalar_one_or_none()
        if article is None:
            raise HTTPException(
                status_code=404,
                detail=f"No article with number {body.ka_number}.",
                headers={"X-What-To-Do": "Pick a matched service from the list above."},
            )
        agency = agency_for(article.title or "")
        # Backfill category from the article if the client didn't send one.
        if not body.category and article.category:
            body = body.model_copy(update={"category": article.category})

    # Retry on the rare collision.
    for _ in range(5):
        ticket_number = _generate_ticket_number()
        existing = db.execute(select(Ticket).where(Ticket.ticket_number == ticket_number)).scalar_one_or_none()
        if existing is None:
            break
    else:  # pragma: no cover - extremely unlikely
        raise HTTPException(status_code=500, detail="Could not allocate a ticket number.")

    ticket = Ticket(
        ticket_number=ticket_number,
        ka_number=body.ka_number,
        query=body.query,
        category=body.category,
        borough=body.borough,
        agency=agency,
        status="filed",
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return _ticket_out(ticket)


@router.get("/tickets/{ticket_number}", response_model=TicketOut)
def get_ticket(ticket_number: str, db: Session = Depends(get_db)) -> TicketOut:
    ticket = db.execute(select(Ticket).where(Ticket.ticket_number == ticket_number)).scalar_one_or_none()
    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail=f"No ticket with number {ticket_number}.",
            headers={"X-What-To-Do": "Check the ticket number from your confirmation, or file a new ticket."},
        )
    return _ticket_out(ticket)