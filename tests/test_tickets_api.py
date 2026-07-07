"""Postgres-backed tests for the tickets API router.

Marked ``db`` so they skip when TEST_DATABASE_URL is not set.
"""

from __future__ import annotations

import re

import pytest

from shared.models import Article, Ticket


def _article(ka: str, *, title: str = "Noise Complaint", category: str = "Noise") -> Article:
    return Article(
        url=f"https://portal.311.nyc.gov/article/?kanumber={ka}",
        ka_number=ka,
        title=title,
        category=category,
        subcategories=["Loud Music"],
        help_text="Some help.",
        parent_ka=None,
        embedding=None,
        embedded_at=None,
    )


@pytest.mark.db
class TestCreateTicket:
    def test_creates_with_ka_number_and_backfills_category(self, db_session, api_client):
        db_session.add(_article("KA-1", title="Noise Complaint", category="Noise"))
        db_session.commit()

        resp = api_client.post("/api/tickets", json={"ka_number": "KA-1", "query": "loud music"})
        assert resp.status_code == 201
        body = resp.json()
        assert re.match(r"^TKT-\d{4}$", body["ticket_number"])
        assert body["ka_number"] == "KA-1"
        assert body["query"] == "loud music"
        assert body["category"] == "Noise"  # backfilled from the article
        assert body["status"] == "filed"
        assert body["created_at"] == body["updated_at"]

    def test_agency_inferred_from_article_title(self, db_session, api_client):
        # "Recycling Collection" → DSNY via agency_for.
        db_session.add(_article("KA-2", title="Recycling Collection Schedule", category="Sanitation"))
        db_session.commit()

        resp = api_client.post("/api/tickets", json={"ka_number": "KA-2"})
        assert resp.status_code == 201
        assert resp.json()["agency"] == "DSNY"

    def test_creates_with_category_only_when_no_ka(self, api_client):
        resp = api_client.post("/api/tickets", json={"category": "Noise", "query": "loud"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["ka_number"] is None
        assert body["category"] == "Noise"
        assert body["agency"] is None  # no article to infer from

    def test_creates_with_query_only(self, api_client):
        resp = api_client.post("/api/tickets", json={"query": "something is wrong"})
        assert resp.status_code == 201
        assert resp.json()["query"] == "something is wrong"

    def test_borough_persisted(self, api_client):
        resp = api_client.post(
            "/api/tickets", json={"query": "x", "borough": "Brooklyn"}
        )
        assert resp.status_code == 201
        assert resp.json()["borough"] == "Brooklyn"

    def test_empty_body_rejected_with_422(self, api_client):
        resp = api_client.post("/api/tickets", json={})
        assert resp.status_code == 422
        assert resp.headers.get("X-What-To-Do") is not None

    def test_unknown_ka_returns_404(self, api_client):
        resp = api_client.post("/api/tickets", json={"ka_number": "KA-NOPE"})
        assert resp.status_code == 404
        assert resp.headers.get("X-What-To-Do") is not None

    def test_client_category_not_overwritten_by_article(self, db_session, api_client):
        # If the client sends a category AND a ka_number, the client's
        # category wins (the code only backfills when body.category is falsy).
        db_session.add(_article("KA-3", category="Noise"))
        db_session.commit()

        resp = api_client.post(
            "/api/tickets", json={"ka_number": "KA-3", "category": "Sanitation"}
        )
        assert resp.status_code == 201
        assert resp.json()["category"] == "Sanitation"

    def test_ticket_number_is_unique_per_create(self, db_session, api_client):
        db_session.add(_article("KA-4"))
        db_session.commit()

        nums = {
            api_client.post("/api/tickets", json={"ka_number": "KA-4"}).json()["ticket_number"]
            for _ in range(5)
        }
        assert len(nums) == 5  # no collisions in 5 creates


@pytest.mark.db
class TestGetTicket:
    def test_roundtrip_create_then_get(self, api_client):
        created = api_client.post(
            "/api/tickets", json={"category": "Noise", "query": "loud"}
        ).json()
        fetched = api_client.get(f"/api/tickets/{created['ticket_number']}")
        assert fetched.status_code == 200
        assert fetched.json() == created

    def test_unknown_ticket_number_returns_404(self, api_client):
        resp = api_client.get("/api/tickets/TKT-9999")
        assert resp.status_code == 404
        assert resp.headers.get("X-What-To-Do") is not None

    def test_persisted_to_db_independent_of_session(self, db_session, api_client):
        # Create via API, then read directly from the test session.
        body = api_client.post(
            "/api/tickets", json={"category": "Noise"}
        ).json()
        db_session.expire_all()
        row = db_session.query(Ticket).filter(Ticket.ticket_number == body["ticket_number"]).one()
        assert row.category == "Noise"
        assert row.status == "filed"


@pytest.mark.db
class TestTicketNumberCollisionRetry:
    def test_retries_on_collision_and_succeeds(self, db_session, api_client, monkeypatch):
        # Force the first two generated numbers to collide with an existing
        # ticket, then let the third be unique.
        db_session.add(Ticket(ticket_number="TKT-1111", status="filed"))
        db_session.commit()

        calls = iter(["TKT-1111", "TKT-1111", "TKT-4242"])
        monkeypatch.setattr(
            "api.routers.tickets._generate_ticket_number", lambda: next(calls)
        )

        resp = api_client.post("/api/tickets", json={"query": "x"})
        assert resp.status_code == 201
        assert resp.json()["ticket_number"] == "TKT-4242"