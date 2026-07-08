"""Postgres-backed tests for the articles API router.

Marked ``db`` so they skip when TEST_DATABASE_URL is not set.
"""

from __future__ import annotations

import pytest

from shared.models import Article


def _article(
    *,
    ka_number: str,
    title: str = "Untitled",
    category: str = "Noise",
    subcategories: list[str] | None = None,
    help_text: str = "Some help.",
    parent_ka: str | None = None,
    url: str | None = None,
    pk_offset: int = 0,
) -> Article:
    return Article(
        url=url or f"https://portal.311.nyc.gov/article/?kanumber={ka_number}",
        ka_number=ka_number,
        title=title,
        category=category,
        subcategories=subcategories or [],
        help_text=help_text,
        parent_ka=parent_ka,
        embedding=None,
        embedded_at=None,
    )


@pytest.mark.db
class TestListCategories:
    def test_empty_db_returns_empty_list(self, db_session, api_client):
        resp = api_client.get("/api/categories")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_children_excluded_from_counts(self, db_session, api_client):
        db_session.add(_article(ka_number="KA-1", category="Noise", subcategories=["Loud Music"]))
        db_session.add(_article(ka_number="KA-1-a", category="Noise", subcategories=["Loud Music"], parent_ka="KA-1"))
        db_session.add(_article(ka_number="KA-1-b", category="Noise", subcategories=["Loud Music"], parent_ka="KA-1"))
        db_session.add(_article(ka_number="KA-2", category="Sanitation", subcategories=["Recycling"]))
        db_session.commit()

        resp = api_client.get("/api/categories")
        assert resp.status_code == 200
        cats = {c["category"]: c for c in resp.json()}
        assert cats["Noise"]["article_count"] == 1
        assert cats["Sanitation"]["article_count"] == 1

    def test_children_subcategories_not_aggregated(self, db_session, api_client):
        # A child with a subcategory the parent doesn't have should not
        # surface that subcategory in the category browse list.
        db_session.add(_article(ka_number="KA-3", category="Noise", subcategories=["Loud Music"]))
        db_session.add(
            _article(
                ka_number="KA-3-a",
                category="Noise",
                subcategories=["Barking Dogs"],
                parent_ka="KA-3",
            )
        )
        db_session.commit()

        resp = api_client.get("/api/categories")
        cats = {c["category"]: c for c in resp.json()}
        assert "Barking Dogs" not in cats["Noise"]["subcategories"]
        assert "Loud Music" in cats["Noise"]["subcategories"]


@pytest.mark.db
class TestListArticles:
    def test_children_excluded_from_list(self, db_session, api_client):
        db_session.add(_article(ka_number="KA-10", title="Parent One"))
        db_session.add(_article(ka_number="KA-10-a", title="Child", parent_ka="KA-10"))
        db_session.commit()

        resp = api_client.get("/api/articles")
        assert resp.status_code == 200
        kas = [a["ka_number"] for a in resp.json()]
        assert "KA-10" in kas
        assert "KA-10-a" not in kas

    def test_category_filter_works_on_parents(self, db_session, api_client):
        db_session.add(_article(ka_number="KA-11", category="Noise"))
        db_session.add(_article(ka_number="KA-12", category="Sanitation"))
        db_session.commit()

        resp = api_client.get("/api/articles?category=Noise")
        kas = [a["ka_number"] for a in resp.json()]
        assert kas == ["KA-11"]

    def test_summary_shape_has_no_children_or_parent_title(self, db_session, api_client):
        db_session.add(_article(ka_number="KA-13"))
        db_session.add(_article(ka_number="KA-13-a", parent_ka="KA-13"))
        db_session.commit()

        resp = api_client.get("/api/articles")
        parent = next(a for a in resp.json() if a["ka_number"] == "KA-13")
        assert parent["children"] == []
        assert parent["parent_title"] is None
        assert parent["parent_ka"] is None

    @pytest.mark.parametrize(
        "params,expected_kas",
        [
            # All three Noise/Loud Music articles (title-ordered: Alpha, Bravo, Parent).
            ({"subcategory": "Loud Music"}, ["KA-10", "KA-11", "KA-13"]),
            ({"q": "parent"}, ["KA-13"]),                                # title ilike
            ({"q": "KA-11"}, ["KA-11"]),                                 # ka_number ilike
            ({"limit": 1}, ["KA-10"]),                                   # limit (title-ordered)
            # offset=1 skips Alpha (KA-10), leaves Bravo, Charlie, Parent.
            ({"offset": 1}, ["KA-11", "KA-12", "KA-13"]),
            # Both filters: Noise AND subcategory Loud Music → same as subcategory-only.
            ({"category": "Noise", "subcategory": "Loud Music"}, ["KA-10", "KA-11", "KA-13"]),
            ({"category": "Nonexistent"}, []),                           # no matches → empty list, not 404
        ],
    )
    def test_list_articles_filters(self, db_session, api_client, params, expected_kas):
        # Seed a stable set: KA-10 (Noise/Loud Music), KA-11 (Noise/Loud Music),
        # KA-12 (Sanitation/Recycling), KA-13 (Noise/Loud Music, title "Parent").
        # Note: list_articles orders by title, so the expected lists must reflect
        # that ordering, not insertion order.
        db_session.add(_article(ka_number="KA-10", title="Alpha", subcategories=["Loud Music"]))
        db_session.add(_article(ka_number="KA-11", title="Bravo", subcategories=["Loud Music"]))
        db_session.add(_article(ka_number="KA-12", title="Charlie", category="Sanitation", subcategories=["Recycling"]))
        db_session.add(_article(ka_number="KA-13", title="Parent", subcategories=["Loud Music"]))
        db_session.commit()

        resp = api_client.get("/api/articles", params=params)
        assert resp.status_code == 200
        kas = [a["ka_number"] for a in resp.json()]
        assert kas == expected_kas

    @pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 9999}, {"offset": -1}])
    def test_list_articles_rejects_bad_pagination(self, api_client, params):
        assert api_client.get("/api/articles", params=params).status_code == 422


@pytest.mark.db
class TestGetArticle:
    def test_parent_detail_returns_children_ordered_by_pk(self, db_session, api_client):
        # Insert children out of KA order to verify pk ordering.
        db_session.add(_article(ka_number="KA-20", title="Parent"))
        # Commit individually to get deterministic pk order.
        db_session.commit()
        db_session.add(_article(ka_number="KA-20-zeta", title="Zeta", parent_ka="KA-20"))
        db_session.commit()
        db_session.add(_article(ka_number="KA-20-alpha", title="Alpha", parent_ka="KA-20"))
        db_session.commit()

        resp = api_client.get("/api/articles/KA-20")
        assert resp.status_code == 200
        body = resp.json()
        assert body["parent_ka"] is None
        assert body["parent_title"] is None
        child_titles = [c["title"] for c in body["children"]]
        # pk order: Zeta inserted before Alpha.
        assert child_titles == ["Zeta", "Alpha"]

    def test_child_detail_returns_parent_title(self, db_session, api_client):
        db_session.add(_article(ka_number="KA-21", title="Big Parent"))
        db_session.commit()
        db_session.add(_article(ka_number="KA-21-sub", title="Sub", parent_ka="KA-21"))
        db_session.commit()

        resp = api_client.get("/api/articles/KA-21-sub")
        assert resp.status_code == 200
        body = resp.json()
        assert body["parent_ka"] == "KA-21"
        assert body["parent_title"] == "Big Parent"
        assert body["children"] == []

    def test_child_detail_when_parent_missing_returns_none_title(self, db_session, api_client):
        # Orphan child: parent_ka points at a non-existent row.
        db_session.add(_article(ka_number="KA-22-orphan", parent_ka="KA-999"))
        db_session.commit()

        resp = api_client.get("/api/articles/KA-22-orphan")
        assert resp.status_code == 200
        body = resp.json()
        assert body["parent_ka"] == "KA-999"
        assert body["parent_title"] is None

    def test_unknown_ka_returns_404_with_header(self, db_session, api_client):
        resp = api_client.get("/api/articles/KA-DOES-NOT-EXIST")
        assert resp.status_code == 404
        assert resp.headers.get("X-What-To-Do") is not None