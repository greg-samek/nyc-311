"""Postgres-backed tests for data/crawl.py DB operations + repair_articles.

These patch ``shared.database.SessionLocal`` to point at the test DB so
``upsert_records`` / ``fetch_existing_top_level_kas`` operate on the
throwaway database the ``db_session`` fixture sets up. OpenAI calls are
mocked out via ``embed_texts``.

Marked ``db`` so they skip when TEST_DATABASE_URL is not set.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from shared.models import Article


def _zero_vectors(n: int) -> list[list[float]]:
    from shared.models import EMBEDDING_DIM

    return [[0.0] * EMBEDDING_DIM for _ in range(n)]


@pytest.fixture()
def patched_sessionlocal(db_session, monkeypatch):
    """Make data.crawl use the test DB's session factory.

    ``data.crawl`` imports ``SessionLocal`` from ``shared.database`` at
    module level, so we patch the attribute on the crawl module.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import data.crawl as crawl_mod
    import shared.database as shared_db

    url = db_session.bind.url.render_as_string(hide_password=False)  # type: ignore[attr-defined]
    engine = create_engine(url, future=True)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    # The db_session fixture already created the schema on its own engine.
    # Bind the new engine to the same DB — Base.metadata is already in sync.
    monkeypatch.setattr(crawl_mod, "SessionLocal", TestSession)
    monkeypatch.setattr(shared_db, "SessionLocal", TestSession)
    yield TestSession
    engine.dispose()


def _ref(ka: str = "KA-500", category: str = "Noise"):
    from data.crawl import ArticleRef

    return ArticleRef(
        url=f"https://portal.311.nyc.gov/article/?kanumber={ka}",
        ka_number=ka,
        category=category,
        subcategories=["Loud Music"],
        title="Parent",
        parent_ka=None,
    )


def _records_for(ka: str, summary: str, children: list[tuple[str, str]]):
    """Build ArticleRecords directly without HTML parsing."""
    from data.crawl import ArticleRecord, ArticleRef, slugify

    ref = _ref(ka=ka)
    records = [ArticleRecord(ref=ref, title="Parent", help_text=summary, embed_text=summary, slug=None)]
    seen: dict[str, int] = {}
    for heading, body in children:
        base = slugify(heading)
        slug = base
        if slug in seen:
            seen[base] += 1
            slug = f"{base}-{seen[base]}"
        else:
            seen[base] = 1
        child_ref = ArticleRef(
            url=f"{ref.url}#{slug}",
            ka_number=f"{ka}-{slug}",
            category=ref.category,
            subcategories=list(ref.subcategories),
            title=heading,
            parent_ka=ka,
        )
        records.append(
            ArticleRecord(
                ref=child_ref,
                title=heading,
                help_text=body,
                embed_text=f"Parent — {heading}\n{body}",
                slug=slug,
            )
        )
    return records


# ── upsert_records ────────────────────────────────────────────────────


@pytest.mark.db
class TestUpsertRecords:
    def test_inserts_parent_and_children(self, db_session, patched_sessionlocal):
        from data.crawl import upsert_records

        records = _records_for("KA-500", "Summary.", [("Eligibility", "Reside."), ("Apply", "Online.")])
        upsert_records(records, _zero_vectors(3))

        rows = db_session.query(Article).order_by(Article.pk).all()
        assert len(rows) == 3
        parent = next(r for r in rows if r.parent_ka is None)
        assert parent.ka_number == "KA-500"
        assert parent.help_text == "Summary."
        kids = [r for r in rows if r.parent_ka is not None]
        assert {k.ka_number for k in kids} == {"KA-500-eligibility", "KA-500-apply"}
        for k in kids:
            assert k.parent_ka == "KA-500"

    def test_re_upsert_updates_existing_in_place(self, db_session, patched_sessionlocal):
        from data.crawl import upsert_records

        records = _records_for("KA-501", "Old summary.", [])
        upsert_records(records, _zero_vectors(1))
        before = db_session.query(Article).filter(Article.ka_number == "KA-501").one()
        assert before.help_text == "Old summary."
        assert before.embedded_at is not None
        first_embedded_at = before.embedded_at

        records2 = _records_for("KA-501", "New summary.", [])
        upsert_records(records2, _zero_vectors(1))
        db_session.expire_all()
        after = db_session.query(Article).filter(Article.ka_number == "KA-501").one()
        assert after.help_text == "New summary."
        assert after.pk == before.pk  # same row, updated in place
        # The refactor's whole point was re-embedding on repair — verify it.
        assert after.embedded_at is not None
        assert after.embedded_at >= first_embedded_at
        assert after.embedding is not None

    def test_stale_child_cleanup_deletes_orphans(self, db_session, patched_sessionlocal):
        from data.crawl import upsert_records

        # First crawl: two children.
        records = _records_for("KA-502", "Sum.", [("Alpha", "A."), ("Beta", "B.")])
        upsert_records(records, _zero_vectors(3))
        assert db_session.query(Article).filter(Article.parent_ka == "KA-502").count() == 2

        # Re-crawl with only Alpha remaining — Beta is now stale.
        records2 = _records_for("KA-502", "Sum.", [("Alpha", "A. updated.")])
        upsert_records(records2, _zero_vectors(2))
        db_session.expire_all()
        kids = db_session.query(Article).filter(Article.parent_ka == "KA-502").all()
        assert {k.ka_number for k in kids} == {"KA-502-alpha"}
        assert db_session.query(Article).filter(Article.ka_number == "KA-502-beta").count() == 0

    def test_stale_cleanup_only_touches_touched_parents(self, db_session, patched_sessionlocal):
        from data.crawl import upsert_records

        # Two parents, each with a child.
        upsert_records(_records_for("KA-503", "S.", [("A", "1")]), _zero_vectors(2))
        upsert_records(_records_for("KA-504", "S.", [("B", "2")]), _zero_vectors(2))
        assert db_session.query(Article).filter(Article.parent_ka == "KA-504").count() == 1

        # Re-crawl KA-503 with a different child. KA-504's child must survive,
        # and KA-503's old child "A" must be cleaned up.
        upsert_records(_records_for("KA-503", "S.", [("A-replacement", "1")]), _zero_vectors(2))
        db_session.expire_all()
        assert db_session.query(Article).filter(Article.parent_ka == "KA-504").count() == 1
        # KA-503 now has only the replacement child; old "A" is stale-deleted.
        assert db_session.query(Article).filter(Article.parent_ka == "KA-503").count() == 1
        assert (
            db_session.query(Article)
            .filter(Article.ka_number == "KA-503-a")
            .count()
            == 0
        )


# ── fetch_existing_top_level_kas ──────────────────────────────────────


@pytest.mark.db
def test_fetch_existing_top_level_kas(db_session, patched_sessionlocal):
    from data.crawl import fetch_existing_top_level_kas

    db_session.add(Article(url="u1", ka_number="KA-600", parent_ka=None))
    db_session.add(Article(url="u2", ka_number="KA-601", parent_ka=None))
    db_session.add(Article(url="u3", ka_number="KA-600-a", parent_ka="KA-600"))
    db_session.commit()

    result = fetch_existing_top_level_kas()
    assert result == {"KA-600", "KA-601"}


# ── embed_and_upsert ──────────────────────────────────────────────────


@pytest.mark.db
class TestEmbedAndUpsert:
    def test_empty_records_is_noop(self, db_session, patched_sessionlocal):
        from data.crawl import embed_and_upsert

        with patch("data.crawl.embed_texts") as mock_embed:
            embed_and_upsert(None, "model", [])
            mock_embed.assert_not_called()

    def test_calls_embed_then_upsert(self, db_session, patched_sessionlocal):
        from data.crawl import embed_and_upsert

        records = _records_for("KA-700", "Sum.", [])
        with patch("data.crawl.embed_texts", return_value=_zero_vectors(1)) as mock_embed:
            embed_and_upsert(None, "text-embedding-3-large", records)
            mock_embed.assert_called_once()
            args, _ = mock_embed.call_args
            assert args[1] == "text-embedding-3-large"
            # The refactor split parent summary vs. child embed_text — verify
            # the texts passed to embed_texts are the embed_text fields,
            # not help_text. Here there's one parent with embed_text="Sum.".
            texts = args[2]
            assert texts == ["Sum."]

        assert db_session.query(Article).filter(Article.ka_number == "KA-700").count() == 1

    def test_child_embed_text_used_for_embedding(self, db_session, patched_sessionlocal):
        """Verify child records embed their context-rich embed_text, not help_text."""
        from data.crawl import embed_and_upsert

        records = _records_for("KA-701", "Parent summary.", [("Steps", "Do things.")])
        with patch("data.crawl.embed_texts", return_value=_zero_vectors(2)) as mock_embed:
            embed_and_upsert(None, "model", records)
            texts = mock_embed.call_args.args[2]
            # Parent embed_text is the summary; child embed_text is
            # "Parent — Steps\nDo things." (title comes from _records_for → "Parent").
            assert texts[0] == "Parent summary."
            assert texts[1] == "Parent — Steps\nDo things."


# ── repair_articles.repair ────────────────────────────────────────────


@pytest.mark.db
class TestRepair:
    def test_repairs_single_ka(self, db_session, patched_sessionlocal):
        # Seed an existing parent row.
        db_session.add(Article(
            url="https://portal.311.nyc.gov/article/?kanumber=KA-800",
            ka_number="KA-800",
            title="Old Title",
            category="Noise",
            subcategories=["Loud Music"],
            help_text="old help",
            parent_ka=None,
        ))
        db_session.commit()

        from data.repair_articles import repair

        fake_html = """
        <html><body>
          <h1 class="entry-title">New Title</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">New summary.</div></div>
              <div class="card">
                <div class="card-header"><h4>Steps</h4></div>
                <div class="card-body">Do things.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        with patch("data.repair_articles.http_get", return_value=fake_html), \
             patch("data.crawl.http_get", return_value=fake_html), \
             patch("data.crawl.embed_texts", return_value=_zero_vectors(2)):
            repaired, skipped, failed = repair("KA-800")

        assert repaired == 1
        assert skipped == 0
        assert failed == 0

        row = db_session.query(Article).filter(Article.ka_number == "KA-800").one()
        assert row.title == "New Title"
        assert row.help_text == "New summary."
        kids = db_session.query(Article).filter(Article.parent_ka == "KA-800").all()
        assert {k.ka_number for k in kids} == {"KA-800-steps"}

    def test_skips_row_with_no_url(self, db_session, patched_sessionlocal):
        db_session.add(Article(
            url="placeholder",
            ka_number="KA-801",
            title=None,
            parent_ka=None,
        ))
        # Manually null out url to test the skip path (Column is nullable=False,
        # so we use a sentinel and patch _load_target_refs to return a row
        # whose .url is None).
        from data.repair_articles import repair
        from shared.models import Article as A

        class FakeRow:
            url = None
            ka_number = "KA-801"
            category = "Noise"
            subcategories = []
            title = None

        with patch("data.repair_articles._load_target_refs", return_value=[FakeRow()]):
            repaired, skipped, failed = repair(None)
        assert skipped == 1
        assert repaired == 0

    def test_http_error_counted_as_failed(self, db_session, patched_sessionlocal):
        import requests

        db_session.add(Article(
            url="https://portal.311.nyc.gov/article/?kanumber=KA-802",
            ka_number="KA-802",
            title="X",
            category="Noise",
            subcategories=[],
            parent_ka=None,
        ))
        db_session.commit()

        from data.repair_articles import repair

        bad_resp = requests.Response()
        bad_resp.status_code = 500
        err = requests.HTTPError("server error", response=bad_resp)

        with patch("data.repair_articles.http_get", side_effect=err), \
             patch("data.crawl.http_get", side_effect=err):
            repaired, skipped, failed = repair("KA-802")
        assert failed == 1
        assert repaired == 0

    def test_generic_exception_counted_as_failed(self, db_session, patched_sessionlocal):
        # The `except Exception` branch in repair() — distinct from HTTPError.
        db_session.add(Article(
            url="https://portal.311.nyc.gov/article/?kanumber=KA-803",
            ka_number="KA-803",
            title="Y",
            category="Noise",
            subcategories=[],
            parent_ka=None,
        ))
        db_session.commit()

        from data.repair_articles import repair

        with patch("data.repair_articles.http_get", side_effect=RuntimeError("boom")), \
             patch("data.crawl.http_get", side_effect=RuntimeError("boom")):
            repaired, skipped, failed = repair("KA-803")
        assert failed == 1
        assert repaired == 0
        assert skipped == 0