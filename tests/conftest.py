"""Shared pytest fixtures.

DB-backed tests use a throwaway Postgres database. The URL is taken
from ``TEST_DATABASE_URL`` if set, otherwise defaults to the project's
docker-compose Postgres on a ``nyc311_test`` database. Tests auto-skip
if the database can't be reached (e.g. docker compose isn't running).

    docker compose up -d postgres
    docker exec 311-postgres-1 psql -U nyc311 -d postgres -c "CREATE DATABASE nyc311_test"
    pytest
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest


_DEFAULT_TEST_URL = "postgresql://nyc311:nyc311@localhost:54320/nyc311_test"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "db: marks tests that require a live Postgres (TEST_DATABASE_URL or docker-compose default)",
    )


def _test_database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", _DEFAULT_TEST_URL)


def _db_available(url: str) -> bool:
    """Quick connectivity check so tests skip instead of erroring."""
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(url, future=True)
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        finally:
            engine.dispose()
    except Exception:
        return False


_DB_AVAILABLE: bool | None = None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    global _DB_AVAILABLE
    if _DB_AVAILABLE is None:
        _DB_AVAILABLE = _db_available(_test_database_url())
    if _DB_AVAILABLE:
        return
    skip_db = pytest.mark.skip(reason="test database unavailable; skipping DB-backed test")
    for item in items:
        if "db" in item.keywords:
            item.add_marker(skip_db)


@pytest.fixture()
def db_session() -> Iterator:
    """Yield a Session against the test DB with a clean schema."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from shared.models import Base

    url = _test_database_url()

    # pgvector needs its extension installed before CREATE TABLE.
    from sqlalchemy import text

    engine = create_engine(url, future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture()
def api_client(db_session) -> Iterator:
    """TestClient with get_db overridden to use the test DB engine.

    Each request gets a fresh session bound to the same engine as
    ``db_session``. We can't share ``db_session`` directly because
    ``TestClient`` runs the ASGI app in a separate thread and SQLAlchemy
    sessions are not thread-safe.
    """
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from api.app import app
    from api.deps import get_db

    engine = db_session.bind  # type: ignore[attr-defined]
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def _override():
        session = TestSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture()
def api_client_no_db() -> Iterator:
    """TestClient that doesn't require a live Postgres.

    ``get_db`` is overridden to yield a no-op session. Use this for routes
    whose handlers don't actually touch the DB (e.g. search, when the
    retrievers are mocked), so those tests don't skip when docker isn't
    running.
    """
    from fastapi.testclient import TestClient

    from api.app import app
    from api.deps import get_db

    class _NullSession:
        def close(self): pass

    def _override():
        yield _NullSession()  # type: ignore[misc]

    app.dependency_overrides[get_db] = _override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.pop(get_db, None)