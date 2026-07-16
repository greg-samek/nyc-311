"""add search_vector generated column for BM25 hybrid search

Revision ID: e3f4a5b6c7d8
Revises: d2e3f4a5b6c7
Create Date: 2026-07-08 16:00:00.000000

Adds a ``search_vector`` tsvector column to ``articles``, generated from
``title`` and ``help_text`` so Postgres maintains it automatically on every
insert/update (no backfill script, no new write path in crawl.py). A GIN
index supports fast ``@@`` full-text queries used by ``hybrid_search``.
"""

from alembic import op


revision = 'e3f4a5b6c7d8'
down_revision = 'd2e3f4a5b6c7'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE articles ADD COLUMN search_vector tsvector"
        " GENERATED ALWAYS AS"
        " (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(help_text, ''))) STORED"
    )
    op.execute("CREATE INDEX ix_articles_search_vector ON articles USING GIN (search_vector)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_articles_search_vector")
    op.execute("ALTER TABLE articles DROP COLUMN IF EXISTS search_vector")