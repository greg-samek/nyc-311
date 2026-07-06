"""add parent_ka column

Revision ID: d2e3f4a5b6c7
Revises: c1a2b3d4e5f6
Create Date: 2026-07-06 14:00:00.000000

Adds a nullable ``parent_ka`` column to ``articles``. Top-level articles
have NULL; each titled accordion card of a parent becomes a child row
whose ``parent_ka`` is the parent's KA number.
"""
from alembic import op
import sqlalchemy as sa


revision = 'd2e3f4a5b6c7'
down_revision = 'c1a2b3d4e5f6'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('articles', sa.Column('parent_ka', sa.Text(), nullable=True))
    op.create_index('ix_articles_parent_ka', 'articles', ['parent_ka'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_articles_parent_ka', table_name='articles')
    op.drop_column('articles', 'parent_ka')