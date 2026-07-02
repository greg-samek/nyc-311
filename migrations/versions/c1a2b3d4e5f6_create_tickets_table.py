"""create tickets table

Revision ID: c1a2b3d4e5f6
Revises: a8296783fb99
Create Date: 2026-07-01 18:30:00.000000
"""
from alembic import op
import sqlalchemy as sa


revision = 'c1a2b3d4e5f6'
down_revision = 'a8296783fb99'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'tickets',
        sa.Column('pk', sa.Integer(), nullable=False),
        sa.Column('ticket_number', sa.String(length=16), nullable=False),
        sa.Column('ka_number', sa.Text(), nullable=True),
        sa.Column('query', sa.Text(), nullable=True),
        sa.Column('category', sa.Text(), nullable=True),
        sa.Column('borough', sa.Text(), nullable=True),
        sa.Column('agency', sa.Text(), nullable=True),
        sa.Column(
            'status',
            sa.Enum('filed', 'in_progress', 'resolved', name='ticket_status'),
            nullable=False,
            server_default='filed',
        ),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text('now()'),
        ),
        sa.Column(
            'updated_at',
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text('now()'),
        ),
        sa.PrimaryKeyConstraint('pk'),
        sa.UniqueConstraint('ticket_number'),
    )
    op.create_index(op.f('ix_tickets_ticket_number'), 'tickets', ['ticket_number'], unique=True)
    op.create_index(op.f('ix_tickets_ka_number'), 'tickets', ['ka_number'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_tickets_ka_number'), table_name='tickets')
    op.drop_index(op.f('ix_tickets_ticket_number'), table_name='tickets')
    op.drop_table('tickets')
    sa.Enum(name='ticket_status').drop(op.get_bind(), checkfirst=False)