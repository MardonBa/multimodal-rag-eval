"""Stored, indexed tsvector of page text, for page lookup in the annotation UI.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "page",
        sa.Column(
            "text_tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', coalesce(canonical_text, ''))", persisted=True),
        ),
    )
    op.create_index("ix_page_text_tsv", "page", ["text_tsv"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("ix_page_text_tsv", table_name="page")
    op.drop_column("page", "text_tsv")
