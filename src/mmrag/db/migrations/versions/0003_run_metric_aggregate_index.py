"""Partial index on run-level metric rows, for the UI's run list and dashboard.

Run-level rows (query_id IS NULL) are ~7% of run_metric; without this index listing runs
scans the per-query rows too (3 s at 222 runs, 0.3 s with it).

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_run_metric_aggregate",
        "run_metric",
        ["run_id", "metric"],
        postgresql_where=sa.text("query_id IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_run_metric_aggregate", table_name="run_metric")
