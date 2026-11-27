"""Integration fixtures: each test session gets a fresh, throwaway database.

Uses the server in MMRAG_DATABASE_URL (default: docker compose). If it's unreachable, the
tests skip locally, or fail when MMRAG_REQUIRE_DB=1 (set in CI).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import OperationalError

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

pytestmark = pytest.mark.integration


def _admin_engine(url: str) -> Engine:
    return create_engine(make_url(url).set(database="postgres"), isolation_level="AUTOCOMMIT")


@pytest.fixture(scope="session")
def empty_db_url() -> Iterator[str]:
    base = load_settings().database_url
    admin = _admin_engine(base)
    name = f"mmrag_test_{uuid.uuid4().hex[:10]}"
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except OperationalError as exc:
        if os.environ.get("MMRAG_REQUIRE_DB") == "1":
            raise
        pytest.skip(
            f"Postgres not reachable ({exc.__class__.__name__}); run `docker compose up -d`"
        )
    url = make_url(base).set(database=name).render_as_string(hide_password=False)
    try:
        yield url
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(scope="session")
def migrated_db_url(empty_db_url: str) -> str:
    db.upgrade(empty_db_url)
    return empty_db_url


@pytest.fixture()
def engine(migrated_db_url: str) -> Iterator[Engine]:
    eng = db.make_engine(migrated_db_url)
    yield eng
    eng.dispose()
