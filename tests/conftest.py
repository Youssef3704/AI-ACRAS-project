import os
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
import pytest

from acras import db
from acras.config import Config


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        api_key="synthetic-test-key", base_url="https://example.invalid/api",
        database_url="postgresql://test.invalid/test", data_dir=tmp_path,
    )


@pytest.fixture
def database():
    """A disposable PostgreSQL schema, dropped after the test.

    Set ACRAS_TEST_DATABASE_URL to a throwaway PostgreSQL 14+ database. Do not
    point this at production.
    """
    url = os.environ.get("ACRAS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set ACRAS_TEST_DATABASE_URL to run real PostgreSQL integration tests")
    schema = f"acras_test_{uuid4().hex}"
    conn = psycopg.connect(url, row_factory=dict_row, connect_timeout=5)
    try:
        conn.execute(sql.SQL("create schema {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("set search_path to {}, public").format(sql.Identifier(schema)))
        conn.commit()
        assert db.run_migrations(conn) == ["001_schema.sql", "002_ingest_gap_coverage.sql"]
        assert db.run_migrations(conn) == []
        yield conn
    finally:
        conn.rollback()
        conn.execute("set search_path to public")
        conn.execute(sql.SQL("drop schema if exists {} cascade").format(sql.Identifier(schema)))
        conn.commit()
        conn.close()
