"""Throwaway `bnpl_test` database on the server of `make db-up`, migrated to head.

Skipped when the server is not running, unless BNPL_REQUIRE_DB=1 (CI), where an
unreachable database is a failure.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from bnpl_credit_risk.data_platform.db import create_db_engine, server_version
from bnpl_credit_risk.settings import get_settings, project_root

TEST_DATABASE = "bnpl_test"


def _test_url(url: str) -> str:
    return make_url(url).set(database=TEST_DATABASE).render_as_string(hide_password=False)


@pytest.fixture(scope="module")
def admin_engine() -> Iterator[Engine]:
    engine = create_db_engine(isolation_level="AUTOCOMMIT")
    try:
        server_version(engine)
    except OperationalError as exc:
        if os.environ.get("BNPL_REQUIRE_DB") == "1":
            raise
        pytest.skip(f"PostgreSQL not reachable (run `make db-up`): {exc.orig}")
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def test_db(admin_engine: Engine) -> Iterator[str]:
    with admin_engine.connect() as connection:
        connection.execute(text(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)"))
        connection.execute(text(f"CREATE DATABASE {TEST_DATABASE}"))
    yield _test_url(get_settings().database_url)
    with admin_engine.connect() as connection:
        connection.execute(text(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)"))


def _alembic(url: str) -> Config:
    config = Config(str(project_root() / "alembic.ini"))
    config.attributes["url"] = url
    return config


@pytest.fixture(scope="module")
def migrated_db(test_db: str) -> str:
    command.upgrade(_alembic(test_db), "head")
    return test_db


@pytest.fixture
def alembic_config(migrated_db: str) -> Config:
    return _alembic(migrated_db)


@pytest.fixture
def readonly_url(test_db: str) -> str:
    """URL of the agent's read-only role on the test database."""
    return _test_url(get_settings().database_readonly_url)
