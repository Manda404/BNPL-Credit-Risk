"""Connection to the platform's PostgreSQL database."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine, text

from bnpl_credit_risk.settings import Settings, get_settings

SCHEMA = "bnpl"


def create_db_engine(
    url: str | None = None, *, readonly: bool = False, **engine_options: Any
) -> Engine:
    """Engine for the owner URL, or the agent's read-only URL, from Settings by default."""
    if url is None:
        settings: Settings = get_settings()
        url = settings.database_readonly_url if readonly else settings.database_url
    return create_engine(url, pool_pre_ping=True, **engine_options)


def server_version(engine: Engine) -> str:
    """Open a connection and return the server version (raises if unreachable)."""
    with engine.connect() as connection:
        return str(connection.execute(text("SHOW server_version")).scalar_one())
