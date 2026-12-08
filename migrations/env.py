"""Alembic environment: owner connection from Settings, schema from the ORM models."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context

from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import Base

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name)

target_metadata = Base.metadata


def include_name(name: str | None, type_: str, parent_names: object) -> bool:
    # Only the project's schema: never touch other schemas of the server.
    return name == SCHEMA if type_ == "schema" else True


def run_migrations_online() -> None:
    url = context.config.attributes.get("url")  # set by tests; otherwise Settings
    engine = create_db_engine(url)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_schemas=True,
            include_name=include_name,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("Offline mode is not supported: run against a database.")
run_migrations_online()
