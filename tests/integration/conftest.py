"""Throwaway `bnpl_test` database on the server of `make db-up`, migrated to head.

Skipped when the server is not running, unless BNPL_REQUIRE_DB=1 (CI), where an
unreachable database is a failure.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from bnpl_credit_risk.constants import LATEST_POINTER_FILENAME, SPLIT_FILENAME
from bnpl_credit_risk.data.partitioning import model_split_record
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine, server_version
from bnpl_credit_risk.data_platform.ingestion import load_database
from bnpl_credit_risk.data_platform.models import Base
from bnpl_credit_risk.models.persistence import ArtifactBundle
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


@pytest.fixture
def engine(migrated_db: str) -> Iterator[Engine]:
    """Owner engine on the test database; every table is emptied afterwards."""
    engine = create_db_engine(migrated_db)
    yield engine
    with engine.begin() as connection:
        tables = ", ".join(f"{SCHEMA}.{table.name}" for table in Base.metadata.sorted_tables)
        connection.execute(text(f"TRUNCATE {tables} CASCADE"))
    engine.dispose()


@pytest.fixture
def config(test_config, tmp_path: Path):
    """Reports in tmp_path; the split files of test_config live in tmp_path/raw."""
    validation = test_config.data.validation.model_copy(
        update={"quarantine_output_dir": str(tmp_path / "reports")}
    )
    data = test_config.data.model_copy(update={"validation": validation})
    return test_config.model_copy(update={"data": data})


@pytest.fixture
def tracked_config(config, tmp_path: Path, monkeypatch):
    """`config` with MLflow tracking on, in tmp_path/mlruns."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mlflow = config.training.mlflow.model_copy(
        update={"enabled": True, "directory": str(tmp_path / "mlruns")}
    )
    training = config.training.model_copy(update={"mlflow": mlflow})
    return config.model_copy(update={"training": training})


@pytest.fixture
def split(sample_df: pd.DataFrame, tmp_path: Path) -> dict:
    """train.csv / test.csv as notebook 01 writes them, and an approved model trained on them."""
    raw = tmp_path / "raw"
    raw.mkdir()
    train, test = sample_df.iloc[:150], sample_df.iloc[150:]
    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)
    record = model_split_record(train["user_id"], test["user_id"], "user_id")
    models = tmp_path / "artifacts" / "models"
    (models / "v1").mkdir(parents=True)
    (models / LATEST_POINTER_FILENAME).write_text(json.dumps({"version": "v1"}))
    (models / "v1" / "metadata.json").write_text(json.dumps({"algorithm": "XGBoost"}))
    (models / "v1" / SPLIT_FILENAME).write_text(json.dumps(record))
    return record


@pytest.fixture
def published_model(fitted_model, test_settings, config) -> None:
    """Publish an approved model `v1` as notebook 06 does; its split.json comes from
    the `split` fixture (150 train, 50 test)."""
    ArtifactBundle(
        pipeline=fitted_model,
        metadata={"approved_for_inference": True, "algorithm": "XGBoost"},
        metrics={},
        threshold={
            "threshold": 0.5,
            "risk_bands": [band.model_dump() for band in config.training.risk_bands],
        },
        feature_schema={"input_features": fitted_model.feature_names},
        version="v1",
    ).save(test_settings.resolve(test_settings.artifacts_dir) / "models")


@pytest.fixture
def loaded(engine, split, published_model, test_settings, config):
    """The sample loaded in the test database, with the approved model `v1` and its split."""
    load_database(test_settings, config, engine)
    return engine
