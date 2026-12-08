"""Loading the dataset into the database (sprint S4), on the 200-row fixture."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from bnpl_credit_risk.constants import LATEST_POINTER_FILENAME, SPLIT_FILENAME
from bnpl_credit_risk.data.partitioning import model_split_record
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.ingestion import load_database, register_split
from bnpl_credit_risk.exceptions import DataValidationError

DATA_TABLES = (
    "country, product_category, employment_type, merchant, customer, customer_profile, "
    "application, loan_outcome, installment_schedule, data_split, data_split_assignment, "
    "model_version"
)


@pytest.fixture
def engine(migrated_db: str) -> Iterator[Engine]:
    engine = create_db_engine(migrated_db)
    yield engine
    with engine.begin() as connection:
        tables = ", ".join(f"{SCHEMA}.{name}" for name in DATA_TABLES.split(", "))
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


def _counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as connection:
        return {
            name: connection.execute(text(f"SELECT count(*) FROM {SCHEMA}.{name}")).scalar_one()
            for name in DATA_TABLES.split(", ")
        }


def test_loads_one_application_per_user_and_writes_the_report(
    engine, test_settings, config, sample_df
) -> None:
    report = load_database(test_settings, config, engine)

    counts = _counts(engine)
    assert report["rows_accepted"] == len(sample_df) == counts["application"]
    assert counts["customer"] == counts["loan_outcome"] == counts["customer_profile"]
    assert report["rows_rejected"] == 0
    assert report["current_split"].startswith("skipped")
    assert report["approved_model"].startswith("skipped")
    assert json.loads(Path(report["report_path"]).read_text())["rows_read"] == len(sample_df)


def test_loading_twice_changes_no_count(engine, test_settings, config, split) -> None:
    load_database(test_settings, config, engine)
    first = _counts(engine)
    report = load_database(test_settings, config, engine)

    assert _counts(engine) == first
    assert set(report["inserted"].values()) == {0}


def test_records_the_split_and_the_model_trained_on_it(
    engine, test_settings, config, split
) -> None:
    report = load_database(test_settings, config, engine)

    assert report["current_split"] == split["split_id"]
    assert report["approved_model"] == "v1"
    with engine.connect() as connection:
        sides = dict(
            connection.execute(
                text(
                    f"SELECT partition, count(*) FROM {SCHEMA}.data_split_assignment "
                    "GROUP BY partition"
                )
            ).all()
        )
        model = connection.execute(
            text(f"SELECT split_id, algorithm FROM {SCHEMA}.model_version")
        ).one()
    assert sides == {"train": 150, "test": 50}
    assert tuple(model) == (split["split_id"], "XGBoost")


def test_values_match_the_source_row(engine, test_settings, config, sample_df) -> None:
    load_database(test_settings, config, engine)
    source = sample_df.iloc[0]
    with engine.connect() as connection:
        row = connection.execute(
            text(
                f"SELECT a.purchase_amount, a.transaction_date, p.credit_score, o.default_flag "
                f"FROM {SCHEMA}.application a "
                f"JOIN {SCHEMA}.customer_profile p USING (customer_id) "
                f"JOIN {SCHEMA}.loan_outcome o USING (application_id) "
                "WHERE a.application_id = :user_id"
            ),
            {"user_id": int(source["user_id"])},
        ).one()
    assert float(row.purchase_amount) == pytest.approx(source["purchase_amount"])
    assert row.transaction_date == source["transaction_date"].date()
    assert row.credit_score == source["credit_score"]
    assert row.default_flag == bool(source["default_flag"])


def test_refuses_a_split_with_users_missing_from_the_database(
    engine, test_settings, config
) -> None:
    load_database(test_settings, config, engine)
    record = model_split_record([1], [999_999], "user_id")
    with engine.begin() as connection, pytest.raises(DataValidationError, match="999999"):
        register_split(connection, record)
