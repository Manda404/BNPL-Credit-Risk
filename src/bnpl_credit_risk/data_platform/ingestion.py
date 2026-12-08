"""Load the full dataset into the database (sprint S4, decisions D14 and D16).

The source is `data/raw/BNPL_CreditRisk_Dataset.csv`, never `train.csv` /
`test.csv`: each `user_id` becomes one customer and one application. Loading is
idempotent: rows already in the database are left untouched, so running it
twice changes no count. Run with `make db-load`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import Connection, Engine, func, select
from sqlalchemy.dialects.postgresql import insert

from bnpl_credit_risk.constants import SPLIT_FILENAME, VALIDATION_QUARANTINE
from bnpl_credit_risk.data.cleaning import BNPLDataCleaner
from bnpl_credit_risk.data.loaders import BNPLDataLoader
from bnpl_credit_risk.data.partitioning import model_split_record
from bnpl_credit_risk.data.schemas import training_input_schema
from bnpl_credit_risk.data.validation import BNPLDataValidator
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import (
    Application,
    Base,
    DataSplit,
    DataSplitAssignment,
    ModelVersion,
)
from bnpl_credit_risk.data_platform.synthetic import generate_synthetic_tables
from bnpl_credit_risk.exceptions import DataValidationError, ModelNotFoundError
from bnpl_credit_risk.models.registry import resolve_model_dir
from bnpl_credit_risk.settings import ProjectConfig, Settings

REPORT_FILENAME = "ingestion_report.json"

# Insertion order follows the foreign keys.
PROFILE_COLUMNS = [
    "customer_id",
    "age",
    "employment_type",
    "monthly_income",
    "credit_score",
    "app_usage_frequency",
]
APPLICATION_COLUMNS = [
    "application_id",
    "customer_id",
    "merchant_id",
    "product_category",
    "purchase_amount",
    "bnpl_installments",
    "debt_to_income_ratio",
    "transaction_date",
]
OUTCOME_COLUMNS = [
    "application_id",
    "default_flag",
    "repayment_delay_days",
    "missed_payments",
    "risk_score",
    "customer_segment",
    "observed_at",
]


def database_tables(
    applications: pd.DataFrame, seed: int = 42, merchant_fee_rate: float | None = None
) -> dict[str, pd.DataFrame]:
    """Rows of every data table, in insertion order, from validated dataset rows."""
    synthetic = generate_synthetic_tables(applications, seed, merchant_fee_rate)
    rows = applications.merge(
        synthetic["application_keys"], left_on="user_id", right_on="source_user_id"
    )
    rows["transaction_date"] = pd.to_datetime(rows["transaction_date"]).dt.date
    rows["default_flag"] = rows["default_flag"].astype(bool)
    schedule = synthetic["installment_schedule"]
    # The outcome is known once the last installment is due.
    rows["observed_at"] = rows["application_id"].map(
        schedule.groupby("application_id")["due_date"].max()
    )
    return {
        "country": synthetic["country"],
        "product_category": synthetic["product_category"],
        "employment_type": synthetic["employment_type"],
        "merchant": synthetic["merchant"],
        "customer": synthetic["customer"],
        "customer_profile": rows[PROFILE_COLUMNS],
        "application": rows[APPLICATION_COLUMNS],
        "loan_outcome": rows[OUTCOME_COLUMNS],
        "installment_schedule": schedule,
    }


def _count(connection: Connection, table_name: str) -> int:
    table = Base.metadata.tables[f"{SCHEMA}.{table_name}"]
    return int(connection.execute(select(func.count()).select_from(table)).scalar_one())


def insert_new_rows(connection: Connection, table_name: str, frame: pd.DataFrame) -> int:
    """Insert the rows whose primary key is not in the table yet; return how many."""
    table = Base.metadata.tables[f"{SCHEMA}.{table_name}"]
    before = _count(connection, table_name)
    # Plain Python values (psycopg does not adapt numpy scalars); NaN becomes NULL.
    records: list[dict[str, Any]] = frame.astype(object).replace({np.nan: None}).to_dict("records")  # type: ignore[assignment]
    if records:
        connection.execute(insert(table).on_conflict_do_nothing(), records)
    return _count(connection, table_name) - before


def register_split(connection: Connection, record: dict[str, Any]) -> str:
    """Record a train/test partition (a `model_split_record`) and the side of each user."""
    split_id: str = record["split_id"]
    ids = [*record["train_ids"], *record["test_ids"]]
    known = set(connection.execute(select(Application.application_id)).scalars())
    unknown = sorted(set(ids) - known)
    if unknown:
        raise DataValidationError(
            f"Split {split_id}: {len(unknown)} {record['id_column']}(s) are not in the "
            f"database, e.g. {unknown[:5]}"
        )
    connection.execute(
        insert(DataSplit).on_conflict_do_nothing(),
        {
            "split_id": split_id,
            "id_column": record["id_column"],
            "n_train": len(record["train_ids"]),
            "n_test": len(record["test_ids"]),
        },
    )
    assignments = [
        {"split_id": split_id, "application_id": int(i), "partition": partition}
        for partition in ("train", "test")
        for i in record[f"{partition}_ids"]
    ]
    connection.execute(insert(DataSplitAssignment).on_conflict_do_nothing(), assignments)
    return split_id


def _csv_ids(path: Path, id_column: str) -> Iterable[int]:
    return pd.read_csv(path, usecols=[id_column])[id_column]


def load_database(
    settings: Settings, config: ProjectConfig, engine: Engine | None = None
) -> dict[str, Any]:
    """Load the dataset, the current split and the approved model; write the report."""
    log = logger.bind(pipeline="data_platform.ingestion")
    engine = engine or create_db_engine()
    data_config = config.data
    id_column = data_config.id_column

    dataset = BNPLDataLoader(settings, data_config).load_raw()
    cleaned = BNPLDataCleaner(data_config).clean(dataset)
    validation = BNPLDataValidator(
        training_input_schema(data_config), VALIDATION_QUARANTINE
    ).validate(cleaned)
    tables = database_tables(
        validation.valid, settings.random_seed, config.business.merchant_fee_rate
    )

    split_dir = settings.resolve(config.data_split.output.directory)
    train_path = split_dir / config.data_split.output.train_filename
    test_path = split_dir / config.data_split.output.test_filename
    report: dict[str, Any] = {
        "source": str(settings.resolve(settings.data_raw_path)),
        "rows_read": len(dataset),
        "rows_accepted": len(validation.valid),
        "rows_rejected": len(dataset) - len(validation.valid),
        "rejection_reasons": validation.row_issue_counts,
        "rejected_ids": sorted(
            int(i) for i in set(dataset[id_column]) - set(validation.valid[id_column])
        ),
    }

    with engine.begin() as connection:
        report["inserted"] = {
            name: insert_new_rows(connection, name, frame) for name, frame in tables.items()
        }

        if train_path.exists() and test_path.exists():
            current = model_split_record(
                _csv_ids(train_path, id_column), _csv_ids(test_path, id_column), id_column
            )
            report["current_split"] = register_split(connection, current)
        else:
            report["current_split"] = f"skipped: {train_path.name} / {test_path.name} not found"

        try:
            model_dir = resolve_model_dir(
                settings.resolve(settings.artifacts_dir) / "models", "latest"
            )
        except ModelNotFoundError as exc:
            report["approved_model"] = f"skipped: {exc}"
        else:
            split_file = model_dir / SPLIT_FILENAME
            if split_file.exists():
                split_id = register_split(connection, json.loads(split_file.read_text()))
                metadata = json.loads((model_dir / "metadata.json").read_text())
                connection.execute(
                    insert(ModelVersion).on_conflict_do_nothing(),
                    {
                        "model_version": model_dir.name,
                        "split_id": split_id,
                        "algorithm": metadata.get("algorithm"),
                    },
                )
                report["approved_model"] = model_dir.name
            else:
                report["approved_model"] = (
                    f"skipped: {model_dir.name} has no {SPLIT_FILENAME}; "
                    "republish it with notebooks 05-06"
                )

        report["rows_in_database"] = {
            table.name: _count(connection, table.name) for table in Base.metadata.sorted_tables
        }

    report_dir = settings.resolve(data_config.validation.quarantine_output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / REPORT_FILENAME
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["report_path"] = str(report_path)
    log.info(
        "Loaded {} application(s), rejected {}, inserted {} report={}",
        report["rows_accepted"],
        report["rows_rejected"],
        report["inserted"],
        report_path,
    )
    return report


if __name__ == "__main__":
    from bnpl_credit_risk.logging import configure_logging
    from bnpl_credit_risk.settings import get_settings, load_config

    project_settings, project_config = get_settings(), load_config()
    configure_logging(project_settings, project_config.logging)
    print(json.dumps(load_database(project_settings, project_config), indent=2))
