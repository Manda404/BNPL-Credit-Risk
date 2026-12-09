"""Monitor the approved model on the loans whose outcome is known (sprint S9).

Applications are grouped into cohorts by month of application. A cohort is
measured only once every one of its loans has reached its last due date by
`as_of`: a partly observed cohort would only show the loans that end early.
Replaying `as_of` (a past date) shows what the report said on that day.

For each mature cohort: ROC-AUC, KS, calibration error, predicted versus realized
credit loss, and the PSI of every feature against the model's training rows. A
threshold crossed (configs/data.yaml, `monitoring` and `drift`) raises an alert:
an alert asks a person to review the model, it never retrains it.

The report is written to `monitoring_report` and to MLflow. Run with `make db-monitor`.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import roc_auc_score
from sqlalchemy import Engine, delete, insert, select, text

from bnpl_credit_risk.data.drift import DataDriftReport
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import ModelVersion, MonitoringReport
from bnpl_credit_risk.evaluation import business_value as bv
from bnpl_credit_risk.evaluation.diagnostics import calibration_table, expected_calibration_error
from bnpl_credit_risk.evaluation.metrics import ks_statistic
from bnpl_credit_risk.models.registry import resolve_model_dir
from bnpl_credit_risk.settings import ProjectConfig, Settings
from bnpl_credit_risk.tracking.mlflow_tracker import MLflowTracker

# Every prediction of the model, with its outcome when there is one.
PREDICTIONS = f"""
SELECT f.*, pr.pd, o.default_flag, o.observed_at
FROM {SCHEMA}.prediction pr
JOIN {SCHEMA}.v_application_features f ON f.application_id = pr.application_id
LEFT JOIN {SCHEMA}.loan_outcome o ON o.application_id = pr.application_id
WHERE pr.model_version = :model_version
"""

# The rows the model was trained on: the reference of the drift measures.
TRAINING = f"""
SELECT f.*
FROM {SCHEMA}.v_application_features f
JOIN {SCHEMA}.data_split_assignment a ON a.application_id = f.application_id
WHERE a.split_id = :split_id AND a.partition = 'train'
"""

ID_COLUMNS = ["user_id", "application_id", "customer_id"]


def monitor_database(
    settings: Settings,
    config: ProjectConfig,
    engine: Engine | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Measure the approved model on every cohort that is mature on `as_of` (today by
    default), store the report and return it."""
    log = logger.bind(pipeline="data_platform.monitoring")
    as_of = as_of or date.today()
    version = resolve_model_dir(settings.resolve(settings.artifacts_dir) / "models", "latest").name
    engine = engine or create_db_engine()

    with engine.connect() as connection:
        split_id = connection.execute(
            select(ModelVersion.split_id).where(ModelVersion.model_version == version)
        ).scalar_one_or_none()
        if split_id is None:
            raise ValueError(f"Model {version} is not in the database: run make db-load")
        scored = pd.read_sql(text(PREDICTIONS), connection, params={"model_version": version})
        training = pd.read_sql(text(TRAINING), connection, params={"split_id": split_id})
    if scored.empty:
        raise ValueError(f"No application scored by model {version}: run make db-score")

    features = training.drop(columns=ID_COLUMNS)
    drift = DataDriftReport(
        numeric_columns=tuple(config.data.numeric_columns),
        categorical_columns=tuple(config.data.categorical_columns),
        target_column=config.data.target_column,
        date_column=config.data.date_column,
        warning_psi=config.data.drift.warning_psi,
        critical_psi=config.data.drift.critical_psi,
    )
    month = pd.to_datetime(scored["transaction_date"]).dt.to_period("M").dt.start_time
    cohorts = [
        _cohort(str(start.date()), rows, features, drift, config, as_of)
        for start, rows in scored.groupby(month)
    ]
    report: dict[str, Any] = {
        "model_version": version,
        "as_of": as_of.isoformat(),
        "cohorts": cohorts,
        "alerts": [alert for cohort in cohorts for alert in cohort["alerts"]],
    }

    with engine.begin() as connection:
        # Running the same day again replaces that day's report.
        connection.execute(
            delete(MonitoringReport).where(
                MonitoringReport.model_version == version, MonitoringReport.as_of == as_of
            )
        )
        connection.execute(
            insert(MonitoringReport),
            [
                {
                    "model_version": version,
                    "as_of": as_of,
                    "cohort": date.fromisoformat(cohort["cohort"]),
                    "applications": cohort["applications"],
                    "mature": cohort["mature"],
                    "metrics": {
                        k: v
                        for k, v in cohort.items()
                        if k not in ("cohort", "applications", "mature", "alerts")
                    },
                    "alerts": cohort["alerts"],
                }
                for cohort in cohorts
            ],
        )
    report["mlflow_run_id"] = MLflowTracker(config).log_monitoring_report(report)

    mature = sum(cohort["mature"] for cohort in cohorts)
    log.info(
        "Monitoring of model {} as of {}: {} cohort(s), {} mature, {} alert(s)",
        version,
        as_of,
        len(cohorts),
        mature,
        len(report["alerts"]),
    )
    for alert in report["alerts"]:
        log.warning("Review the model: {}", alert)
    return report


def _cohort(
    name: str,
    rows: pd.DataFrame,
    features: pd.DataFrame,
    drift: DataDriftReport,
    config: ProjectConfig,
    as_of: date,
) -> dict[str, Any]:
    known = rows["observed_at"].notna() & (rows["observed_at"] <= as_of)
    entry: dict[str, Any] = {
        "cohort": name,
        "applications": len(rows),
        "outcomes_known": int(known.sum()),
        "mature": bool(known.all()),
        "alerts": [],
    }
    if not entry["mature"]:
        return entry

    y = rows["default_flag"].astype(int).to_numpy()
    probability = rows["pd"].to_numpy()
    both_classes = len(np.unique(y)) == 2
    credit_loss = bv.loan_cash_flows(rows, config.business)["credit_loss"].to_numpy()
    predicted_loss = float((probability * credit_loss).sum())
    realized_loss = float((y * credit_loss).sum())
    psi = drift.build(features, rows[features.columns]).set_index("feature")["psi"]
    entry |= {
        "roc_auc": float(roc_auc_score(y, probability)) if both_classes else None,
        "ks": ks_statistic(y, probability) if both_classes else None,
        "ece": expected_calibration_error(calibration_table(y, probability)),
        "average_pd": float(probability.mean()),
        "observed_default_rate": float(y.mean()),
        "predicted_loss": predicted_loss,
        "realized_loss": realized_loss,
        "loss_ratio": realized_loss / predicted_loss,
        "psi": {feature: float(value) for feature, value in psi.items()},
        "max_psi": float(psi.max()),
    }

    thresholds = config.data.monitoring
    if len(rows) < thresholds.min_cohort_size:
        return entry
    alerts = entry["alerts"]
    if entry["roc_auc"] is not None and entry["roc_auc"] < thresholds.min_roc_auc:
        alerts.append(f"{name}: ROC-AUC {entry['roc_auc']:.3f} < {thresholds.min_roc_auc}")
    if entry["ece"] > thresholds.max_ece:
        alerts.append(f"{name}: calibration error {entry['ece']:.3f} > {thresholds.max_ece}")
    if abs(entry["loss_ratio"] - 1) > thresholds.max_loss_gap:
        alerts.append(
            f"{name}: realized loss {realized_loss:.0f} vs predicted {predicted_loss:.0f} "
            f"(gap > {thresholds.max_loss_gap:.0%})"
        )
    for feature, value in psi[psi >= drift.critical_psi].items():
        alerts.append(f"{name}: drift on {feature} (PSI {value:.2f} >= {drift.critical_psi})")
    return entry


if __name__ == "__main__":
    from bnpl_credit_risk.logging import configure_logging
    from bnpl_credit_risk.settings import get_settings, load_config

    project_settings, project_config = get_settings(), load_config()
    configure_logging(project_settings, project_config.logging)
    print(json.dumps(monitor_database(project_settings, project_config), indent=2, default=str))
