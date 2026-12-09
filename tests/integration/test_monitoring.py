"""Monitoring of the approved model on mature cohorts (sprint S9)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import text

from bnpl_credit_risk.data_platform.db import SCHEMA
from bnpl_credit_risk.data_platform.monitoring import monitor_database
from bnpl_credit_risk.data_platform.scoring import score_database


@pytest.fixture
def monitoring_config(config, tmp_path: Path):
    """Every cohort judged (the sample's cohorts hold 1 to 5 loans), MLflow in tmp_path."""
    monitoring = config.data.monitoring.model_copy(update={"min_cohort_size": 1})
    mlflow = config.training.mlflow.model_copy(
        update={"enabled": True, "directory": str(tmp_path / "mlruns")}
    )
    return config.model_copy(
        update={
            "data": config.data.model_copy(update={"monitoring": monitoring}),
            "training": config.training.model_copy(update={"mlflow": mlflow}),
        }
    )


def test_cohorts_are_not_measured_before_their_outcomes_are_known(
    loaded, test_settings, monitoring_config
) -> None:
    score_database(test_settings, monitoring_config, loaded)

    report = monitor_database(test_settings, monitoring_config, loaded, as_of=date(2023, 1, 1))

    assert report["cohorts"]
    assert not any(cohort["mature"] for cohort in report["cohorts"])
    assert all("roc_auc" not in cohort for cohort in report["cohorts"])
    assert report["alerts"] == []


def test_report_is_written_to_the_database_and_mlflow(
    loaded, test_settings, monitoring_config, monkeypatch
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    score_database(test_settings, monitoring_config, loaded)

    monitor_database(test_settings, monitoring_config, loaded)
    report = monitor_database(test_settings, monitoring_config, loaded)  # same day: replaced

    assert all(cohort["mature"] for cohort in report["cohorts"])
    with loaded.connect() as connection:
        stored = connection.execute(
            text(f"SELECT count(*), bool_and(mature) FROM {SCHEMA}.monitoring_report")
        ).one()
    assert tuple(stored) == (len(report["cohorts"]), True)

    import mlflow

    mlflow.set_tracking_uri(monitoring_config.training.mlflow.tracking_uri)
    run = mlflow.get_run(report["mlflow_run_id"])
    assert run.data.tags["stage"] == "monitoring"
    logged = mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/monitoring_report.json")
    assert logged == {key: value for key, value in report.items() if key != "mlflow_run_id"}


def test_injected_drift_triggers_an_alert(
    loaded, test_settings, monitoring_config, monkeypatch
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    # Every customer the model has not seen now has the lowest possible credit score.
    with loaded.begin() as connection:
        connection.execute(
            text(
                f"""
                UPDATE {SCHEMA}.customer_profile SET credit_score = 300
                WHERE customer_id IN (
                    SELECT application_id FROM {SCHEMA}.data_split_assignment
                    WHERE partition = 'test')
                """
            )
        )
    score_database(test_settings, monitoring_config, loaded)

    report = monitor_database(test_settings, monitoring_config, loaded)

    for cohort in report["cohorts"]:
        assert cohort["psi"]["credit_score"] >= monitoring_config.data.drift.critical_psi
        assert any("drift on credit_score" in alert for alert in cohort["alerts"])
