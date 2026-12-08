from __future__ import annotations

from bnpl_credit_risk.settings import project_root


def test_mlflow_store_lives_inside_the_project(project_config, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mlflow = project_config.training.mlflow

    assert mlflow.path == project_root() / "mlruns"
    assert mlflow.tracking_uri == f"sqlite:///{project_root() / 'mlruns' / 'mlflow.db'}"
    assert mlflow.artifact_uri == (project_root() / "mlruns" / "artifacts").as_uri()


def test_mlflow_tracking_uri_env_opts_into_a_central_server(project_config, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")
    mlflow = project_config.training.mlflow

    assert mlflow.tracking_uri == "databricks"
    assert mlflow.artifact_uri is None
