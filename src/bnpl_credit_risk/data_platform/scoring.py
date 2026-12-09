"""Score the database's applications with the approved model (sprint S6).

Reads the raw columns from `v_application_features` and scores them through the
same path as the batch CSV scoring (`BatchPredictor.score_frame`): no feature is
recomputed in SQL. Only applications the model never saw are scored: never the
training side of its split (the database refuses those anyway), and never twice
by the same model version. Run with `make db-score`.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from loguru import logger
from sqlalchemy import Engine, insert, select, text

from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import ModelVersion, Prediction
from bnpl_credit_risk.evaluation.diagnostics import calibration_table, expected_calibration_error
from bnpl_credit_risk.exceptions import InferenceError
from bnpl_credit_risk.inference.batch import BatchPredictor
from bnpl_credit_risk.settings import ProjectConfig, Settings

UNSCORED_APPLICATIONS = f"""
SELECT f.*
FROM {SCHEMA}.v_application_features f
WHERE NOT EXISTS (
        SELECT 1 FROM {SCHEMA}.data_split_assignment a
        WHERE a.split_id = :split_id AND a.application_id = f.application_id
          AND a.partition = 'train')
  AND NOT EXISTS (
        SELECT 1 FROM {SCHEMA}.prediction p
        WHERE p.application_id = f.application_id AND p.model_version = :model_version)
ORDER BY f.application_id
"""

MATURED = f"""
SELECT pd, default_flag FROM {SCHEMA}.v_matured_predictions WHERE model_version = :model_version
"""


def score_database(
    settings: Settings,
    config: ProjectConfig,
    engine: Engine | None = None,
    model_version: str = "latest",
) -> dict[str, Any]:
    """Score every unseen, not yet scored application; report the model's calibration
    on the predictions whose outcome is known."""
    log = logger.bind(pipeline="data_platform.scoring")
    engine = engine or create_db_engine()
    batch = BatchPredictor(config, settings)
    predictor = batch.load_predictor(model_version)
    version = predictor.bundle.version
    threshold = float(predictor.bundle.threshold["threshold"])

    with engine.begin() as connection:
        split_id = connection.execute(
            select(ModelVersion.split_id).where(ModelVersion.model_version == version)
        ).scalar_one_or_none()
        if split_id is None:
            raise InferenceError(
                f"Model {version} is not in the database, so the platform cannot know which "
                "applications it saw in training. Republish it with notebooks 05-06 (it then "
                "has a split.json) and run make db-load."
            )
        applications = pd.read_sql(
            text(UNSCORED_APPLICATIONS),
            connection,
            params={"split_id": split_id, "model_version": version},
        )
        report: dict[str, Any] = {
            "model_version": version,
            "split_id": split_id,
            "threshold": threshold,
            "to_score": len(applications),
            "scored": 0,
            "rejected_ids": [],
        }
        if len(applications):
            features = applications.drop(columns=["application_id", "customer_id"])
            predictions, rejected = batch.score_frame(features, predictor)
            id_column = config.data.id_column
            report["rejected_ids"] = sorted(int(i) for i in rejected[id_column])
            if len(predictions):
                connection.execute(
                    insert(Prediction),
                    [
                        {
                            "application_id": int(row[id_column]),
                            "model_version": version,
                            "pd": float(row["default_probability"]),
                            "decision": "reject" if row["predicted_default"] else "approve",
                            "threshold": threshold,
                        }
                        for _, row in predictions.iterrows()
                    ],
                )
                report["scored"] = len(predictions)

        matured = pd.read_sql(text(MATURED), connection, params={"model_version": version})

    table = calibration_table(
        matured["default_flag"].astype(int).to_numpy(), matured["pd"].to_numpy()
    )
    report["calibration"] = {
        "matured_predictions": len(matured),
        "expected_calibration_error": round(expected_calibration_error(table), 4),
        "average_pd": round(float(matured["pd"].mean()), 4) if len(matured) else None,
        "observed_default_rate": (
            round(float(matured["default_flag"].mean()), 4) if len(matured) else None
        ),
    }
    log.info(
        "Scored {} application(s) with model {} (rejected {}), calibration {}",
        report["scored"],
        version,
        len(report["rejected_ids"]),
        report["calibration"],
    )
    return report


if __name__ == "__main__":
    from bnpl_credit_risk.logging import configure_logging
    from bnpl_credit_risk.settings import get_settings, load_config

    project_settings, project_config = get_settings(), load_config()
    configure_logging(project_settings, project_config.logging)
    print(json.dumps(score_database(project_settings, project_config), indent=2))
