"""Store the SHAP explanation of every prediction of the approved model (sprint S7).

For each prediction without one, the `TOP_FEATURES` strongest SHAP contributions
go to `explanation` (method `shap`). Before writing, the contributions are checked
against the stored PD: base value + contributions must give back the model's
score. Run with `make db-explain`.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import Engine, insert, text

from bnpl_credit_risk.data.cleaning import BNPLDataCleaner
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import Explanation
from bnpl_credit_risk.exceptions import InferenceError
from bnpl_credit_risk.explain.shap_explainer import local_contributions
from bnpl_credit_risk.inference.batch import BatchPredictor
from bnpl_credit_risk.settings import ProjectConfig, Settings

METHOD = "shap"
TOP_FEATURES = 5
ADDITIVITY_TOLERANCE = 1e-6

UNEXPLAINED = f"""
SELECT p.prediction_id, p.pd, f.*
FROM {SCHEMA}.prediction p
JOIN {SCHEMA}.v_application_features f USING (application_id)
WHERE p.model_version = :model_version
  AND NOT EXISTS (
        SELECT 1 FROM {SCHEMA}.explanation e
        WHERE e.prediction_id = p.prediction_id AND e.method = :method)
ORDER BY p.prediction_id
"""


def explain_database(
    settings: Settings,
    config: ProjectConfig,
    engine: Engine | None = None,
    model_version: str = "latest",
) -> dict[str, Any]:
    """Write the top SHAP contributions of every unexplained prediction of the model."""
    engine = engine or create_db_engine()
    predictor = BatchPredictor(config, settings).load_predictor(model_version)
    model = predictor.bundle.pipeline
    version = predictor.bundle.version

    with engine.begin() as connection:
        rows = pd.read_sql(
            text(UNEXPLAINED), connection, params={"model_version": version, "method": METHOD}
        )
        report: dict[str, Any] = {"model_version": version, "explained": 0}
        if rows.empty:
            return report

        features = BNPLDataCleaner(config.data).clean(rows).set_index("prediction_id")
        contributions = local_contributions(model, features)
        scores = contributions.groupby("row").agg(
            total=("contribution", "sum"), base=("base_value", "first")
        )
        log_odds = (scores["total"] + scores["base"]).to_numpy(dtype=float)
        stored_pd = features["pd"].reindex(scores.index).to_numpy(dtype=float)
        gap = float(np.abs(1 / (1 + np.exp(-log_odds)) - stored_pd).max())
        if gap > ADDITIVITY_TOLERANCE:
            raise InferenceError(
                f"SHAP contributions do not give back the stored PD (gap {gap:.2e}): the "
                f"predictions were not made by model {version} on these features"
            )

        top = contributions[contributions["rank"] <= TOP_FEATURES]
        connection.execute(
            insert(Explanation),
            [
                {
                    "prediction_id": int(prediction_id),
                    "method": METHOD,
                    "rank": int(rank),
                    "feature": feature,
                    "feature_value": str(value),
                    "contribution": float(contribution),
                }
                for prediction_id, rank, feature, value, contribution in zip(
                    top["row"],
                    top["rank"],
                    top["feature"],
                    top["feature_value"],
                    top["contribution"],
                    strict=True,
                )
            ],
        )
        report.update(explained=int(top["row"].nunique()), additivity_gap=gap)

    logger.bind(pipeline="data_platform.explanations").info(
        "Explained {} prediction(s) of model {}", report["explained"], version
    )
    return report


if __name__ == "__main__":
    from bnpl_credit_risk.logging import configure_logging
    from bnpl_credit_risk.settings import get_settings, load_config

    project_settings, project_config = get_settings(), load_config()
    configure_logging(project_settings, project_config.logging)
    print(json.dumps(explain_database(project_settings, project_config), indent=2))
