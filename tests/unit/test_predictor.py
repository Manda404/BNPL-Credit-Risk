from __future__ import annotations

from bnpl_credit_risk.inference.predictor import Predictor
from bnpl_credit_risk.models.persistence import ArtifactBundle


def test_predictor_score_output_schema(sample_df, project_config, fitted_model):
    bundle = ArtifactBundle(
        pipeline=fitted_model,
        metadata={},
        metrics={},
        threshold={
            "threshold": 0.3,
            "policy": "fixed",
            "risk_bands": [
                {"name": "Low Risk", "max_probability": 0.25},
                {"name": "Medium Risk", "max_probability": 0.5},
                {"name": "High Risk", "max_probability": 0.75},
                {"name": "Very High Risk", "max_probability": 1.01},
            ],
        },
        feature_schema={},
        version="test-version",
    )
    predictor = Predictor(bundle)
    scored = predictor.score(sample_df.drop(columns=[project_config.data.target_column]), "user_id")

    expected_columns = {
        "user_id",
        "default_probability",
        "predicted_default",
        "decision_threshold",
        "risk_band",
        "model_version",
        "scoring_timestamp",
    }
    assert set(scored.columns) == expected_columns
    assert len(scored) == len(sample_df)
    assert scored["default_probability"].between(0, 1).all()
    assert set(scored["predicted_default"].unique()) <= {0, 1}
    assert (scored["model_version"] == "test-version").all()
    assert (scored["decision_threshold"] == 0.3).all()
