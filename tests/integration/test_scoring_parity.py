"""Scoring from the database (S6): same score as from the CSV, unseen rows only;
and the SHAP explanation stored for each prediction (S7)."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import text

from bnpl_credit_risk.data_platform.db import SCHEMA
from bnpl_credit_risk.data_platform.explanations import explain_database
from bnpl_credit_risk.data_platform.ingestion import load_database
from bnpl_credit_risk.data_platform.scoring import score_database
from bnpl_credit_risk.exceptions import InferenceError
from bnpl_credit_risk.inference.batch import BatchPredictor
from bnpl_credit_risk.models.persistence import ArtifactBundle


def _publish(fitted_model, test_settings, test_config) -> None:
    """Publish an approved model `v1` as notebook 06 does; its split.json comes from
    the `split` fixture (150 train, 50 test)."""
    ArtifactBundle(
        pipeline=fitted_model,
        metadata={"approved_for_inference": True, "algorithm": "XGBoost"},
        metrics={},
        threshold={
            "threshold": 0.5,
            "risk_bands": [band.model_dump() for band in test_config.training.risk_bands],
        },
        feature_schema={"input_features": fitted_model.feature_names},
        version="v1",
    ).save(test_settings.resolve(test_settings.artifacts_dir) / "models")


@pytest.fixture
def loaded(engine, fitted_model, test_settings, config, split):
    _publish(fitted_model, test_settings, config)
    load_database(test_settings, config, engine)
    return engine


def _predictions(engine) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(
            text(
                f"SELECT application_id, model_version, pd, decision, threshold "
                f"FROM {SCHEMA}.prediction ORDER BY application_id"
            ),
            connection,
        )


def test_scores_only_applications_the_model_never_saw(loaded, test_settings, config, split):
    report = score_database(test_settings, config, loaded)

    stored = _predictions(loaded)
    assert report["scored"] == len(stored) == len(split["test_ids"])
    assert set(stored["application_id"]) == set(split["test_ids"])
    assert (stored["model_version"] == "v1").all()
    assert (stored["threshold"] == 0.5).all()
    assert (
        stored["decision"] == stored["pd"].ge(0.5).map({True: "reject", False: "approve"})
    ).all()


def test_same_score_from_the_database_and_from_the_csv(
    loaded, test_settings, config, split, sample_df
):
    score_database(test_settings, config, loaded)
    stored = _predictions(loaded).set_index("application_id")["pd"]

    batch = BatchPredictor(config, test_settings)
    test_side = sample_df[sample_df["user_id"].isin(split["test_ids"])]
    from_csv, _ = batch.score_frame(test_side, batch.load_predictor("v1"))
    # The model returns float32; the database stores the same value as float64.
    from_csv = from_csv.set_index("user_id")["default_probability"].astype("float64")

    pd.testing.assert_series_equal(
        stored.sort_index(),
        from_csv.sort_index(),
        check_names=False,
        check_index_type=False,
        check_exact=True,
    )


def test_scoring_twice_adds_nothing(loaded, test_settings, config):
    score_database(test_settings, config, loaded)
    report = score_database(test_settings, config, loaded)

    assert report["to_score"] == report["scored"] == 0
    assert len(_predictions(loaded)) == 50


def test_reports_calibration_on_known_outcomes(loaded, test_settings, config, sample_df, split):
    report = score_database(test_settings, config, loaded)

    calibration = report["calibration"]
    test_side = sample_df[sample_df["user_id"].isin(split["test_ids"])]
    assert calibration["matured_predictions"] == 50  # every outcome in the fixture is past
    assert calibration["observed_default_rate"] == pytest.approx(test_side["default_flag"].mean())
    assert 0 <= calibration["expected_calibration_error"] <= 1


def test_refuses_a_model_the_database_does_not_know(engine, fitted_model, test_settings, config):
    _publish(fitted_model, test_settings, config)  # no split.json, no make db-load
    with pytest.raises(InferenceError, match="not in the database"):
        score_database(test_settings, config, engine)


def test_stores_the_top_shap_contributions_of_each_prediction(loaded, test_settings, config):
    score_database(test_settings, config, loaded)
    report = explain_database(test_settings, config, loaded)
    again = explain_database(test_settings, config, loaded)

    with loaded.connect() as connection:
        ranks = pd.read_sql(
            text(f"SELECT prediction_id, rank, contribution FROM {SCHEMA}.explanation"),
            connection,
        )
    assert report["explained"] == 50 and again["explained"] == 0
    assert report["additivity_gap"] < 1e-6
    ranks_per_prediction = ranks.groupby("prediction_id")["rank"].apply(sorted)
    assert ranks_per_prediction.map(lambda r: r == [1, 2, 3, 4, 5]).all()
