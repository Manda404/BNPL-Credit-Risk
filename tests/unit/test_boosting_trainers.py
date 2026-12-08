from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.features.builder import resolve_feature_columns
from bnpl_credit_risk.features.selected_features import SelectedFeatures
from bnpl_credit_risk.models.catboost_model import CatBoostTrainer
from bnpl_credit_risk.models.comparison import ModelComparison
from bnpl_credit_risk.models.lightgbm_model import LightGBMTrainer
from bnpl_credit_risk.models.xgboost_model import XGBoostTrainer
from bnpl_credit_risk.pipelines.boosting_benchmark_pipeline import BoostingBenchmarkPipeline

FAST_PARAMS = {
    XGBoostTrainer: {"n_estimators": 20},
    LightGBMTrainer: {"n_estimators": 20},
    CatBoostTrainer: {"iterations": 20},
}


@pytest.fixture
def test_config(test_config, tmp_path):
    """Point the selected-features file at tmp_path, never at configs/."""
    features = test_config.features.model_copy(
        update={"selected_features_file": str(tmp_path / "selected_features.yaml")}
    )
    return test_config.model_copy(update={"features": features})


@pytest.fixture
def selected(test_config) -> SelectedFeatures:
    numeric, categorical = resolve_feature_columns(
        test_config.features, test_config.model.risk_scope
    )
    return SelectedFeatures(
        numeric_features=tuple(numeric[:3]),
        categorical_features=tuple(categorical[:1]),
        target_column=test_config.data.target_column,
        risk_scope=test_config.model.risk_scope,
    )


@pytest.fixture
def development_df(test_config) -> pd.DataFrame:
    """Synthetic development rows carrying every baseline model feature."""
    rng = np.random.default_rng(0)
    numeric, categorical = resolve_feature_columns(
        test_config.features, test_config.model.risk_scope
    )
    n_rows = 240
    frame = pd.DataFrame({name: rng.normal(size=n_rows) for name in numeric})
    for name in categorical:
        frame[name] = rng.choice(["A", "B", "C"], size=n_rows)
    signal = frame[numeric[0]] + rng.normal(scale=0.5, size=n_rows)
    frame[test_config.data.target_column] = (signal > signal.median()).astype(int)
    return frame


@pytest.mark.parametrize("trainer_class", list(FAST_PARAMS))
def test_each_trainer_runs_on_its_own(
    trainer_class, test_settings, test_config, development_df, selected
):
    trainer = trainer_class(
        settings=test_settings,
        config=test_config,
        params=FAST_PARAMS[trainer_class],
        features=selected,
    )

    trained = trainer.run(development_df)

    assert trained.model_name == trainer_class.model_name
    assert trained.model.feature_names == selected.feature_names
    assert len(trained.fold_metrics) == test_config.model.cross_validation.n_splits
    assert not np.isnan(trained.oof_probability).any()
    probability = trained.model.predict_default_probability(development_df)
    assert probability.shape == (len(development_df),)
    assert ((probability >= 0) & (probability <= 1)).all()


def test_params_override_config_defaults(test_settings, test_config, selected):
    trainer = CatBoostTrainer(
        settings=test_settings, config=test_config, params={"depth": 4}, features=selected
    )

    assert trainer.params["depth"] == 4
    assert (
        trainer.params["learning_rate"]
        == (test_config.model.benchmark.catboost_params["learning_rate"])
    )


def test_comparison_ranks_separately_trained_models(
    test_settings, test_config, development_df, selected
):
    trained = [
        cls(settings=test_settings, config=test_config, params=params, features=selected).run(
            development_df
        )
        for cls, params in FAST_PARAMS.items()
    ]

    comparison = ModelComparison(settings=test_settings, config=test_config)
    result = comparison.run(trained)

    metric = f"{test_config.model.benchmark.selection_metric} mean"
    assert result.best_model_name == result.comparison[metric].idxmax()
    assert result.selected_model.model_name == result.best_model_name
    assert comparison.load(comparison.save(result).name).best_model_name == result.best_model_name


def test_comparison_rejects_models_trained_on_different_rows(
    test_settings, test_config, development_df, selected
):
    full = XGBoostTrainer(
        settings=test_settings,
        config=test_config,
        params=FAST_PARAMS[XGBoostTrainer],
        features=selected,
    ).run(development_df)
    subset = LightGBMTrainer(
        settings=test_settings,
        config=test_config,
        params=FAST_PARAMS[LightGBMTrainer],
        features=selected,
    ).run(development_df.iloc[:200])

    with pytest.raises(ValueError, match="different rows"):
        ModelComparison(settings=test_settings, config=test_config).run([full, subset])


def test_pipeline_rejects_unknown_model(test_settings, test_config):
    pipeline = BoostingBenchmarkPipeline(settings=test_settings, config=test_config)

    with pytest.raises(ValueError, match="Unknown boosting model"):
        pipeline.trainer("RandomForest")


def test_trainer_reads_selected_features_yaml_by_default(test_settings, test_config, selected):
    from bnpl_credit_risk.features.selected_features import save_selected_features

    save_selected_features(selected, test_settings, test_config)

    trainer = XGBoostTrainer(settings=test_settings, config=test_config)

    assert trainer.features.feature_names == selected.feature_names


def test_trainer_requires_selected_features_yaml(test_settings, test_config):
    with pytest.raises(FileNotFoundError, match="Run notebook 04"):
        XGBoostTrainer(settings=test_settings, config=test_config)
