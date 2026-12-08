from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bnpl_credit_risk.settings import Settings, load_config, project_root

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_csv_path() -> Path:
    return FIXTURES_DIR / "sample_bnpl.csv"


@pytest.fixture
def sample_df(sample_csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(sample_csv_path)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df


@pytest.fixture
def project_config():
    """Real project config (configs/*.yaml) — the fixture CSV is built to satisfy
    the same schema, so validation/feature rules apply unchanged."""
    return load_config(project_root() / "configs")


@pytest.fixture
def test_settings(tmp_path: Path, sample_csv_path: Path) -> Settings:
    """Settings pointed at an isolated tmp_path so tests never write into the
    real artifacts/ or data/ directories."""
    return Settings(
        data_raw_path=str(sample_csv_path),
        artifacts_dir=str(tmp_path / "artifacts"),
        logs_dir=str(tmp_path / "logs"),
        random_seed=42,
    )


@pytest.fixture
def test_config(project_config, tmp_path: Path):
    """project_config with pipeline-output paths redirected into tmp_path and a
    small cross_validation fold count (fixture only has 200 rows). The raw
    dataset path and artifacts dir are environment concerns, overridden via
    `test_settings` instead."""
    base = project_config.base.model_copy(
        update={
            "paths": project_config.base.paths.model_copy(
                update={
                    "data_reports": str(tmp_path / "reports"),
                    "data_processed": str(tmp_path / "processed"),
                }
            )
        }
    )
    model = project_config.model.model_copy(
        update={
            "cross_validation": project_config.model.cross_validation.model_copy(
                update={"n_splits": 3}
            )
        }
    )
    data_split = project_config.data_split.model_copy(
        update={
            "output": project_config.data_split.output.model_copy(
                update={"directory": str(tmp_path / "raw")}
            ),
            "visualization": project_config.data_split.visualization.model_copy(
                update={"path": str(tmp_path / "figures" / "target_distribution.png")}
            ),
        }
    )
    features = project_config.features.model_copy(
        update={
            "leakage_output": project_config.features.leakage_output.model_copy(
                update={"directory": str(tmp_path / "interim")}
            ),
            "feature_output": project_config.features.feature_output.model_copy(
                update={"directory": str(tmp_path / "processed")}
            ),
        }
    )
    training = project_config.training.model_copy(
        update={
            "mlflow": project_config.training.mlflow.model_copy(
                update={"enabled": False}
            )
        }
    )
    return project_config.model_copy(
        update={
            "base": base,
            "features": features,
            "model": model,
            "data_split": data_split,
            "training": training,
        }
    )


@pytest.fixture
def fitted_model(sample_df, test_settings, test_config):
    """Small boosting model trained like notebook 05, on the raw application features."""
    from bnpl_credit_risk.features.builder import resolve_feature_columns
    from bnpl_credit_risk.features.selected_features import SelectedFeatures
    from bnpl_credit_risk.models.xgboost_model import XGBoostTrainer

    engineered = set(test_config.features.engineered_features)
    numeric, categorical = resolve_feature_columns(
        test_config.features, test_config.model.risk_scope
    )
    features = SelectedFeatures(
        numeric_features=tuple(name for name in numeric if name not in engineered),
        categorical_features=tuple(name for name in categorical if name not in engineered),
        target_column=test_config.data.target_column,
        risk_scope=test_config.model.risk_scope,
    )
    trainer = XGBoostTrainer(
        settings=test_settings,
        config=test_config,
        params={"n_estimators": 10, "max_depth": 2},
        features=features,
    )
    return trainer.run(sample_df).model
