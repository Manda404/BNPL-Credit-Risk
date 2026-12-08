"""Development dataset shared by every boosting trainer and the model comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from loguru import logger

from bnpl_credit_risk.data.loaders import BNPLDataLoader
from bnpl_credit_risk.features.builder import resolve_feature_columns
from bnpl_credit_risk.features.selected_features import SelectedFeatures
from bnpl_credit_risk.settings import ProjectConfig, Settings


@dataclass
class BenchmarkDataset:
    frame: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    excluded_engineered_features: list[str]
    source_path: Path | None = None
    excluded_features: dict[str, str] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        return [*self.numeric_features, *self.categorical_features]


def development_features_path(settings: Settings, config: ProjectConfig) -> Path:
    directory = settings.resolve(config.features.feature_output.directory)
    return directory / config.features.feature_output.train_filename


def load_development_features(settings: Settings, config: ProjectConfig) -> pd.DataFrame:
    path = development_features_path(settings, config)
    if not path.exists():
        raise FileNotFoundError(f"Missing development features: {path}. Run notebook 03 first.")
    return BNPLDataLoader(settings, config.data).load_raw(path)


def prepare_boosting_dataset(
    df: pd.DataFrame,
    config: ProjectConfig,
    source_path: Path | None = None,
    features: SelectedFeatures | None = None,
) -> BenchmarkDataset:
    """Select the model columns and the target.

    With `features` (the YAML written by notebook 04), exactly those columns are
    used. Without it, the configured application-time baseline is used, i.e. the
    scope's candidates minus engineered features.
    """
    target = config.data.target_column
    if target not in df:
        raise KeyError(f"Development dataset is missing target column: {target}")

    configured_numeric, configured_categorical = resolve_feature_columns(
        config.features, config.model.risk_scope
    )
    engineered = set(config.features.engineered_features)
    if features is None:
        numeric = [name for name in configured_numeric if name not in engineered]
        categorical = [name for name in configured_categorical if name not in engineered]
        excluded = {
            name: "Engineered feature"
            for name in [*configured_numeric, *configured_categorical]
            if name in engineered
        }
    else:
        numeric = list(features.numeric_features)
        categorical = list(features.categorical_features)
        excluded = {
            name: features.excluded.get(name, "Not selected in notebook 04")
            for name in [*configured_numeric, *configured_categorical]
            if name not in numeric and name not in categorical
        }
    feature_names = [*numeric, *categorical]
    missing = [name for name in feature_names if name not in df]
    if missing:
        raise KeyError(f"Development dataset is missing model features: {missing}")

    log = logger.bind(pipeline="models.boosting_data")
    log.info(
        "Model dataset rows={} target={} target_rate={:.4f} numeric={} categorical={} "
        "source={}",
        len(df),
        target,
        float(df[target].mean()),
        numeric,
        categorical,
        "selected_features.yaml" if features is not None else "configured baseline",
    )
    return BenchmarkDataset(
        frame=df.copy(),
        X=df.loc[:, feature_names].reset_index(drop=True),
        y=df[target].astype(int).reset_index(drop=True),
        numeric_features=numeric,
        categorical_features=categorical,
        excluded_engineered_features=sorted(engineered.intersection(df.columns)),
        source_path=source_path,
        excluded_features=excluded,
    )
