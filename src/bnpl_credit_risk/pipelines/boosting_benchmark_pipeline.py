"""One-call shortcut: train every configured boosting model, then compare them.

Notebook 05 drives each model through its own trainer; this pipeline runs the
same trainers in sequence for scripts, the CLI and notebook 06's loaders.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bnpl_credit_risk.features.selected_features import (
    SelectedFeatures,
    load_selected_features,
)
from bnpl_credit_risk.models.base_trainer import BaseBoostingTrainer, TrainedBoostingModel
from bnpl_credit_risk.models.boosting import BoostingBenchmarkResult
from bnpl_credit_risk.models.boosting_data import (
    BenchmarkDataset,
    load_development_features,
    prepare_boosting_dataset,
)
from bnpl_credit_risk.models.catboost_model import CatBoostTrainer
from bnpl_credit_risk.models.comparison import ModelComparison
from bnpl_credit_risk.models.lightgbm_model import LightGBMTrainer
from bnpl_credit_risk.models.xgboost_model import XGBoostTrainer
from bnpl_credit_risk.settings import ProjectConfig, Settings

__all__ = ["BOOSTING_TRAINERS", "BenchmarkDataset", "BoostingBenchmarkPipeline"]

BOOSTING_TRAINERS: dict[str, type[BaseBoostingTrainer]] = {
    trainer.model_name: trainer for trainer in (XGBoostTrainer, LightGBMTrainer, CatBoostTrainer)
}


class BoostingBenchmarkPipeline:
    """Train the models listed in `model.benchmark.models` and keep the winner."""

    def __init__(self, *, settings: Settings, config: ProjectConfig) -> None:
        self.settings = settings
        self.config = config
        self.comparison = ModelComparison(settings=settings, config=config)
        self.trained_models: dict[str, TrainedBoostingModel] = {}

    @property
    def last_mlflow_run_id(self) -> str | None:
        return self.comparison.last_mlflow_run_id

    def load_development(self) -> pd.DataFrame:
        return load_development_features(self.settings, self.config)

    def selected_features(self) -> SelectedFeatures:
        return load_selected_features(self.settings, self.config)

    def prepare(self, df: pd.DataFrame) -> BenchmarkDataset:
        return prepare_boosting_dataset(df, self.config, features=self.selected_features())

    def trainer(self, model_name: str) -> BaseBoostingTrainer:
        if model_name not in BOOSTING_TRAINERS:
            raise ValueError(
                f"Unknown boosting model: {model_name}. Available: {list(BOOSTING_TRAINERS)}"
            )
        return BOOSTING_TRAINERS[model_name](
            settings=self.settings, config=self.config, features=self.selected_features()
        )

    def run(self, df: pd.DataFrame) -> BoostingBenchmarkResult:
        self.trained_models = {
            name: self.trainer(name).run(df) for name in self.config.model.benchmark.models
        }
        return self.comparison.run(list(self.trained_models.values()))

    def save(self, result: BoostingBenchmarkResult) -> Path:
        return self.comparison.save(result)

    def load(self, version: str = "latest") -> BoostingBenchmarkResult:
        return self.comparison.load(version)
