"""Rank models trained separately and keep the winner for notebook 06.

comparison = ModelComparison(settings=settings, config=config)
benchmark_result = comparison.run([catboost, xgboost, lightgbm])
comparison.save(benchmark_result)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from loguru import logger

from bnpl_credit_risk.models.base_trainer import TrainedBoostingModel
from bnpl_credit_risk.models.benchmark_persistence import BoostingBenchmarkStore
from bnpl_credit_risk.models.boosting import BoostingBenchmarkResult, compare_model_results
from bnpl_credit_risk.settings import ProjectConfig, Settings
from bnpl_credit_risk.tracking.mlflow_tracker import MLflowTracker


class ModelComparison:
    """Compare already-trained models on their out-of-fold metrics."""

    def __init__(self, *, settings: Settings, config: ProjectConfig) -> None:
        self.settings = settings
        self.config = config
        self.selection_metric = config.model.benchmark.selection_metric
        self.store = BoostingBenchmarkStore(
            settings.resolve(settings.artifacts_dir) / config.model.benchmark.artifact_subdirectory
        )
        self.tracker = MLflowTracker(config)
        self.tracker.ensure_available()
        self.last_mlflow_run_id: str | None = None

    def run(self, trained_models: Sequence[TrainedBoostingModel]) -> BoostingBenchmarkResult:
        self._check_comparable(trained_models)
        reference = trained_models[0].dataset
        by_name = {trained.model_name: trained for trained in trained_models}
        results = {name: trained.result for name, trained in by_name.items()}
        comparison = compare_model_results(results, self.selection_metric)
        best_model_name = str(comparison.index[0])
        benchmark_result = BoostingBenchmarkResult(
            models=results,
            comparison=comparison,
            best_model_name=best_model_name,
            selected_model=by_name[best_model_name].model,
            feature_names=reference.feature_names,
            numeric_features=reference.numeric_features,
            categorical_features=reference.categorical_features,
        )
        logger.bind(pipeline="models.comparison").info(
            "Selected boosting model={} metric={} score={:.4f}",
            best_model_name,
            self.selection_metric,
            comparison.loc[best_model_name, f"{self.selection_metric} mean"],
        )

        logger.bind(pipeline="models.comparison").info(
            "Ranking\n{}",
            comparison[[f"{self.selection_metric} mean", "PR-AUC mean", "MCC mean"]].round(4),
        )
        session = self.tracker.benchmark_session(reference.frame, reference.source_path)
        if session is not None:
            with session:
                for trained in trained_models:
                    if trained.mlflow_run_id:
                        session.mlflow.set_tag(
                            f"training_run_{trained.model_name}", trained.mlflow_run_id
                        )
                session.complete(benchmark_result)
            self.last_mlflow_run_id = session.run_id
        return benchmark_result

    def save(self, result: BoostingBenchmarkResult) -> Path:
        artifact_dir = self.store.save(result)
        self.tracker.attach_benchmark_artifacts(self.last_mlflow_run_id, artifact_dir)
        logger.bind(pipeline="models.comparison").info(
            "Saved benchmark path={} winner={} mlflow_run_id={}",
            artifact_dir,
            result.best_model_name,
            self.last_mlflow_run_id,
        )
        return artifact_dir

    def load(self, version: str = "latest") -> BoostingBenchmarkResult:
        return self.store.load(version)

    @staticmethod
    def _check_comparable(trained_models: Sequence[TrainedBoostingModel]) -> None:
        """A ranking is only fair on the same rows, labels and features."""
        if not trained_models:
            raise ValueError("ModelComparison.run needs at least one trained model")
        names = [trained.model_name for trained in trained_models]
        if len(set(names)) != len(names):
            raise ValueError(f"Each model can be compared only once: {names}")
        reference = trained_models[0].dataset
        for trained in trained_models[1:]:
            if trained.dataset.feature_names != reference.feature_names:
                raise ValueError(
                    f"{trained.model_name} was trained on different features than {names[0]}"
                )
            if not np.array_equal(trained.dataset.y.to_numpy(), reference.y.to_numpy()):
                raise ValueError(
                    f"{trained.model_name} was trained on different rows than {names[0]}"
                )
