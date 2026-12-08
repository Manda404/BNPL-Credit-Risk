"""Shared training loop for one boosting model.

A concrete trainer (CatBoost, XGBoost, LightGBM) only says how to build and fit
its estimator. This base class owns everything that must stay identical across
models so their results remain comparable: the stratified folds, per-fold
category vocabularies, metrics, out-of-fold predictions, the final refit and
the MLflow run.

    selected = load_selected_features(settings, config)   # YAML from notebook 04
    trainer = CatBoostTrainer(settings=settings, config=config, features=selected)
    trained = trainer.run(development_df)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import StratifiedKFold

from bnpl_credit_risk.features.selected_features import (
    SelectedFeatures,
    load_selected_features,
)
from bnpl_credit_risk.models.boosting import (
    BoostingModelResult,
    CategoricalFrameAdapter,
    FittedBoostingModel,
    LearningHistory,
    classification_metrics,
)
from bnpl_credit_risk.models.boosting_data import (
    BenchmarkDataset,
    development_features_path,
    load_development_features,
    prepare_boosting_dataset,
)
from bnpl_credit_risk.settings import ProjectConfig, Settings
from bnpl_credit_risk.tracking.mlflow_tracker import MLflowTracker


@dataclass
class FoldFit:
    """What a concrete trainer returns after fitting one validation fold."""

    history: LearningHistory
    best_iteration: int


@dataclass
class TrainedBoostingModel:
    """Cross-validation evidence plus the estimator refitted on all rows."""

    model_name: str
    result: BoostingModelResult
    model: FittedBoostingModel
    dataset: BenchmarkDataset
    params: dict[str, Any]
    mlflow_run_id: str | None = None

    @property
    def fold_metrics(self) -> pd.DataFrame:
        return self.result.fold_metrics

    @property
    def oof_probability(self) -> np.ndarray:
        return self.result.oof_probability

    @property
    def median_best_iteration(self) -> int:
        return self.result.median_best_iteration

    def summary(self) -> pd.DataFrame:
        """Mean and standard deviation of every fold metric."""
        return self.result.fold_metrics.agg(["mean", "std"]).T


class BaseBoostingTrainer(ABC):
    """Train, cross-validate and refit one boosting model with `.run()`."""

    model_name: ClassVar[str]

    def __init__(
        self,
        *,
        settings: Settings,
        config: ProjectConfig,
        params: dict[str, Any] | None = None,
        features: SelectedFeatures | None = None,
    ) -> None:
        self.settings = settings
        self.config = config
        # Columns chosen in notebook 04; read from its YAML when not passed in.
        self.features = features or load_selected_features(settings, config)
        self.random_seed = config.base.random_seed
        self.early_stopping_rounds = config.model.cross_validation.early_stopping_rounds
        self.params = {**self.default_params(), **(params or {})}
        self.tracker = MLflowTracker(config)
        self.tracker.ensure_available()
        self.last_mlflow_run_id: str | None = None

    # ---- what each model defines -------------------------------------------------

    @abstractmethod
    def default_params(self) -> dict[str, Any]:
        """Hyper-parameters read from configs/model.yaml."""

    @abstractmethod
    def build_estimator(self, final_iterations: int | None = None) -> Any:
        """Untrained estimator; `final_iterations` fixes the size of the final refit."""

    @abstractmethod
    def fit_fold(
        self,
        model: Any,
        train_input: pd.DataFrame,
        y_train: pd.Series,
        validation_input: pd.DataFrame,
        y_validation: pd.Series,
        categorical_features: list[str],
    ) -> FoldFit:
        """Fit with early stopping on the validation fold and return its learning curve."""

    @abstractmethod
    def fit_final(
        self,
        model: Any,
        train_input: pd.DataFrame,
        y: pd.Series,
        categorical_features: list[str],
    ) -> None:
        """Fit on every development row with the iteration count found in CV."""

    # ---- shared workflow ---------------------------------------------------------

    def load_development(self) -> pd.DataFrame:
        return load_development_features(self.settings, self.config)

    def run(self, df: pd.DataFrame | None = None) -> TrainedBoostingModel:
        """Cross-validate, refit on all rows and record one MLflow run.

        Without `df`, the development features written by notebook 03 are loaded.
        """
        source = development_features_path(self.settings, self.config)
        if df is None:
            df = self.load_development()
        dataset = prepare_boosting_dataset(
            df, self.config, source if source.exists() else None, self.features
        )

        log = logger.bind(pipeline="models.boosting")
        log.info(
            "{} training start rows={} features={} folds={} params={}",
            self.model_name,
            len(dataset.X),
            dataset.feature_names,
            self.config.model.cross_validation.n_splits,
            self.params,
        )
        started = time.perf_counter()
        session = self.tracker.training_session(
            self.model_name, dataset.frame, dataset.source_path, self.params
        )
        if session is None:
            trained = self._train(dataset)
        else:
            with session:
                trained = self._train(dataset)
                session.log_model_result(trained.result, dataset.y)
            trained.mlflow_run_id = self.last_mlflow_run_id = session.run_id
        summary = trained.fold_metrics.agg(["mean", "std"])
        log.info(
            "{} training done ROC-AUC={:.4f}±{:.4f} PR-AUC={:.4f} final_iterations={} "
            "duration={:.1f}s mlflow_run_id={}",
            self.model_name,
            summary.loc["mean", "ROC-AUC"],
            summary.loc["std", "ROC-AUC"],
            summary.loc["mean", "PR-AUC"],
            trained.median_best_iteration,
            time.perf_counter() - started,
            trained.mlflow_run_id,
        )
        return trained

    def _train(self, dataset: BenchmarkDataset) -> TrainedBoostingModel:
        result = self.cross_validate(dataset.X, dataset.y, dataset.categorical_features)
        model = self.refit(
            dataset.X, dataset.y, dataset.categorical_features, result.median_best_iteration
        )
        return TrainedBoostingModel(
            model_name=self.model_name,
            result=result,
            model=model,
            dataset=dataset,
            params=dict(self.params),
        )

    def folds(self) -> StratifiedKFold:
        """Identical for every model: same splits, same seed."""
        cv_config = self.config.model.cross_validation
        return StratifiedKFold(
            n_splits=cv_config.n_splits,
            shuffle=cv_config.shuffle,
            random_state=self.random_seed if cv_config.shuffle else None,
        )

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, categorical_features: list[str]
    ) -> BoostingModelResult:
        cv = self.folds()
        threshold = self.config.model.benchmark.comparison_threshold
        oof_probability = np.full(len(X), np.nan, dtype=float)
        fold_rows: list[dict[str, float | int]] = []
        histories: list[LearningHistory] = []
        best_iterations: list[int] = []

        for fold, (train_idx, validation_idx) in enumerate(cv.split(X, y), start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
            # Category vocabulary is learned from the training fold only.
            adapter = CategoricalFrameAdapter.fit(X_train, categorical_features)
            train_input = adapter.transform(X_train, self.model_name)
            validation_input = adapter.transform(X_validation, self.model_name)

            model = self.build_estimator()
            fit = self.fit_fold(
                model, train_input, y_train, validation_input, y_validation, categorical_features
            )
            probability = np.asarray(model.predict_proba(validation_input)[:, 1])
            oof_probability[validation_idx] = probability
            fold_rows.append(
                {"Fold": fold, **classification_metrics(y_validation, probability, threshold)}
            )
            histories.append(fit.history)
            best_iterations.append(fit.best_iteration)
            logger.bind(pipeline="models.boosting").info(
                "{} fold {}/{} ROC-AUC={:.4f} best_iteration={}",
                self.model_name,
                fold,
                cv.n_splits,
                fold_rows[-1]["ROC-AUC"],
                fit.best_iteration,
            )

        if np.isnan(oof_probability).any():
            raise RuntimeError(f"Incomplete out-of-fold predictions for {self.model_name}")
        return BoostingModelResult(
            model_name=self.model_name,
            oof_probability=oof_probability,
            fold_metrics=pd.DataFrame(fold_rows).set_index("Fold"),
            histories=histories,
            best_iterations=best_iterations,
        )

    def refit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        categorical_features: list[str],
        iterations: int,
    ) -> FittedBoostingModel:
        adapter = CategoricalFrameAdapter.fit(X, categorical_features)
        train_input = adapter.transform(X, self.model_name)
        model = self.build_estimator(final_iterations=iterations)
        self.fit_final(model, train_input, y, categorical_features)
        return FittedBoostingModel(
            model_name=self.model_name,
            estimator=model,
            adapter=adapter,
            feature_names=list(X.columns),
        )

    @staticmethod
    def history(raw: dict[str, Any], train_key: str, validation_key: str) -> LearningHistory:
        metric_name = next(iter(raw[train_key]))
        return LearningHistory(
            train=list(raw[train_key][metric_name]),
            validation=list(raw[validation_key][metric_name]),
            metric_name=metric_name,
        )
