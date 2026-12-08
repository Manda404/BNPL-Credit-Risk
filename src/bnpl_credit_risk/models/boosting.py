"""Shared boosting building blocks: metrics, category adapter and result types.

Each model has its own trainer (catboost_model, xgboost_model, lightgbm_model)
built on base_trainer; comparison.py ranks their results. The result
dataclasses stay here so benchmarks saved with joblib keep loading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import DMatrix

METRIC_NAMES = (
    "ROC-AUC",
    "PR-AUC",
    "Precision",
    "Recall",
    "F1 score",
    "MCC",
    "Brier score",
    "Log loss",
)


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return the common comparison metrics used for every boosting model."""
    prediction = (probability >= threshold).astype(int)
    return {
        "ROC-AUC": float(roc_auc_score(y_true, probability)),
        "PR-AUC": float(average_precision_score(y_true, probability)),
        "Precision": float(precision_score(y_true, prediction, zero_division=0)),
        "Recall": float(recall_score(y_true, prediction, zero_division=0)),
        "F1 score": float(f1_score(y_true, prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, prediction)),
        "Brier score": float(brier_score_loss(y_true, probability)),
        "Log loss": float(log_loss(y_true, probability, labels=[0, 1])),
    }


@dataclass
class CategoricalFrameAdapter:
    """Persist the categories learned from one training partition only."""

    categorical_features: list[str]
    categories: dict[str, list[str]]

    @classmethod
    def fit(cls, frame: pd.DataFrame, categorical_features: list[str]) -> CategoricalFrameAdapter:
        categories = {
            column: frame[column].astype("string").dropna().unique().tolist()
            for column in categorical_features
        }
        return cls(list(categorical_features), categories)

    def transform_native(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Prepare pandas categorical columns for XGBoost and LightGBM."""
        prepared = frame.copy()
        for column in self.categorical_features:
            prepared[column] = pd.Categorical(
                prepared[column].astype("string"),
                categories=self.categories[column],
            )
        return prepared

    def transform_catboost(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Prepare explicit strings for CatBoost's native category handling."""
        prepared = frame.copy()
        for column in self.categorical_features:
            prepared[column] = prepared[column].astype("string").fillna("__MISSING__").astype(str)
        return prepared

    def transform(self, frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
        if model_name == "CatBoost":
            return self.transform_catboost(frame)
        return self.transform_native(frame)


@dataclass
class LearningHistory:
    train: list[float]
    validation: list[float]
    metric_name: str


@dataclass
class BoostingModelResult:
    model_name: str
    oof_probability: np.ndarray
    fold_metrics: pd.DataFrame
    histories: list[LearningHistory]
    best_iterations: list[int]

    @property
    def median_best_iteration(self) -> int:
        return max(1, int(np.median(self.best_iterations)))


@dataclass
class ShapExplanation:
    values: pd.DataFrame
    base_values: np.ndarray
    features: pd.DataFrame


@dataclass
class FittedBoostingModel:
    """Selected fitted estimator together with its category vocabulary."""

    model_name: str
    estimator: Any
    adapter: CategoricalFrameAdapter
    feature_names: list[str]

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.adapter.transform(frame.loc[:, self.feature_names], self.model_name)

    def predict_default_probability(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the one-dimensional probability of default."""
        return np.asarray(self.estimator.predict_proba(self.prepare(frame))[:, 1])

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Expose the sklearn two-column contract required by ``Predictor``."""
        default_probability = self.predict_default_probability(frame)
        return np.column_stack((1 - default_probability, default_probability))

    def feature_importances(self) -> pd.Series:
        values = np.asarray(self.estimator.feature_importances_, dtype=float)
        return pd.Series(values, index=self.feature_names, name="Importance").sort_values(
            ascending=False
        )

    def shap_values(self, frame: pd.DataFrame) -> ShapExplanation:
        """Compute native TreeSHAP contributions without an extra dependency."""
        raw_features = frame.loc[:, self.feature_names].copy()
        prepared = self.prepare(raw_features)

        if self.model_name == "XGBoost":
            matrix = DMatrix(prepared, enable_categorical=True)
            contributions = self.estimator.get_booster().predict(matrix, pred_contribs=True)
        elif self.model_name == "LightGBM":
            contributions = self.estimator.predict(prepared, pred_contrib=True)
        elif self.model_name == "CatBoost":
            pool = Pool(
                prepared,
                cat_features=self.adapter.categorical_features,
                feature_names=self.feature_names,
            )
            contributions = self.estimator.get_feature_importance(pool, type="ShapValues")
        else:  # pragma: no cover - protected by typed configuration
            raise ValueError(f"Unsupported boosting model: {self.model_name}")

        contributions = np.asarray(contributions, dtype=float)
        return ShapExplanation(
            values=pd.DataFrame(
                contributions[:, :-1],
                columns=self.feature_names,
                index=raw_features.index,
            ),
            base_values=contributions[:, -1],
            features=raw_features,
        )


@dataclass
class BoostingBenchmarkResult:
    models: dict[str, BoostingModelResult]
    comparison: pd.DataFrame
    best_model_name: str
    selected_model: FittedBoostingModel
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]

    @property
    def best_result(self) -> BoostingModelResult:
        return self.models[self.best_model_name]


def compare_model_results(
    results: dict[str, BoostingModelResult], selection_metric: str
) -> pd.DataFrame:
    """One row per model, sorted best first by the selection metric then tie-breakers."""
    rows: list[dict[str, float | int | str]] = []
    for model_name, result in results.items():
        mean = result.fold_metrics.mean()
        std = result.fold_metrics.std()
        row: dict[str, float | int | str] = {"Model": model_name}
        for metric in METRIC_NAMES:
            row[f"{metric} mean"] = float(mean[metric])
            row[f"{metric} std"] = float(std[metric])
        row["Median best iteration"] = result.median_best_iteration
        rows.append(row)
    secondary = [metric for metric in ("ROC-AUC", "PR-AUC", "MCC") if metric != selection_metric]
    return (
        pd.DataFrame(rows)
        .set_index("Model")
        .sort_values(
            [f"{selection_metric} mean", *(f"{metric} mean" for metric in secondary)],
            ascending=False,
        )
    )
