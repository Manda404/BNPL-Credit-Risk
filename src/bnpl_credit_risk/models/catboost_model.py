"""CatBoost trainer: native string categories, built-in early stopping."""

from __future__ import annotations

from typing import Any

import pandas as pd
from catboost import CatBoostClassifier

from bnpl_credit_risk.models.base_trainer import BaseBoostingTrainer, FoldFit


class CatBoostTrainer(BaseBoostingTrainer):
    model_name = "CatBoost"

    def default_params(self) -> dict[str, Any]:
        return dict(self.config.model.benchmark.catboost_params)

    def build_estimator(self, final_iterations: int | None = None) -> CatBoostClassifier:
        params = {**self.params, "random_seed": self.random_seed}
        if final_iterations is not None:
            params["iterations"] = final_iterations
        return CatBoostClassifier(**params)

    def fit_fold(
        self,
        model: CatBoostClassifier,
        train_input: pd.DataFrame,
        y_train: pd.Series,
        validation_input: pd.DataFrame,
        y_validation: pd.Series,
        categorical_features: list[str],
    ) -> FoldFit:
        model.fit(
            train_input,
            y_train,
            eval_set=(validation_input, y_validation),
            cat_features=categorical_features,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False,
        )
        return FoldFit(
            history=self.history(model.get_evals_result(), "learn", "validation"),
            best_iteration=max(1, model.get_best_iteration() + 1),
        )

    def fit_final(
        self,
        model: CatBoostClassifier,
        train_input: pd.DataFrame,
        y: pd.Series,
        categorical_features: list[str],
    ) -> None:
        model.fit(train_input, y, cat_features=categorical_features, verbose=False)
