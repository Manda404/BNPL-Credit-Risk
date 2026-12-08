"""XGBoost trainer: pandas categorical columns with the histogram tree method."""

from __future__ import annotations

from typing import Any

import pandas as pd
from xgboost import XGBClassifier

from bnpl_credit_risk.models.base_trainer import BaseBoostingTrainer, FoldFit


class XGBoostTrainer(BaseBoostingTrainer):
    model_name = "XGBoost"

    def default_params(self) -> dict[str, Any]:
        return dict(self.config.model.xgboost_params)

    def build_estimator(self, final_iterations: int | None = None) -> XGBClassifier:
        params = {**self.params, "enable_categorical": True, "tree_method": "hist"}
        if final_iterations is None:
            params["early_stopping_rounds"] = self.early_stopping_rounds
        else:
            params["n_estimators"] = final_iterations
            params.pop("early_stopping_rounds", None)
        return XGBClassifier(**params)

    def fit_fold(
        self,
        model: XGBClassifier,
        train_input: pd.DataFrame,
        y_train: pd.Series,
        validation_input: pd.DataFrame,
        y_validation: pd.Series,
        categorical_features: list[str],
    ) -> FoldFit:
        model.fit(
            train_input,
            y_train,
            eval_set=[(train_input, y_train), (validation_input, y_validation)],
            verbose=False,
        )
        return FoldFit(
            history=self.history(model.evals_result(), "validation_0", "validation_1"),
            best_iteration=max(1, model.best_iteration + 1),
        )

    def fit_final(
        self,
        model: XGBClassifier,
        train_input: pd.DataFrame,
        y: pd.Series,
        categorical_features: list[str],
    ) -> None:
        model.fit(train_input, y, verbose=False)
