"""LightGBM trainer: pandas categorical columns with callback early stopping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import log_loss

from bnpl_credit_risk.models.base_trainer import BaseBoostingTrainer, FoldFit


class LightGBMTrainer(BaseBoostingTrainer):
    model_name = "LightGBM"

    def default_params(self) -> dict[str, Any]:
        return dict(self.config.model.benchmark.lightgbm_params)

    def build_estimator(self, final_iterations: int | None = None) -> LGBMClassifier:
        params = {**self.params, "random_state": self.random_seed}
        if final_iterations is not None:
            params["n_estimators"] = final_iterations
        return LGBMClassifier(**params)

    def fit_fold(
        self,
        model: LGBMClassifier,
        train_input: pd.DataFrame,
        y_train: pd.Series,
        validation_input: pd.DataFrame,
        y_validation: pd.Series,
        categorical_features: list[str],
    ) -> FoldFit:
        model.fit(
            train_input,
            y_train,
            eval_X=validation_input,
            eval_y=y_validation,
            eval_names=["validation"],
            callbacks=[
                log_evaluation(period=0),
                early_stopping(self.early_stopping_rounds, verbose=False),
            ],
        )
        best_iteration = max(1, model.best_iteration_)
        validation = model.evals_result_["validation"]
        metric_name = next(iter(validation))
        # LightGBM only records the eval set, so the train curve is rebuilt per iteration.
        train_curve = [
            log_loss(
                y_train,
                np.asarray(model.predict_proba(train_input, num_iteration=iteration))[:, 1],
                labels=[0, 1],
            )
            for iteration in range(1, best_iteration + 1)
        ]
        raw = {
            "train": {metric_name: train_curve},
            "validation": {metric_name: validation[metric_name][:best_iteration]},
        }
        return FoldFit(
            history=self.history(raw, "train", "validation"), best_iteration=best_iteration
        )

    def fit_final(
        self,
        model: LGBMClassifier,
        train_input: pd.DataFrame,
        y: pd.Series,
        categorical_features: list[str],
    ) -> None:
        model.fit(train_input, y, callbacks=[log_evaluation(period=0)])
