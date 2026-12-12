"""Explanations of the published boosting model (sprint S7).

Local: native TreeSHAP contributions, readable reasons, an actionable
counterfactual. Global: mean |SHAP|, SHAP interactions, permutation importance,
ICE / partial dependence, and whether the methods agree on the top features.

A SHAP value is a contribution to the model's score (log-odds), not a cause of
default: the reasons say so.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import roc_auc_score
from xgboost import DMatrix

from bnpl_credit_risk.models.boosting import FittedBoostingModel

# What a customer can change on a request. Everything else (age, country,
# income, credit score...) is never proposed as a lever.
PURCHASE_REDUCTIONS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
INSTALLMENT_OPTIONS = (3, 6, 9, 12)  # the values offered in the dataset
ACTIONABLE_LEVERS = ("purchase_amount", "bnpl_installments")
CAUTION = "These are contributions to the model's score, not causes of default."


def local_contributions(model: FittedBoostingModel, frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (application, feature), ranked by |contribution| within each application.

    Columns: row (index of `frame`), rank (1 = strongest), feature, feature_value,
    contribution (log-odds). Contributions plus `base_value` give the model's log-odds."""
    explanation = model.shap_values(frame)
    long = _long(explanation.values, "contribution").merge(
        _long(explanation.features.astype(object), "feature_value"), on=["row", "feature"]
    )
    long["base_value"] = long["row"].map(
        dict(zip(frame.index, explanation.base_values, strict=True))
    )
    long["strength"] = long["contribution"].abs()
    long = long.sort_values(["row", "strength"], ascending=[True, False])
    long["rank"] = long.groupby("row").cumcount() + 1
    return long[["row", "rank", "feature", "feature_value", "contribution", "base_value"]]


def _long(wide: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Columns row, feature, <value_name> from a frame indexed by row with one column per feature."""
    return (
        wide.rename_axis(index="row")
        .reset_index()
        .melt(id_vars="row", var_name="feature", value_name=value_name)
    )


def reason_sentences(contributions: pd.DataFrame, top: int = 4) -> list[str]:
    """Readable reasons for one application: its `top` strongest contributions, then
    the caution that they are not causes (3 to 5 sentences)."""
    sentences = []
    for _, row in contributions.nsmallest(top, "rank").iterrows():
        contribution = float(row["contribution"])
        direction = "raises" if contribution > 0 else "lowers"
        sentences.append(
            f"{row['feature']} = {_format(row['feature_value'])} {direction} the estimated risk "
            f"(contribution {contribution:+.2f})."
        )
    return [*sentences, CAUTION]


def _format(value: Any) -> str:
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def global_importance(model: FittedBoostingModel, frame: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature, strongest first."""
    values = model.shap_values(frame).values.abs().mean()
    return values.sort_values(ascending=False).rename("mean_abs_shap")


def shap_interactions(model: FittedBoostingModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP interaction| between every pair of features (CatBoost and XGBoost)."""
    prepared = model.prepare(frame)
    if model.model_name == "CatBoost":
        pool = Pool(
            prepared,
            cat_features=model.adapter.categorical_features,
            feature_names=model.feature_names,
        )
        values = model.estimator.get_feature_importance(pool, type="ShapInteractionValues")
    elif model.model_name == "XGBoost":
        matrix = DMatrix(prepared, enable_categorical=True)
        values = model.estimator.get_booster().predict(matrix, pred_interactions=True)
    else:
        raise ValueError(f"No native SHAP interaction values for {model.model_name}")
    mean = np.abs(np.asarray(values, dtype=float))[:, :-1, :-1].mean(axis=0)  # drop the bias
    return pd.DataFrame(mean, index=model.feature_names, columns=model.feature_names)


def permutation_importance(
    model: FittedBoostingModel,
    frame: pd.DataFrame,
    target: pd.Series,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Drop of ROC-AUC when one feature is shuffled, averaged over `n_repeats`."""
    rng = np.random.default_rng(seed)
    baseline = roc_auc_score(target, model.predict_default_probability(frame))
    drops = {}
    for feature in model.feature_names:
        scores = []
        for _ in range(n_repeats):
            shuffled = frame.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            scores.append(roc_auc_score(target, model.predict_default_probability(shuffled)))
        drops[feature] = baseline - float(np.mean(scores))
    return pd.Series(drops, name="auc_drop").sort_values(ascending=False)


def individual_conditional_expectation(
    model: FittedBoostingModel, frame: pd.DataFrame, feature: str, grid: list[Any]
) -> pd.DataFrame:
    """PD of each application (rows) if `feature` took each grid value (columns).
    The column means are the partial dependence."""
    curves = {}
    for value in grid:
        changed = frame.copy()
        changed[feature] = value
        curves[value] = model.predict_default_probability(changed)
    return pd.DataFrame(curves, index=frame.index)


def counterfactual(
    model: FittedBoostingModel, application: pd.Series, threshold: float
) -> dict[str, Any]:
    """Smallest change of one actionable lever that brings the PD under `threshold`.

    Only `ACTIONABLE_LEVERS` the model uses are tried: never age, country or any
    other attribute. `status` is `already_under_threshold`, `found` (with the lever,
    its old and new value and the new PD) or `not_reachable`."""
    frame = application.to_frame().T.infer_objects()
    pd_before = float(model.predict_default_probability(frame)[0])
    levers = [lever for lever in ACTIONABLE_LEVERS if lever in model.feature_names]
    result: dict[str, Any] = {"pd_before": pd_before, "levers_tried": levers}
    if pd_before < threshold:
        return {**result, "status": "already_under_threshold"}
    candidates: list[tuple[str, Any]] = []
    if "purchase_amount" in levers:
        amount = float(application["purchase_amount"])
        candidates += [("purchase_amount", round(amount * f, 2)) for f in PURCHASE_REDUCTIONS]
    if "bnpl_installments" in levers:
        current = application["bnpl_installments"]
        candidates += [("bnpl_installments", n) for n in INSTALLMENT_OPTIONS if n != current]
    for lever, value in candidates:
        changed = frame.copy()
        changed[lever] = value
        pd_after = float(model.predict_default_probability(changed)[0])
        if pd_after < threshold:
            return {
                **result,
                "status": "found",
                "lever": lever,
                "from": application[lever],
                "to": value,
                "pd_after": pd_after,
            }
    return {**result, "status": "not_reachable"}


def occlusion_effects(
    model: FittedBoostingModel, application: pd.Series, reference: pd.DataFrame
) -> pd.Series:
    """PD change when each feature of `application` is replaced by its typical value in
    `reference` (median, or most frequent category), strongest first.

    A second local method, to check SHAP on one application: no sampling, no new
    dependency. Positive: the actual value raises the PD."""
    frame = application[model.feature_names].to_frame().T.infer_objects()
    changed = pd.concat([frame] * len(model.feature_names), ignore_index=True)
    for i, feature in enumerate(model.feature_names):
        column = reference[feature]
        typical = (
            column.median() if pd.api.types.is_numeric_dtype(column) else column.mode().iloc[0]
        )
        changed[feature] = changed[feature].where(changed.index != i, typical)
    effects = model.predict_default_probability(frame)[0] - model.predict_default_probability(
        changed
    )
    return pd.Series(effects, index=model.feature_names, name="pd_change").sort_values(
        key=np.abs, ascending=False
    )


def top_agreement(rankings: dict[str, pd.Series], k: int = 3) -> dict[str, Any]:
    """Do the methods name the same top-k features (order ignored)?"""
    tops = {method: list(ranking.index[:k]) for method, ranking in rankings.items()}
    return {"top": tops, "same_top": len({frozenset(top) for top in tops.values()}) == 1}
