"""Selection bias (reject inference) study, sprint S18, notebook 11.

A lender only sees the outcome of the loans it granted. This dataset holds the
outcome of every applicant, so the bias can be measured:
  1. a SIMULATED past policy accepts half of the development applicants;
  2. the outcome of the refused is hidden;
  3. models trained on what the lender would see are compared with the oracle,
     trained on every outcome, on the test set (every applicant, as at the door).

The past policy is a scorecard on credit score and debt-to-income, plus, when
`judgement` > 0, an analyst's judgement: information the model never sees that
tells something about the outcome. Without judgement, selection rests on features
the model sees; with it, on what it does not (the hard case). Its strength is
unknown in real life, so the study sweeps it (`JUDGEMENTS`).

Corrections compared:
  - accepted_only: the biased baseline;
  - reweighting: accepted loans weighted by 1 / P(accepted | features);
  - hard_cutoff: refused labelled default when the baseline PD is over a cut-off;
  - fuzzy: each refused counted twice, as default (weight PD) and repaid (1 - PD);
  - test_cell: `explore` of the refused accepted at random (a known probability),
    the only correction that does not lean on the biased model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bnpl_credit_risk.evaluation import business_value as bv
from bnpl_credit_risk.settings import BusinessConfig

ACCEPT_SHARE = 0.5
EXPLORE = 0.05
# How much the past analyst knew that the model does not: unknown, so swept.
JUDGEMENTS = (0.0, 0.1, 0.25, 0.5)
METHODS = ("oracle", "accepted_only", "reweighting", "hard_cutoff", "fuzzy", "test_cell")


def _z(values: pd.Series) -> np.ndarray:
    return ((values - values.mean()) / values.std()).to_numpy()


def past_policy(
    frame: pd.DataFrame, seed: int, judgement: float, explore: float = EXPLORE
) -> pd.DataFrame:
    """SIMULATED past decisions: `accepted` by the policy, `explored` (refused but
    accepted at random in the test cell) and `observed` (outcome known)."""
    rng = np.random.default_rng(seed)
    scorecard = _z(frame["credit_score"]) - _z(frame["debt_to_income_ratio"])
    outcome = frame["default_flag"].to_numpy()
    analyst = judgement * (-2 * (outcome - outcome.mean()) + rng.normal(0, 1, len(frame)))
    score = scorecard + analyst
    accepted = score >= np.quantile(score, 1 - ACCEPT_SHARE)
    explored = ~accepted & (rng.random(len(frame)) < explore)
    return frame.assign(accepted=accepted, explored=explored, observed=accepted | explored)


def _fit(
    frame: pd.DataFrame,
    y: np.ndarray,
    weight: np.ndarray | None,
    features: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
) -> CatBoostClassifier:
    model = CatBoostClassifier(**{**params, "random_seed": seed})
    model.fit(frame[features], y, sample_weight=weight, cat_features=categorical, verbose=False)
    return model


def corrected_models(
    history: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
) -> dict[str, CatBoostClassifier]:
    """Every method's model, from `past_policy` output. Only the oracle reads the
    outcome of a loan that was not observed."""

    def fit(frame: pd.DataFrame, y: Any, weight: Any = None) -> CatBoostClassifier:
        return _fit(frame, np.asarray(y), weight, features, categorical, params, seed)

    accepted = history[history["accepted"]]
    refused = history[~history["accepted"]]
    models = {
        "oracle": fit(history, history["default_flag"]),
        "accepted_only": fit(accepted, accepted["default_flag"]),
    }
    baseline = models["accepted_only"]

    encoded = pd.get_dummies(history[features], columns=categorical, dtype=float)
    propensity = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        .fit(encoded, history["accepted"])
        .predict_proba(encoded[history["accepted"].to_numpy()])[:, 1]
    )
    models["reweighting"] = fit(
        accepted, accepted["default_flag"], 1 / np.clip(propensity, 0.02, 1)
    )

    refused_pd = baseline.predict_proba(refused[features])[:, 1]
    accepted_pd = baseline.predict_proba(accepted[features])[:, 1]
    cut = np.quantile(accepted_pd, 1 - accepted["default_flag"].mean())
    both = pd.concat([accepted, refused])
    models["hard_cutoff"] = fit(
        both, np.r_[accepted["default_flag"], (refused_pd > cut).astype(int)]
    )
    models["fuzzy"] = fit(
        pd.concat([accepted, refused, refused]),
        np.r_[accepted["default_flag"], np.ones(len(refused)), np.zeros(len(refused))],
        np.r_[np.ones(len(accepted)), refused_pd, 1 - refused_pd],
    )

    observed = history[history["observed"]]
    explore = history.loc[~history["accepted"], "explored"].mean()
    weight = np.where(observed["explored"], 1 / explore, 1.0)
    models["test_cell"] = fit(observed, observed["default_flag"], weight)
    return models


def evaluate(
    model: CatBoostClassifier,
    test: pd.DataFrame,
    features: list[str],
    business: BusinessConfig,
) -> dict[str, float]:
    """On every test applicant: ranking (AUC), calibration (mean PD minus the default
    rate) and realized profit of the expected-profit policy (notebook 07)."""
    y = test["default_flag"].to_numpy()
    score = model.predict_proba(test[features])[:, 1]
    flows = bv.loan_cash_flows(test, business)
    accepted = bv.expected_profit(flows, score) > 0
    return {
        "auc": float(roc_auc_score(y, score)),
        "calibration_gap": float(score.mean() - y.mean()),
        "acceptance_rate": float(accepted.mean()),
        "profit": float(bv.realized_profit(flows, y)[accepted].sum()),
    }


def run_study(
    development: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    business: BusinessConfig,
    params: dict[str, Any],
    seeds: tuple[int, ...] = (1, 2, 3),
    judgements: tuple[float, ...] = JUDGEMENTS,
) -> pd.DataFrame:
    """One row per (judgement, seed, method), with the loss against the oracle."""
    rows = []
    for judgement in judgements:
        for seed in seeds:
            history = past_policy(development, seed, judgement)
            models = corrected_models(history, features, categorical, params, seed)
            for method, model in models.items():
                rows.append(
                    {
                        "judgement": judgement,
                        "seed": seed,
                        "method": method,
                        "observed_share": history["observed"].mean(),
                        **evaluate(model, test, features, business),
                    }
                )
    result = pd.DataFrame(rows)
    oracle = result[result["method"] == "oracle"].set_index(["judgement", "seed"])
    keys = pd.MultiIndex.from_frame(result[["judgement", "seed"]])
    result["auc_loss"] = oracle["auc"].reindex(keys).to_numpy() - result["auc"]
    result["profit_loss"] = oracle["profit"].reindex(keys).to_numpy() - result["profit"]
    return result


def summary(result: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over seeds, per policy and method."""
    table = result.groupby(["judgement", "method"], sort=False)[
        ["auc", "auc_loss", "calibration_gap", "profit", "profit_loss"]
    ].agg(["mean", "std"])
    table.columns = ["_".join(column) for column in table.columns]
    return table
