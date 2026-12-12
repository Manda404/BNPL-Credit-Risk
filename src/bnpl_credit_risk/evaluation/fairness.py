"""Fairness audit of the approved model (sprint S18), replayed for every new model.

Per group of applicants (age band, country, employment): who is accepted, and who
the model gets wrong. Two error rates, seen from the applicant:
  - good_refused_rate: good payers refused (equal opportunity compares these);
  - bad_accepted_rate: defaulters accepted.
The acceptance rate compares groups for demographic parity, and mean PD minus the
observed default rate says whether the model over- or under-states a group's risk.

`feature_ablation` refits the model without some features (age) and measures what
the model loses and what the groups gain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from bnpl_credit_risk.evaluation import business_value as bv
from bnpl_credit_risk.settings import BusinessConfig

AGE_EDGES = (17, 25, 35, 50, 65, 120)
AGE_LABELS = ("18-25", "26-35", "36-50", "51-65", "66+")
MIN_GROUP = 30  # fewer applicants: rates are shown, not compared


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_EDGES, labels=AGE_LABELS).astype(str)


def fairness_table(
    y: np.ndarray, pd_: np.ndarray, accepted: np.ndarray, groups: pd.Series
) -> pd.DataFrame:
    """One row per group: size, default rate, mean PD, acceptance and error rates, AUC."""
    frame = pd.DataFrame(
        {
            "y": np.asarray(y).astype(int),
            "pd": np.asarray(pd_, dtype=float),
            "accepted": np.asarray(accepted, dtype=bool),
            "group": np.asarray(groups),
        }
    )
    rows = []
    for group, part in frame.groupby("group", sort=True):
        good, bad = part[part["y"] == 0], part[part["y"] == 1]
        rows.append(
            {
                "group": group,
                "n": len(part),
                "default_rate": part["y"].mean(),
                "mean_pd": part["pd"].mean(),
                "acceptance_rate": part["accepted"].mean(),
                "good_refused_rate": (~good["accepted"]).mean() if len(good) else np.nan,
                "bad_accepted_rate": bad["accepted"].mean() if len(bad) else np.nan,
                "auc": roc_auc_score(part["y"], part["pd"]) if part["y"].nunique() == 2 else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("group")


def fairness_gaps(table: pd.DataFrame) -> dict[str, float]:
    """Largest gaps between groups with at least MIN_GROUP applicants."""
    compared = table[table["n"] >= MIN_GROUP]
    calibration = compared["mean_pd"] - compared["default_rate"]
    return {
        "acceptance_gap": float(np.ptp(compared["acceptance_rate"])),
        "good_refused_gap": float(np.ptp(compared["good_refused_rate"].dropna())),
        "auc_gap": float(np.ptp(compared["auc"].dropna())),
        "worst_calibration": float(calibration.abs().max()),
    }


@dataclass
class AblationResult:
    summary: pd.DataFrame  # one row per model: AUC, profit, acceptance rate
    auc_difference_90: tuple[float, float]  # without minus with, paired bootstrap
    by_group: pd.DataFrame  # good_refused_rate per group, both models


def _fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
) -> np.ndarray:
    model = CatBoostClassifier(**{**params, "random_seed": seed})
    model.fit(train[features], train["default_flag"], cat_features=categorical, verbose=False)
    return np.asarray(model.predict_proba(test[features])[:, 1])


def feature_ablation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    drop: list[str],
    groups: pd.Series,
    business: BusinessConfig,
    params: dict[str, Any],
    seed: int,
    n_bootstrap: int = 1000,
) -> AblationResult:
    """The same learner refitted with and without `drop`, compared on `test` under the
    expected-profit policy of notebook 07 (accept when the expected profit is positive)."""
    flows = bv.loan_cash_flows(test, business)
    y = test["default_flag"].to_numpy()
    realized = bv.realized_profit(flows, y)
    kept = [f for f in features if f not in drop]
    scores = {
        "with": _fit_predict(train, test, features, categorical, params, seed),
        "without " + ", ".join(drop): _fit_predict(
            train, test, kept, [c for c in categorical if c in kept], params, seed
        ),
    }
    rows, by_group = [], {}
    for name, score in scores.items():
        accepted = bv.expected_profit(flows, score) > 0
        rows.append(
            {
                "model": name,
                "auc": roc_auc_score(y, score),
                "profit": float(realized[accepted].sum()),
                "acceptance_rate": accepted.mean(),
            }
        )
        by_group[name] = fairness_table(y, score, accepted, groups)["good_refused_rate"]

    with_score, without_score = scores.values()
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        sample = rng.integers(0, len(y), len(y))
        if np.unique(y[sample]).size == 2:
            differences.append(
                roc_auc_score(y[sample], without_score[sample])
                - roc_auc_score(y[sample], with_score[sample])
            )
    low, high = np.quantile(differences, [0.05, 0.95])
    return AblationResult(
        summary=pd.DataFrame(rows).set_index("model"),
        auc_difference_90=(float(low), float(high)),
        by_group=pd.DataFrame(by_group),
    )
