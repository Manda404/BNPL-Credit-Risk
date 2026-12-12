"""Fairness audit and selection bias study (sprint S18), on synthetic applicants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.evaluation.fairness import (
    age_band,
    fairness_gaps,
    fairness_table,
    feature_ablation,
)
from bnpl_credit_risk.models import reject_inference as ri

FEATURES = ["credit_score", "debt_to_income_ratio", "age", "employment_type"]
PARAMS = {"iterations": 30, "learning_rate": 0.1, "allow_writing_files": False}


def applicants(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.integers(300, 850, n)
    dti = rng.uniform(0, 1, n)
    risk = 1 / (1 + np.exp((score - 575) / 80 - 2 * (dti - 0.5)))
    return pd.DataFrame(
        {
            "credit_score": score,
            "debt_to_income_ratio": dti,
            "age": rng.integers(18, 66, n),
            "employment_type": rng.choice(["Salaried", "Student"], n),
            "purchase_amount": rng.uniform(100, 2000, n),
            "bnpl_installments": rng.choice([3, 6, 12], n),
            "default_flag": (rng.random(n) < risk).astype(int),
        }
    )


def test_fairness_table_counts_the_errors_seen_by_each_group() -> None:
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    accepted = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=bool)
    groups = pd.Series(["a"] * 4 + ["b"] * 4)
    table = fairness_table(y, np.linspace(0.1, 0.8, 8), accepted, groups)

    assert table.loc["a", "good_refused_rate"] == 0.5  # one of two good payers refused
    assert table.loc["a", "bad_accepted_rate"] == 0.5
    assert table.loc["b", "good_refused_rate"] == 0.0
    assert table.loc["b", "acceptance_rate"] == 0.5
    assert fairness_gaps(table.assign(n=100))["good_refused_gap"] == 0.5


def test_age_bands() -> None:
    assert age_band(pd.Series([18, 25, 26, 65, 70])).tolist() == [
        "18-25",
        "18-25",
        "26-35",
        "51-65",
        "66+",
    ]


def test_dropping_a_useless_feature_costs_little(project_config) -> None:
    train, test = applicants(3000, 1), applicants(1000, 2)
    result = feature_ablation(
        train,
        test,
        FEATURES,
        ["employment_type"],
        ["age"],
        age_band(test["age"]),
        project_config.business,
        PARAMS,
        seed=0,
        n_bootstrap=100,
    )
    low, high = result.auc_difference_90
    assert low < 0.01 and high > -0.03  # age carries no risk here
    assert list(result.summary.index) == ["with", "without age"]


def test_the_past_policy_hides_the_refused_outcomes() -> None:
    history = ri.past_policy(applicants(2000, 3), seed=0, judgement=0.0)
    assert history["accepted"].mean() == pytest.approx(ri.ACCEPT_SHARE, abs=0.01)
    assert not (history["explored"] & history["accepted"]).any()
    assert history.loc[~history["accepted"], "explored"].mean() == pytest.approx(
        ri.EXPLORE, abs=0.02
    )
    refused = history[~history["accepted"]]
    assert refused["default_flag"].mean() > history.loc[history["accepted"], "default_flag"].mean()


def test_the_study_measures_every_method_against_the_oracle(project_config) -> None:
    result = ri.run_study(
        applicants(3000, 4),
        applicants(1000, 5),
        FEATURES,
        ["employment_type"],
        project_config.business,
        PARAMS,
        seeds=(0,),
        judgements=(0.0, 0.5),
    )
    assert set(result["method"]) == set(ri.METHODS)
    oracle = result[result["method"] == "oracle"]
    assert (oracle["auc_loss"] == 0).all() and (oracle["profit_loss"] == 0).all()
    hard = result[(result["judgement"] == 0.5)].set_index("method")
    # Unseen judgement biases the accepted-only model; the random test cell does not.
    assert hard.loc["accepted_only", "calibration_gap"] < hard.loc["test_cell", "calibration_gap"]
