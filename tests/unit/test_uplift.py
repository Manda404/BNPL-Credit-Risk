"""The simulated relaunch, the Qini measures and the T-learner (sprint S16)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.models.uplift import (
    EMPLOYMENT_TYPES,
    load,
    qini_coefficient,
    qini_curve,
    save,
    simulate_relaunch,
    simulated_effect,
    train,
    uplift_at_k,
)


def loans(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    credit_score = rng.integers(300, 850, n)
    return pd.DataFrame(
        {
            "credit_score": credit_score,
            "monthly_income": rng.uniform(800, 8000, n),
            "debt_to_income_ratio": rng.uniform(0, 1, n),
            "purchase_amount": rng.uniform(50, 2000, n),
            "bnpl_installments": rng.choice([3, 6, 9, 12], n),
            "employment_type": rng.choice(EMPLOYMENT_TYPES, n),
            "default_flag": (rng.random(n) < 0.8 - credit_score / 1500).astype(int),
        }
    )


def test_the_simulated_effect_is_the_written_one() -> None:
    frame = pd.DataFrame(
        {
            "employment_type": ["Salaried", "Self-Employed", "Student", "Unemployed"],
            "bnpl_installments": [12, 3, 12, 12],
        }
    )
    assert simulated_effect(frame).tolist() == [0.40, 0.15, 0.05, 0.0]


def test_a_relaunch_only_cures_treated_defaulters() -> None:
    experiment = simulate_relaunch(loans(4000), seed=1)
    control = experiment[~experiment["treated"]]
    assert (control["default_after"] == control["default_flag"]).all()
    assert (experiment["default_after"] <= experiment["default_flag"]).all()
    assert experiment["treated"].mean() == pytest.approx(0.5, abs=0.03)
    unemployed = experiment[experiment["employment_type"] == "Unemployed"]
    assert (unemployed["default_after"] == unemployed["default_flag"]).all()


def test_qini_ranks_a_known_effect_above_chance() -> None:
    # Treated rows in the first half never default; nothing changes in the second.
    treated = np.tile([True, False], 50)
    defaulted = np.r_[np.where(treated[:50], 0, 1), np.ones(50)]
    good = np.r_[np.ones(50), np.zeros(50)]
    assert qini_coefficient(qini_curve(good, treated, defaulted)) > 0
    assert qini_coefficient(qini_curve(-good, treated, defaulted)) < 0
    assert uplift_at_k(good, treated, defaulted, 0.5) == 1.0
    assert uplift_at_k(good, treated, defaulted, 1.0) == 0.5


def test_the_t_learner_finds_the_simulated_effect(test_settings) -> None:
    experiment = simulate_relaunch(loans(10_000), seed=2)
    model, report = train(experiment, seed=2)

    assert report["effect_is_simulated"]
    assert report["qini"] > report["qini_random_95%"]
    by_effect = model.predict(experiment)["relative_uplift"].groupby(experiment["effect"]).mean()
    assert by_effect[0.40] > by_effect[0.0]

    save(model, report, test_settings)
    again, saved = load(test_settings)
    assert saved == report
    pd.testing.assert_frame_equal(again.predict(experiment), model.predict(experiment))
