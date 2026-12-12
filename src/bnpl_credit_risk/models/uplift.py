"""Uplift model: who does a relaunch change, rather than who is the riskiest (sprint S16).

THE RELAUNCH EFFECT IS SIMULATED. The data holds no relaunch: `simulate_relaunch`
invents a past randomized relaunch on the applications the credit model was trained
on, with the effect written in `SIMULATED_EFFECT`. The T-learner then has to find
that effect back. This demonstrates the chain (experiment -> model -> targeting ->
pricing); it says nothing about how real customers react to a reminder.

- `simulate_relaunch`: half the loans, drawn at random, are "relaunched"; a relaunched
  loan that defaulted is cured with probability `SIMULATED_EFFECT` (a relative cut of
  the default probability).
- `TLearner`: one classifier on the relaunched loans, one on the others; the uplift
  is the gap between their default probabilities.
- `qini_curve`, `qini_coefficient`, `uplift_at_k`: is the ranking better than chance?

Age and country are not used to target a contact (docs/agent/README.md, section 7).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import Engine, text

from bnpl_credit_risk.settings import Settings

UPLIFT_FEATURES = [
    "credit_score",
    "monthly_income",
    "debt_to_income_ratio",
    "purchase_amount",
    "bnpl_installments",
    "employment_type",
]
EMPLOYMENT_TYPES = ("Salaried", "Self-Employed", "Student", "Unemployed")
LONG_PLAN = 9  # installments
RANDOM_RANKINGS = 200  # to say what Qini chance gives


def simulated_effect(frame: pd.DataFrame) -> np.ndarray:
    """SIMULATED relative cut of the default probability a reminder brings.

    Written to be found back: a reminder helps people who can pay but may forget
    over a long plan, a little the students, not at all the unemployed.
      - employed (Salaried, Self-Employed), 9 or 12 installments: 40 %
      - employed, 3 or 6 installments: 15 %
      - Student: 5 %
      - Unemployed: 0 %
    """
    employed = frame["employment_type"].isin(["Salaried", "Self-Employed"]).to_numpy()
    long_plan = frame["bnpl_installments"].to_numpy() >= LONG_PLAN
    student = (frame["employment_type"] == "Student").to_numpy()
    return np.select([employed & long_plan, employed, student], [0.40, 0.15, 0.05], 0.0)


SIMULATED_EFFECT = simulated_effect.__doc__


def simulate_relaunch(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """`frame` (with `default_flag`) plus a random `treated` flag and the simulated
    outcome `default_after`: a treated defaulter is cured with the simulated probability."""
    rng = np.random.default_rng(seed)
    treated = rng.random(len(frame)) < 0.5
    cured = rng.random(len(frame)) < simulated_effect(frame)
    defaulted = frame["default_flag"].astype(bool).to_numpy()
    return frame.assign(
        treated=treated,
        effect=simulated_effect(frame),
        default_after=(defaulted & ~(treated & cured)).astype(int),
    )


def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
    numbers = frame[UPLIFT_FEATURES[:-1]].astype(float)
    employment = pd.Categorical(frame["employment_type"], categories=EMPLOYMENT_TYPES)
    return numbers.join(
        pd.get_dummies(employment, prefix="employment", dtype=float).set_axis(frame.index)
    )


@dataclass
class TLearner:
    """Two default classifiers, with and without the relaunch."""

    seed: int = 42
    treated_model: Any = None
    control_model: Any = None

    def _classifier(self) -> Any:
        # A linear model: boosted trees learn the baseline risk and drown the small gap
        # between the two models (Qini 51 for shallow trees, 63 here, chance 23).
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    def fit(self, frame: pd.DataFrame, treated: np.ndarray, defaulted: np.ndarray) -> TLearner:
        x, treated = _matrix(frame), np.asarray(treated, dtype=bool)
        self.treated_model = self._classifier().fit(x[treated], defaulted[treated])
        self.control_model = self._classifier().fit(x[~treated], defaulted[~treated])
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Default probability without and with a relaunch, the absolute uplift (PD
        points saved) and the relative uplift (share of the PD cut, in [0, 1])."""
        x = _matrix(frame)
        without = self.control_model.predict_proba(x)[:, 1]
        with_relaunch = self.treated_model.predict_proba(x)[:, 1]
        uplift = without - with_relaunch
        relative = np.clip(
            np.divide(uplift, without, out=np.zeros_like(uplift), where=without > 0), 0, 1
        )
        return pd.DataFrame(
            {
                "pd_without": without,
                "pd_with": with_relaunch,
                "uplift": uplift,
                "relative_uplift": relative,
            },
            index=frame.index,
        )


def qini_curve(score: np.ndarray, treated: np.ndarray, defaulted: np.ndarray) -> pd.DataFrame:
    """Defaults avoided among the top-ranked loans (highest `score` first), against the
    share targeted: control defaults scaled to the treated count, minus treated defaults."""
    order = np.argsort(-np.asarray(score), kind="stable")
    t = np.asarray(treated, dtype=bool)[order]
    y = np.asarray(defaulted, dtype=float)[order]
    n_t, n_c = np.cumsum(t), np.cumsum(~t)
    y_t, y_c = np.cumsum(y * t), np.cumsum(y * ~t)
    avoided = np.where(n_c > 0, y_c * n_t / np.maximum(n_c, 1), 0.0) - y_t
    share = np.arange(1, len(y) + 1) / len(y)
    return pd.DataFrame({"share": np.r_[0, share], "avoided": np.r_[0, avoided]})


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and the random line (a positive value beats chance)."""
    random = curve["share"] * curve["avoided"].iloc[-1]
    gap, share = (curve["avoided"] - random).to_numpy(), curve["share"].to_numpy()
    return float(((gap[1:] + gap[:-1]) / 2 * np.diff(share)).sum())  # trapezoid rule


def uplift_at_k(score: np.ndarray, treated: np.ndarray, defaulted: np.ndarray, k: float) -> float:
    """Observed default rate of the control loans minus the treated ones, in the top
    `k` share of the ranking."""
    top = np.argsort(-np.asarray(score), kind="stable")[: max(1, round(k * len(score)))]
    t = np.asarray(treated, dtype=bool)[top]
    y = np.asarray(defaulted, dtype=float)[top]
    if t.all() or not t.any():
        return float("nan")
    return float(y[~t].mean() - y[t].mean())


# --------------------------------------------------------------------------- #
# From the database, and to disk
# --------------------------------------------------------------------------- #
EXPERIMENT = """
SELECT f.application_id, f.credit_score, f.monthly_income, f.debt_to_income_ratio,
       f.purchase_amount, f.bnpl_installments, f.employment_type, p.default_flag
FROM v_application_features f
JOIN v_portfolio p USING (application_id)
WHERE p.pd IS NULL AND p.default_flag IS NOT NULL
ORDER BY application_id
"""
MODEL_FILE = "uplift/t_learner.joblib"


def experiment_from_database(engine: Engine, seed: int) -> pd.DataFrame:
    """The simulated relaunch on the applications the credit model was trained on (no
    prediction: never the ones the platform scores), read with the agent's views."""
    with engine.connect() as connection:
        frame = pd.read_sql(text(EXPERIMENT), connection).set_index("application_id")
    return simulate_relaunch(frame, seed)


def train(experiment: pd.DataFrame, seed: int, folds: int = 5) -> tuple[TLearner, dict[str, Any]]:
    """Measure the ranking out of fold on every loan (one test split is too small: chance
    alone reaches the Qini a real effect gives), then refit on all of them."""
    treated = experiment["treated"].to_numpy()
    defaulted = experiment["default_after"].to_numpy()
    scores = np.zeros(len(experiment))
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fit_rows, test_rows in split.split(experiment, treated):
        fold = TLearner(seed).fit(experiment.iloc[fit_rows], treated[fit_rows], defaulted[fit_rows])
        scores[test_rows] = fold.predict(experiment.iloc[test_rows])["uplift"]
    rng = np.random.default_rng(seed)
    chance = [
        qini_coefficient(qini_curve(rng.random(len(scores)), treated, defaulted))
        for _ in range(RANDOM_RANKINGS)
    ]
    report = {
        "loans": len(experiment),
        "qini": qini_coefficient(qini_curve(scores, treated, defaulted)),
        "qini_random_95%": float(np.quantile(chance, 0.95)),
        "qini_simulated_effect": qini_coefficient(
            qini_curve(experiment["effect"].to_numpy(), treated, defaulted)
        ),
        "uplift_top_20%": uplift_at_k(scores, treated, defaulted, 0.2),
        "uplift_all": uplift_at_k(scores, treated, defaulted, 1.0),
        "effect_is_simulated": True,
    }
    return TLearner(seed).fit(experiment, treated, defaulted), report


def model_path(settings: Settings) -> Path:
    return settings.resolve(settings.artifacts_dir) / "models" / MODEL_FILE


def save(model: TLearner, report: dict[str, Any], settings: Settings) -> Path:
    path = model_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "report": report}, path)
    return path


def load(settings: Settings) -> tuple[TLearner, dict[str, Any]]:
    path = model_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"No uplift model at {path}: run notebook 10_uplift_modeling")
    saved = joblib.load(path)
    return saved["model"], saved["report"]
