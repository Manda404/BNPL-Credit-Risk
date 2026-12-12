"""Portfolio analyses and campaign simulation from the database (sprint S8).

The business logic lives in `evaluation/business_value.py` (notebook 07): this
module only feeds it the applications scored by the approved model, read from
the agent's views with the read-only role. Every result carries its data, its
assumptions, the model version and the views it was read from.

Applications are those `make db-score` scored: the ones the model never saw.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from bnpl_credit_risk.data_platform.campaigns import draw_control
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.evaluation import business_value as bv
from bnpl_credit_risk.models.registry import resolve_model_dir
from bnpl_credit_risk.settings import ProjectConfig, Settings

SOURCE = "v_portfolio JOIN v_application_features (agent_readonly)"
POLICY = "Expected profit > 0"  # the campaign policy of notebook 07
SEGMENT_COLUMNS = (
    "country",
    "category",
    "merchant",
    "bnpl_installments",
    "employment_type",
    "decision",
)
UPLIFTS = (0.05, 0.15, 0.30)  # docs/agent/decisions.md, Q5

SCORED = """
SELECT p.application_id, p.customer_id, p.country, p.category, p.merchant,
       p.purchase_amount, p.bnpl_installments, p.default_flag, p.pd, p.model_version,
       f.credit_score, f.employment_type, f.monthly_income, f.debt_to_income_ratio
FROM v_portfolio p
JOIN v_application_features f USING (application_id)
WHERE p.model_version = :model_version
ORDER BY p.application_id
"""


@dataclass
class AnalysisResult:
    """What a tool returns: the figures, the assumptions they rest on, and their source."""

    data: pd.DataFrame | dict[str, Any]
    assumptions: dict[str, Any]
    model_version: str
    source: str = SOURCE
    notes: list[str] = field(default_factory=list)


def scored_portfolio(
    settings: Settings, config: ProjectConfig, engine: Engine | None = None
) -> tuple[pd.DataFrame, str]:
    """Applications scored by the approved model, with their loan economics and the
    notebook 07 decision (`approved` when the expected profit is positive)."""
    version = resolve_model_dir(settings.resolve(settings.artifacts_dir) / "models", "latest").name
    engine = engine or create_db_engine(readonly=True)
    with engine.connect() as connection:
        frame = pd.read_sql(text(SCORED), connection, params={"model_version": version})
    if frame.empty:
        raise ValueError(f"No application scored by model {version}: run make db-score")
    flows = bv.loan_cash_flows(frame, config.business)
    frame = frame.join(flows.drop(columns=["amount", "installments"]))
    frame["approved"] = frame["pd"].to_numpy() < frame["break_even_pd"].to_numpy()
    frame["decision"] = np.where(frame["approved"], "approve", "reject")
    frame["expected_profit"] = bv.expected_profit(flows, frame["pd"].to_numpy())
    frame["expected_credit_loss"] = frame["pd"] * frame["credit_loss"]
    return frame, version


def portfolio_forecast(
    settings: Settings, config: ProjectConfig, engine: Engine | None = None
) -> AnalysisResult:
    """P&L forecast of the scored applications under the notebook 07 campaign policy."""
    frame, version = scored_portfolio(settings, config, engine)
    flows = bv.loan_cash_flows(frame, config.business)
    forecast = bv.campaign_forecast(flows, frame["pd"].to_numpy(), frame["approved"].to_numpy())
    return AnalysisResult(
        data=forecast,
        assumptions={"policy": POLICY, **config.business.model_dump()},
        model_version=version,
        notes=["A forecast from predicted probabilities, not observed outcomes."],
    )


def segment_analysis(
    settings: Settings,
    config: ProjectConfig,
    by: str | Sequence[str],
    filters: dict[str, Any] | None = None,
    engine: Engine | None = None,
) -> AnalysisResult:
    """PD distribution, observed defaults, expected loss and expected profit per group.

    `by` and the keys of `filters` must be in `SEGMENT_COLUMNS`; a filter value is
    one value or a list of accepted values."""
    groups = [by] if isinstance(by, str) else list(by)
    filters = filters or {}
    unknown = sorted((set(groups) | set(filters)) - set(SEGMENT_COLUMNS))
    if unknown:
        raise ValueError(f"Unknown segment columns {unknown}; allowed: {list(SEGMENT_COLUMNS)}")

    frame, version = scored_portfolio(settings, config, engine)
    for column, accepted in filters.items():
        values = accepted if isinstance(accepted, list | tuple | set) else [accepted]
        frame = frame[frame[column].isin(values)]
    table = frame.groupby(groups).agg(
        applications=("pd", "size"),
        average_pd=("pd", "mean"),
        pd_p10=("pd", lambda s: s.quantile(0.10)),
        pd_median=("pd", "median"),
        pd_p90=("pd", lambda s: s.quantile(0.90)),
        observed_default_rate=("default_flag", "mean"),
        exposure=("purchase_amount", "sum"),
        expected_credit_loss=("expected_credit_loss", "sum"),
        expected_profit=("expected_profit", "sum"),
        approval_rate=("approved", "mean"),
    )
    return AnalysisResult(
        data=table,
        assumptions={
            "by": groups,
            "filters": filters,
            "policy": POLICY,
            **config.business.model_dump(),
        },
        model_version=version,
        notes=[
            "average_pd is predicted; observed_default_rate is what happened.",
            "Merchants are synthetic and drawn independently of default: "
            "differences between them are noise.",
        ],
    )


def simulate_campaign(
    settings: Settings,
    config: ProjectConfig,
    targets: Sequence[int],
    uplift: float,
    cost_per_contact: float,
    *,
    control_share: float = 0.10,
    n_samples: int | None = None,
    engine: Engine | None = None,
    uplift_by_target: Mapping[int, float] | None = None,
) -> AnalysisResult:
    """Expected gain of contacting `targets` (application ids) if a contact cuts their
    PD by `uplift` (relative), with an interval, a sensitivity to the uplift and a
    control group.

    `uplift_by_target` (application id -> relative PD cut, from the uplift model of
    notebook 10) replaces the single `uplift` for the expected gain and the interval.

    The uplift is an assumption: the data holds no relaunch. A random `control_share`
    of the targets is kept uncontacted to measure the real effect afterwards.
    Expected values come from `business_value.campaign_forecast`; the interval draws
    the outcomes (default or not) from the PDs, with and without the contact."""
    if not 0 <= uplift <= 1:
        raise ValueError("uplift is a relative PD reduction in [0, 1]")
    if not 0 <= control_share < 1:
        raise ValueError("control_share must be in [0, 1)")
    frame, version = scored_portfolio(settings, config, engine)
    missing = sorted(set(targets) - set(frame["application_id"]))
    if missing:
        raise ValueError(
            f"{len(missing)} target(s) not scored by model {version}, e.g. {missing[:5]}"
        )
    seed = settings.random_seed
    rng = np.random.default_rng(seed)
    selected = frame[frame["application_id"].isin(targets)].reset_index(drop=True)
    # The same draw as the campaign saved by `campaigns.create_draft` with this seed.
    control = draw_control(selected["application_id"].tolist(), control_share, rng)
    is_control = selected["application_id"].isin(control).to_numpy()
    treated = selected[~is_control].reset_index(drop=True)
    flows = bv.loan_cash_flows(treated, config.business)
    probability = treated["pd"].to_numpy()
    effect = (
        treated["application_id"].map(uplift_by_target).to_numpy(dtype=float)
        if uplift_by_target is not None
        else np.full(len(treated), uplift)
    )
    if not ((effect >= 0) & (effect <= 1)).all():
        raise ValueError("every uplift must be a relative PD reduction in [0, 1]")

    def gain(effect: float | np.ndarray) -> float:
        everyone = np.ones(len(treated), dtype=bool)
        with_contact = bv.campaign_forecast(flows, probability * (1 - effect), everyone)
        without = bv.campaign_forecast(flows, probability, everyone)
        return with_contact["Net profit"] - without["Net profit"] - cost_per_contact * len(treated)

    n_samples = n_samples or config.business.bootstrap_samples
    draws = rng.random((n_samples, len(treated)))  # same draw with and without the contact
    simulated = np.array(
        [
            (
                bv.realized_profit(flows, draw < probability * (1 - effect))
                - bv.realized_profit(flows, draw < probability)
            ).sum()
            for draw in draws
        ]
    ) - cost_per_contact * len(treated)

    notes = []
    expected, probability_of_loss = gain(effect), float((simulated < 0).mean())
    if expected > 0 and probability_of_loss > 0.5:
        notes.append(
            "Skewed gain: in most draws no contacted loan would have defaulted, so the "
            "campaign loses its contact cost; the positive mean comes from the rarer draws "
            "where a contact prevents a default."
        )
    if not is_control.any():
        notes.append(
            "Too few targets for a control group: the effect of this campaign could not be "
            "measured afterwards."
        )
    return AnalysisResult(
        data={
            "targets": len(selected),
            "contacted": len(treated),
            "control": int(is_control.sum()),
            "control_ids": sorted(int(i) for i in selected.loc[is_control, "application_id"]),
            "contact_cost": cost_per_contact * len(treated),
            "expected_gain": expected,
            "gain_5%": float(np.quantile(simulated, 0.05)),
            "gain_95%": float(np.quantile(simulated, 0.95)),
            "probability_of_loss": probability_of_loss,
            "sensitivity": {effect: gain(effect) for effect in sorted({*UPLIFTS, uplift})},
        },
        assumptions={
            "uplift": uplift,
            "cost_per_contact": cost_per_contact,
            "control_share": control_share,
            "n_samples": n_samples,
            "seed": seed,
            **config.business.model_dump(),
        },
        model_version=version,
        notes=[
            (
                "The uplift is per target, estimated by the T-learner of notebook 10 on a "
                "SIMULATED relaunch (the data holds none): an illustration, not a measure."
                if uplift_by_target is not None
                else f"The uplift ({uplift:.0%}) is assumed, not measured."
            )
            + " Compare the contacted customers with the control group to measure it.",
            "The interval covers the randomness of defaults, not the uncertainty on the uplift: "
            "see the sensitivity.",
            *notes,
        ],
    )
