from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.evaluation import business_value as bv
from bnpl_credit_risk.settings import BusinessConfig


@pytest.fixture
def business() -> BusinessConfig:
    return BusinessConfig(
        currency="$",
        merchant_fee_rate=0.04,
        customer_apr=0.24,
        interest_free_installments=3,
        cost_of_funds_apr=0.06,
        loss_given_default=0.5,
        operating_cost_per_loan=5.0,
        model_annual_cost=1000.0,
        bootstrap_samples=50,
    )


@pytest.fixture
def portfolio() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n_rows = 400
    probability = rng.uniform(0, 1, n_rows)
    frame = pd.DataFrame(
        {
            "purchase_amount": rng.uniform(100, 5000, n_rows),
            "bnpl_installments": rng.choice([3, 6, 9, 12], n_rows),
            "credit_score": 800 - 500 * probability + rng.normal(0, 50, n_rows),
        }
    )
    y = (rng.uniform(0, 1, n_rows) < probability).astype(int)
    return frame, y, probability


def test_cash_flows_follow_the_documented_formulas(business):
    frame = pd.DataFrame({"purchase_amount": [1200.0, 1200.0], "bnpl_installments": [12, 3]})

    flows = bv.loan_cash_flows(frame, business)

    long_plan, pay_in_3 = flows.iloc[0], flows.iloc[1]
    assert long_plan["merchant_fee"] == pytest.approx(48.0)
    assert long_plan["interest"] == pytest.approx(1200 * 0.24 * 11 / 24)
    assert long_plan["funding_cost"] == pytest.approx(1200 * 0.06 * 11 / 24)
    assert long_plan["credit_loss"] == pytest.approx(0.5 * 1200 * 11 / 12)
    assert pay_in_3["interest"] == 0.0
    assert long_plan["profit_if_repaid"] == pytest.approx(48 + 132 - 33 - 5)
    assert long_plan["profit_if_default"] == pytest.approx(48 - 33 - 5 - 550)


def test_expected_profit_is_zero_at_the_break_even_pd(business, portfolio):
    frame, _, _ = portfolio
    flows = bv.loan_cash_flows(frame, business)
    profitable = flows[flows["profit_if_repaid"] > 0]
    pd_star = profitable["break_even_pd"]

    expected = (1 - pd_star) * profitable["profit_if_repaid"] + pd_star * profitable[
        "profit_if_default"
    ]

    assert np.allclose(expected, 0.0)


def test_cash_flows_reject_invalid_loans(business):
    with pytest.raises(ValueError):
        bv.loan_cash_flows(
            pd.DataFrame({"purchase_amount": [0.0], "bnpl_installments": [3]}), business
        )
    with pytest.raises(KeyError):
        bv.loan_cash_flows(pd.DataFrame({"purchase_amount": [10.0]}), business)


def test_strategies_are_ranked_against_both_baselines(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    cutoff = bv.best_score_cutoff(flows, y, frame["credit_score"])
    strategies = bv.approval_strategies(
        flows,
        probability,
        score=frame["credit_score"],
        score_cutoff=cutoff,
        statistical_threshold=0.5,
        profit_threshold=0.2,
    )

    table = bv.compare_strategies(flows, y, probability, strategies)

    assert table.loc[bv.APPROVE_ALL, "Approval rate"] == 1.0
    assert table.loc[bv.APPROVE_ALL, "Gain vs approve all"] == 0.0
    assert table.loc[bv.SCORE_RULE, "Gain vs credit score rule"] == 0.0
    assert table.loc["Perfect information", "Share of perfect gain"] == pytest.approx(1.0)
    assert (table["Net profit"] <= table.loc["Perfect information", "Net profit"] + 1e-9).all()
    # Credit losses of approved plus losses avoided cover every defaulter's loss.
    total_loss = flows["credit_loss"][y == 1].sum()
    assert np.allclose(table["Credit losses"] + table["Losses avoided"], total_loss)


def test_profit_curve_edges_and_best_threshold(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)

    curve = bv.profit_curve(flows, y, probability, thresholds=np.array([0.0, 0.3, 1.01]))

    assert curve.loc[0.0, "Approved"] == 0 and curve.loc[0.0, "Net profit"] == 0.0
    assert curve.loc[1.01, "Approval rate"] == 1.0
    assert bv.best_threshold(curve) == curve["Net profit"].idxmax()


def test_bootstrap_and_sensitivity_shapes(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    strategies = {
        bv.SCORE_RULE: frame["credit_score"].to_numpy() > 600,
        "Model": probability < 0.2,
    }

    samples = bv.bootstrap_net_profit(flows, y, strategies, n_samples=30)
    summary = bv.bootstrap_summary(samples)
    grid = bv.sensitivity_grid(
        frame,
        y,
        probability,
        business,
        row_parameter="loss_given_default",
        row_values=[0.4, 0.9],
        column_parameter="merchant_fee_rate",
        column_values=[0.02, 0.04, 0.06],
    )

    assert samples.shape == (30, 2)
    assert summary.loc[bv.SCORE_RULE, "P(beats credit score rule)"] == 0.0
    assert grid.shape == (2, 3) and grid.notna().all().all()


def test_project_config_loads_business_assumptions(project_config):
    assert 0 < project_config.business.loss_given_default <= 1


def test_campaign_forecast_needs_no_target_and_matches_expected_profit(business, portfolio):
    frame, _, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    approved = probability < flows["break_even_pd"].to_numpy()

    forecast = bv.campaign_forecast(flows, probability, approved)

    assert forecast["Approved"] == approved.sum()
    assert forecast["Defaults"] == pytest.approx(probability[approved].sum())
    assert forecast["Net profit"] == pytest.approx(
        forecast["Revenue"]
        - forecast["Funding cost"]
        - forecast["Operating cost"]
        - forecast["Credit losses"]
    )
    # Approving only loans with positive expected profit gives a positive forecast.
    assert forecast["Net profit"] > 0


def test_forecast_vs_realized_uses_approved_loans_only(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    approved = probability < 0.3

    table = bv.forecast_vs_realized(flows, y, probability, approved)
    by_plan = bv.forecast_vs_realized_by_group(
        flows, y, probability, approved, frame["bnpl_installments"].rename("Installments")
    )

    assert table.loc["Defaults", "Realized"] == y[approved].sum()
    assert table.loc["Net profit", "Realized"] == pytest.approx(
        bv.realized_profit(flows, y)[approved].sum()
    )
    assert by_plan["Approved"].sum() == approved.sum()
    assert by_plan["Realized net profit"].sum() == pytest.approx(
        table.loc["Net profit", "Realized"]
    )


def test_control_group_with_every_rejection_recovers_the_true_value(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    approved = probability < 0.3

    full = bv.control_group_estimate(flows, y, approved, share=1.0)
    sample = bv.control_group_estimate(flows, y, approved, share=0.1)

    assert np.allclose(full["Estimated from control group"], full["True value (replay only)"])
    assert sample.index.name.startswith(f"{round(0.1 * (~approved).sum())} control loans")
    with pytest.raises(ValueError):
        bv.control_group_estimate(flows, y, approved, share=0.0)


def test_error_costs_split_every_application_into_four_cells(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    approved = probability < 0.3

    errors = bv.error_costs(flows, y, approved).set_index("Meaning")
    pnl = bv.portfolio_pnl(flows, y, approved, probability)

    assert errors["Applications"].sum() == len(frame)
    assert errors.loc["Loss suffered", "Applications"] == (approved & (y == 1)).sum()
    # The two approved cells add up to the policy's net profit.
    assert errors.loc[["Profit earned", "Loss suffered"], "Amount"].sum() == pytest.approx(
        pnl["Net profit"]
    )
    assert errors.loc["Profit forgone", "Amount"] == pytest.approx(-pnl["Profit forgone"])
    assert errors["Observable in production"].tolist() == [True, True, False, False]


def test_costly_errors_lists_approved_defaulters_by_loss(business, portfolio):
    frame, y, probability = portfolio
    flows = bv.loan_cash_flows(frame, business)
    approved = probability < 0.3

    costly = bv.costly_errors(flows, y, probability, approved)

    assert len(costly) == (approved & (y == 1)).sum()
    assert costly["net_loss"].is_monotonic_decreasing
    assert (costly["default_probability"] < 0.3).all()
