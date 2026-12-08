"""Money view of the credit decisions (notebook 07).

Each application is a loan of `purchase_amount` repaid in `bnpl_installments`
monthly payments, the first one at checkout. With the assumptions of
configs/business.yaml, one approved loan earns or loses:

    carry_years      = (n - 1) / 24          average outstanding balance of an
                                             amortising plan, in years of the amount
    merchant_fee     = A * merchant_fee_rate
    interest         = A * customer_apr * carry_years    (0 when n <= interest-free)
    funding_cost     = A * cost_of_funds_apr * carry_years
    EAD              = A * (n - 1) / n        balance still owed after checkout
    credit_loss      = LGD * EAD

    profit if repaid = merchant_fee + interest - funding_cost - operating_cost
    profit if default= merchant_fee - funding_cost - operating_cost - credit_loss

A rejected application earns nothing and costs nothing. Approving is worth it
when the expected profit is positive:

    (1 - PD) * profit_if_repaid + PD * profit_if_default > 0
    <=>  PD < break_even_pd = profit_if_repaid / (profit_if_repaid - profit_if_default)

The analysis follows the life of a campaign:

1. Campaign (no target yet): the model scores applications, the policy
   approves or rejects them, and the lender forecasts its P&L from the
   probabilities alone (`campaign_forecast`).
2. Outcomes (targets arrive): realized P&L of the approved loans against that
   forecast (`forecast_vs_realized`). Only approved loans have an outcome.
3. Simulation (historical labels for everyone): what other policies would have
   earned, which in production needs a control group (`control_group_estimate`).

Thresholds are always chosen on development (out-of-fold) predictions.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from loguru import logger

from bnpl_credit_risk.settings import BusinessConfig

AMOUNT_COLUMN = "purchase_amount"
INSTALLMENTS_COLUMN = "bnpl_installments"


def loan_cash_flows(frame: pd.DataFrame, config: BusinessConfig) -> pd.DataFrame:
    """One row per application: revenue, costs and profit in both outcomes."""
    missing = [name for name in (AMOUNT_COLUMN, INSTALLMENTS_COLUMN) if name not in frame]
    if missing:
        raise KeyError(f"Business value needs columns {missing}")
    amount = frame[AMOUNT_COLUMN].astype(float).to_numpy()
    installments = frame[INSTALLMENTS_COLUMN].astype(float).to_numpy()
    if (amount <= 0).any() or (installments < 1).any():
        raise ValueError("purchase_amount must be > 0 and bnpl_installments >= 1")

    carry_years = (installments - 1) / 24
    charged = installments > config.interest_free_installments
    flows = pd.DataFrame(
        {
            "amount": amount,
            "installments": installments,
            "merchant_fee": amount * config.merchant_fee_rate,
            "interest": np.where(charged, amount * config.customer_apr * carry_years, 0.0),
            "funding_cost": amount * config.cost_of_funds_apr * carry_years,
            "operating_cost": config.operating_cost_per_loan,
            "exposure_at_default": amount * (installments - 1) / installments,
        },
        index=frame.index,
    )
    flows["credit_loss"] = config.loss_given_default * flows["exposure_at_default"]
    fixed = flows["merchant_fee"] - flows["funding_cost"] - flows["operating_cost"]
    flows["profit_if_repaid"] = fixed + flows["interest"]
    flows["profit_if_default"] = fixed - flows["credit_loss"]
    spread = flows["profit_if_repaid"] - flows["profit_if_default"]
    flows["break_even_pd"] = (flows["profit_if_repaid"] / spread).clip(0, 1)
    return flows


def realized_profit(flows: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Profit each loan would actually have made if approved."""
    return np.where(np.asarray(y) == 1, flows["profit_if_default"], flows["profit_if_repaid"])


def portfolio_pnl(
    flows: pd.DataFrame, y: np.ndarray, approved: np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    """P&L of one approval decision per application, with the trade-off it made."""
    y = np.asarray(y).astype(int)
    approved = np.asarray(approved).astype(bool)
    defaulted = y == 1
    taken, rejected = approved, ~approved
    revenue = flows["merchant_fee"] + np.where(defaulted, 0.0, flows["interest"])
    credit_losses = float(flows["credit_loss"][taken & defaulted].sum())
    net_profit = float(realized_profit(flows, y)[taken].sum())
    volume = float(flows["amount"][taken].sum())
    n_approved = int(taken.sum())
    return {
        "Applications": len(y),
        "Approved": n_approved,
        "Approval rate": n_approved / len(y) if len(y) else 0.0,
        "Approved volume": volume,
        "Default rate of approved": float(defaulted[taken].mean()) if n_approved else 0.0,
        "Revenue": float(revenue[taken].sum()),
        "Funding cost": float(flows["funding_cost"][taken].sum()),
        "Operating cost": float(flows["operating_cost"][taken].sum()),
        "Credit losses": credit_losses,
        "Expected credit losses": float(
            (np.asarray(probability) * flows["credit_loss"])[taken].sum()
        ),
        "Net profit": net_profit,
        "Profit per application": net_profit / len(y) if len(y) else 0.0,
        "Return on volume": net_profit / volume if volume else 0.0,
        "Losses avoided": float(flows["credit_loss"][rejected & defaulted].sum()),
        "Profit forgone": float(
            flows["profit_if_repaid"][rejected & ~defaulted].clip(lower=0).sum()
        ),
    }


# --------------------------------------------------------------------------- #
# Phase 1 — campaign: probabilities only, no target
# --------------------------------------------------------------------------- #
def expected_profit(flows: pd.DataFrame, probability: np.ndarray) -> np.ndarray:
    """(1 - PD) * profit_if_repaid + PD * profit_if_default, per application."""
    probability = np.asarray(probability)
    return (1 - probability) * flows["profit_if_repaid"].to_numpy() + probability * flows[
        "profit_if_default"
    ].to_numpy()


def campaign_forecast(
    flows: pd.DataFrame, probability: np.ndarray, approved: np.ndarray
) -> dict[str, float]:
    """P&L the lender expects on the day of the campaign, before any outcome is known."""
    probability = np.asarray(probability)
    taken = np.asarray(approved).astype(bool)
    n_approved = int(taken.sum())
    revenue = flows["merchant_fee"] + (1 - probability) * flows["interest"]
    expected_losses = probability * flows["credit_loss"]
    net = float(expected_profit(flows, probability)[taken].sum())
    return {
        "Applications": len(taken),
        "Approved": n_approved,
        "Approval rate": n_approved / len(taken) if len(taken) else 0.0,
        "Approved volume": float(flows["amount"][taken].sum()),
        "Defaults": float(probability[taken].sum()),
        "Revenue": float(revenue[taken].sum()),
        "Funding cost": float(flows["funding_cost"][taken].sum()),
        "Operating cost": float(flows["operating_cost"][taken].sum()),
        "Credit losses": float(expected_losses[taken].sum()),
        "Net profit": net,
    }


# --------------------------------------------------------------------------- #
# Phase 2 — outcomes: realized P&L of approved loans against the forecast
# --------------------------------------------------------------------------- #
FORECAST_ITEMS = ["Defaults", "Revenue", "Credit losses", "Net profit"]


def forecast_vs_realized(
    flows: pd.DataFrame, y: np.ndarray, probability: np.ndarray, approved: np.ndarray
) -> pd.DataFrame:
    """Forecast of the campaign day next to what the approved loans actually produced."""
    taken = np.asarray(approved).astype(bool)
    defaulted = np.asarray(y).astype(int) == 1
    forecast = campaign_forecast(flows, probability, taken)
    realized_revenue = flows["merchant_fee"] + np.where(defaulted, 0.0, flows["interest"])
    realized = {
        "Defaults": float((defaulted & taken).sum()),
        "Revenue": float(realized_revenue[taken].sum()),
        "Credit losses": float(flows["credit_loss"][taken & defaulted].sum()),
        "Net profit": float(realized_profit(flows, y)[taken].sum()),
    }
    table = pd.DataFrame(
        {
            "Forecast": [forecast[item] for item in FORECAST_ITEMS],
            "Realized": [realized[item] for item in FORECAST_ITEMS],
        },
        index=FORECAST_ITEMS,
    )
    table["Gap"] = table["Realized"] - table["Forecast"]
    table["Realized / forecast"] = table["Realized"] / table["Forecast"].replace(0, np.nan)
    logger.bind(pipeline="evaluation.business_value").info(
        "Campaign outcome approved={} forecast_net={:,.0f} realized_net={:,.0f} "
        "forecast_defaults={:.1f} realized_defaults={:.0f}",
        int(taken.sum()),
        table.loc["Net profit", "Forecast"],
        table.loc["Net profit", "Realized"],
        table.loc["Defaults", "Forecast"],
        table.loc["Defaults", "Realized"],
    )
    return table


def forecast_vs_realized_by_group(
    flows: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    approved: np.ndarray,
    groups: pd.Series,
) -> pd.DataFrame:
    """Same comparison per group of approved loans, e.g. per week or per plan length."""
    taken = np.asarray(approved).astype(bool)
    frame = pd.DataFrame(
        {
            "group": np.asarray(groups)[taken],
            "Expected defaults": np.asarray(probability)[taken],
            "Observed defaults": np.asarray(y).astype(int)[taken],
            "Forecast net profit": expected_profit(flows, probability)[taken],
            "Realized net profit": realized_profit(flows, y)[taken],
        }
    )
    table = frame.groupby("group").sum()
    table.insert(0, "Approved", frame.groupby("group").size())
    table.index.name = groups.name
    return table


def error_costs(flows: pd.DataFrame, y: np.ndarray, approved: np.ndarray) -> pd.DataFrame:
    """Decision × outcome in money: the confusion matrix of the policy.

    Amounts are signed as they hit the lender's P&L when the loan is approved
    (profit earned, loss suffered), or as what the decision saved or gave up
    when it is rejected (loss avoided, profit forgone). Only approved loans have
    an outcome in production; the rejected row needs a historical replay.
    """
    taken = np.asarray(approved).astype(bool)
    defaulted = np.asarray(y).astype(int) == 1
    profit = realized_profit(flows, y)
    cells = [
        ("Approved", "Repaid", "Correct", "Profit earned", taken & ~defaulted, profit),
        ("Approved", "Defaulted", "Error", "Loss suffered", taken & defaulted, profit),
        ("Rejected", "Defaulted", "Correct", "Loss avoided", ~taken & defaulted, -profit),
        (
            "Rejected",
            "Repaid",
            "Error",
            "Profit forgone",
            ~taken & ~defaulted,
            -flows["profit_if_repaid"].clip(lower=0).to_numpy(),
        ),
    ]
    return pd.DataFrame(
        [
            {
                "Decision": decision,
                "Outcome": outcome,
                "Result": result,
                "Meaning": meaning,
                "Applications": int(mask.sum()),
                "Amount": float(amount[mask].sum()),
                "Observable in production": decision == "Approved",
            }
            for decision, outcome, result, meaning, mask, amount in cells
        ]
    )


def costly_errors(
    flows: pd.DataFrame, y: np.ndarray, probability: np.ndarray, approved: np.ndarray
) -> pd.DataFrame:
    """Approved loans that defaulted, most expensive first: the errors the lender pays for."""
    taken = np.asarray(approved).astype(bool)
    errors = taken & (np.asarray(y).astype(int) == 1)
    table = pd.DataFrame(
        {
            "amount": flows["amount"].to_numpy(),
            "installments": flows["installments"].to_numpy().astype(int),
            "default_probability": np.asarray(probability),
            "break_even_pd": flows["break_even_pd"].to_numpy(),
            "net_loss": -realized_profit(flows, y),
        },
        index=flows.index,
    )[errors]
    table["margin_to_threshold"] = table["break_even_pd"] - table["default_probability"]
    return table.sort_values("net_loss", ascending=False)


# --------------------------------------------------------------------------- #
# Phase 3 — simulation: needs the outcome of rejected applications too
# --------------------------------------------------------------------------- #
def control_group_estimate(
    flows: pd.DataFrame,
    y: np.ndarray,
    approved: np.ndarray,
    share: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate the value of refusals as a lender would: approve a random share of them anyway.

    The control loans are a random sample of the rejected applications, so their
    average loss and profit, scaled to every rejection, estimate what refusing
    saved and gave up. The last column is the true value, which only a
    historical replay with labels for everyone can show.
    """
    if not 0 < share <= 1:
        raise ValueError("share must be in (0, 1]")
    taken = np.asarray(approved).astype(bool)
    defaulted = np.asarray(y).astype(int) == 1
    rejected = np.flatnonzero(~taken)
    rng = np.random.default_rng(seed)
    size = max(1, round(share * len(rejected))) if len(rejected) else 0
    control = rng.choice(rejected, size=size, replace=False)
    scale = len(rejected) / size if size else 0.0

    loss = np.where(defaulted, flows["credit_loss"], 0.0)
    forgone = np.where(defaulted, 0.0, flows["profit_if_repaid"].clip(lower=0))
    control_profit = realized_profit(flows, y)[control].sum()
    return pd.DataFrame(
        {
            "Estimated from control group": [
                loss[control].sum() * scale,
                forgone[control].sum() * scale,
                -control_profit * scale,
            ],
            "True value (replay only)": [
                loss[rejected].sum(),
                forgone[rejected].sum(),
                -realized_profit(flows, y)[rejected].sum(),
            ],
            "Cost of the control group": [np.nan, np.nan, -control_profit],
        },
        index=["Losses avoided", "Profit forgone", "Net value of refusals"],
    ).rename_axis(f"{size} control loans out of {len(rejected)} rejections")


APPROVE_ALL = "Approve all (no model)"
SCORE_RULE = "Credit score rule"


def best_score_cutoff(flows: pd.DataFrame, y: np.ndarray, score: pd.Series) -> float:
    """Most profitable 'approve when score >= cutoff' rule: the no-model baseline."""
    profit = realized_profit(flows, y)
    values = score.to_numpy(dtype=float)
    candidates = np.unique(np.quantile(values, np.linspace(0, 1, 101)))
    totals = [profit[values >= cutoff].sum() for cutoff in candidates]
    return float(candidates[int(np.argmax(totals))])


def approval_strategies(
    flows: pd.DataFrame,
    probability: np.ndarray,
    *,
    score: pd.Series,
    score_cutoff: float,
    statistical_threshold: float,
    profit_threshold: float,
) -> dict[str, np.ndarray]:
    """Decisions to compare. A loan is approved when its default probability is low enough."""
    probability = np.asarray(probability)
    return {
        APPROVE_ALL: np.ones(len(probability), dtype=bool),
        SCORE_RULE: score.to_numpy(dtype=float) >= score_cutoff,
        "Notebook 06 threshold": probability < statistical_threshold,
        "Profit-optimal threshold": probability < profit_threshold,
        "Expected profit > 0": probability < flows["break_even_pd"].to_numpy(),
    }


def compare_strategies(
    flows: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    strategies: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """One P&L row per strategy, plus the oracle that approves exactly the profitable loans."""
    oracle = realized_profit(flows, y) > 0
    rows = {
        name: portfolio_pnl(flows, y, approved, probability)
        for name, approved in {**strategies, "Perfect information": oracle}.items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    net_profit = table["Net profit"]
    baseline = float(net_profit[APPROVE_ALL])
    perfect = float(net_profit["Perfect information"])
    table["Gain vs approve all"] = table["Net profit"] - baseline
    if SCORE_RULE in table.index:
        table["Gain vs credit score rule"] = table["Net profit"] - float(net_profit[SCORE_RULE])
    table["Share of perfect gain"] = table["Gain vs approve all"] / (perfect - baseline)
    log = logger.bind(pipeline="evaluation.business_value")
    for name, row in table.iterrows():
        log.info(
            "Strategy={} approval_rate={:.3f} net_profit={:,.0f} gain_vs_approve_all={:,.0f}",
            name,
            row["Approval rate"],
            row["Net profit"],
            row["Gain vs approve all"],
        )
    return table


def profit_curve(
    flows: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """P&L when approving every application with probability < threshold."""
    thresholds = np.linspace(0, 1, 101) if thresholds is None else thresholds
    probability = np.asarray(probability)
    rows = [
        {"Threshold": float(t), **portfolio_pnl(flows, y, probability < t, probability)}
        for t in thresholds
    ]
    return pd.DataFrame(rows).set_index("Threshold")


def best_threshold(curve: pd.DataFrame) -> float:
    """Threshold with the highest net profit; ties go to the lowest (more prudent) one."""
    return float(curve["Net profit"].idxmax())


def profit_by_risk_group(
    flows: pd.DataFrame, y: np.ndarray, probability: np.ndarray, n_groups: int = 10
) -> pd.DataFrame:
    """Where the money is made or lost: group 1 holds the lowest predicted risks."""
    probability = np.asarray(probability)
    ranks = pd.Series(probability).rank(method="first").to_numpy()
    groups = pd.qcut(ranks, n_groups, labels=range(1, n_groups + 1))
    frame = pd.DataFrame(
        {
            "Risk group": groups,
            "probability": probability,
            "default": np.asarray(y).astype(int),
            "break_even_pd": flows["break_even_pd"].to_numpy(),
            "profit": realized_profit(flows, y),
        }
    )
    table = frame.groupby("Risk group", observed=True).agg(
        Applications=("profit", "size"),
        Mean_probability=("probability", "mean"),
        Observed_default_rate=("default", "mean"),
        Mean_break_even_pd=("break_even_pd", "mean"),
        Net_profit=("profit", "sum"),
    )
    table["Profit per application"] = table["Net_profit"] / table["Applications"]
    return table


def bootstrap_net_profit(
    flows: pd.DataFrame,
    y: np.ndarray,
    strategies: Mapping[str, np.ndarray],
    n_samples: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Net profit of each strategy on resampled portfolios (same resample for all)."""
    profit = realized_profit(flows, y)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(profit), size=(n_samples, len(profit)))
    return pd.DataFrame(
        {
            name: (profit * np.asarray(approved, dtype=float))[samples].sum(axis=1)
            for name, approved in strategies.items()
        }
    )


def bootstrap_summary(samples: pd.DataFrame, baseline: str = SCORE_RULE) -> pd.DataFrame:
    """Mean, 90% interval, chance of losing money and chance of beating the baseline."""
    return pd.DataFrame(
        {
            "Mean net profit": samples.mean(),
            "5% quantile": samples.quantile(0.05),
            "95% quantile": samples.quantile(0.95),
            "P(net profit < 0)": samples.lt(0).mean(),
            f"P(beats {baseline.lower()})": samples.gt(samples[baseline], axis=0).mean(),
        }
    )


def sensitivity_grid(
    frame: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    config: BusinessConfig,
    *,
    row_parameter: str,
    row_values: list[float],
    column_parameter: str,
    column_values: list[float],
) -> pd.DataFrame:
    """Net profit of the expected-profit rule for each pair of assumptions.

    The rule re-derives its break-even PD from each pair, so the grid answers:
    under which economics does lending with this model still make money?
    """
    probability = np.asarray(probability)
    grid = pd.DataFrame(index=row_values, columns=column_values, dtype=float)
    for row in row_values:
        for column in column_values:
            scenario = config.model_copy(update={row_parameter: row, column_parameter: column})
            flows = loan_cash_flows(frame, scenario)
            approved = probability < flows["break_even_pd"].to_numpy()
            grid.loc[row, column] = realized_profit(flows, y)[approved].sum()
    grid.index.name, grid.columns.name = row_parameter, column_parameter
    return grid
