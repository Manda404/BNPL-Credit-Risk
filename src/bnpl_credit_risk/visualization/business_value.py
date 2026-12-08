"""Figures for the money view of the credit decisions (notebook 07)."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from bnpl_credit_risk.visualization.eda import COLORS

GAIN, LOSS, NEUTRAL = COLORS["paid"], COLORS["default"], "#888780"
WATERFALL_STEPS = [
    ("Revenue", 1),
    ("Funding cost", -1),
    ("Operating cost", -1),
    ("Credit losses", -1),
]
STRATEGY_COLORS = (NEUTRAL, "#B4B2A9", COLORS["main"], COLORS["accent"], COLORS["paid"], "#2C2C2A")


def _money(currency: str) -> FuncFormatter:
    def format_value(value: float, _position: float | None = None) -> str:
        size = abs(value)
        if size >= 1e6:
            return f"{currency}{value / 1e6:,.1f}M"
        if size >= 1e4:
            return f"{currency}{value / 1e3:,.0f}k"
        if size >= 1e3:
            return f"{currency}{value / 1e3:,.1f}k"
        return f"{currency}{value:,.0f}"

    return FuncFormatter(format_value)


class BusinessValueVisualizer:
    def __init__(self, *, size: tuple[float, float], currency: str) -> None:
        self._size = size
        self._currency = currency

    def profit_curve(
        self,
        development_curve: pd.DataFrame,
        test_curve: pd.DataFrame,
        strategy_table: pd.DataFrame,
    ) -> Figure:
        """Profit per application against approval rate, and the trade-off behind it."""
        fig, axes = plt.subplots(1, 2, figsize=self._size)
        ax = axes[0]
        for curve, label, style in (
            (development_curve, "Development (OOF)", "--"),
            (test_curve, "Test", "-"),
        ):
            ax.plot(
                curve["Approval rate"],
                curve["Profit per application"],
                style,
                color=COLORS["main"],
                label=label,
            )
        for (name, row), color in zip(strategy_table.iterrows(), STRATEGY_COLORS, strict=False):
            ax.scatter(
                row["Approval rate"],
                row["Profit per application"],
                s=60,
                color=color,
                edgecolor="white",
                zorder=3,
                label=name,
            )
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(_money(self._currency))
        ax.set(
            title="Profit per application by approval rate",
            xlabel="Share of applications approved (lowest risk first)",
            ylabel="Net profit per application",
        )
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)

        ax = axes[1]
        ax.plot(
            test_curve.index,
            test_curve["Losses avoided"],
            color=GAIN,
            label="Credit losses avoided",
        )
        ax.plot(
            test_curve.index,
            test_curve["Profit forgone"],
            color=LOSS,
            label="Profit forgone on good customers",
        )
        ax.plot(
            test_curve.index,
            test_curve["Net profit"] - test_curve["Net profit"].iloc[-1],
            color="#2C2C2A",
            linewidth=2,
            label="Gain vs approve all",
        )
        ax.yaxis.set_major_formatter(_money(self._currency))
        ax.set(
            title="Test: what each threshold saves and gives up",
            xlabel="Approve when P(default) < threshold",
            ylabel="Amount",
        )
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def _waterfall(self, ax: Axes, row: Mapping[str, float] | pd.Series, title: str) -> None:
        """Revenue minus each cost, down to net profit."""
        level = 0.0
        for position, (label, sign) in enumerate(WATERFALL_STEPS):
            value = sign * float(row[label])
            ax.bar(position, value, bottom=level, color=GAIN if value >= 0 else LOSS, alpha=0.85)
            level += value
        net = float(row["Net profit"])
        ax.bar(len(WATERFALL_STEPS), net, color=GAIN if net >= 0 else LOSS, edgecolor="#2C2C2A")
        ax.text(
            len(WATERFALL_STEPS),
            net,
            _money(self._currency)(net),
            ha="center",
            va="bottom" if net >= 0 else "top",
            fontweight="bold",
        )
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.set_xticks(
            range(len(WATERFALL_STEPS) + 1),
            labels=["Revenue", "Funding", "Operations", "Credit\nlosses", "Net"],
            fontsize=8,
        )
        ax.set_title(title, fontsize=10)
        ax.yaxis.set_major_formatter(_money(self._currency))
        ax.grid(axis="y", alpha=0.2)

    def campaign_overview(
        self,
        probability: np.ndarray,
        approved: np.ndarray,
        forecast: Mapping[str, float],
        policy: str,
    ) -> Figure:
        """Campaign day: who is approved, and the P&L expected from probabilities alone."""
        fig, axes = plt.subplots(1, 2, figsize=self._size)
        ax = axes[0]
        bins = np.linspace(0, 1, 41)
        taken = np.asarray(approved).astype(bool)
        probability = np.asarray(probability)
        # Stacked: the per-loan break-even PD makes both groups meet around 0.1.
        ax.hist(
            [probability[taken], probability[~taken]],
            bins=bins,
            stacked=True,
            color=[GAIN, LOSS],
            alpha=0.85,
            label=["Approved", "Rejected"],
        )
        ax.set(
            title=f"{policy}: {forecast['Approval rate']:.0%} of applications approved",
            xlabel="Predicted probability of default",
            ylabel="Applications",
        )
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        self._waterfall(axes[1], forecast, "Expected P&L of the approved loans (no target yet)")
        fig.tight_layout()
        plt.close(fig)
        return fig

    def forecast_vs_realized(self, by_group: pd.DataFrame) -> Figure:
        """Forecast and realized net profit per group, with expected and observed defaults."""
        fig, axes = plt.subplots(1, 2, figsize=self._size)
        positions = np.arange(len(by_group))
        labels = [str(label) for label in by_group.index]
        for ax, (forecast, realized, title, formatter) in zip(
            axes,
            (
                (
                    "Forecast net profit",
                    "Realized net profit",
                    "Net profit",
                    _money(self._currency),
                ),
                ("Expected defaults", "Observed defaults", "Defaults among approved", None),
            ),
            strict=True,
        ):
            ax.bar(
                positions - 0.2, by_group[forecast], width=0.4, color="#B4B2A9", label="Forecast"
            )
            ax.bar(
                positions + 0.2,
                by_group[realized],
                width=0.4,
                color=COLORS["main"],
                label="Realized",
            )
            ax.axhline(0, color=NEUTRAL, linewidth=1)
            ax.set_xticks(positions, labels=labels, rotation=30, ha="right")
            ax.set(title=title, xlabel=by_group.index.name)
            if formatter is not None:
                ax.yaxis.set_major_formatter(formatter)
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle("Campaign forecast against outcomes, approved loans only")
        fig.tight_layout()
        plt.close(fig)
        return fig

    def money_confusion_matrix(self, errors: pd.DataFrame, *, replay: bool) -> Figure:
        """Decision × outcome, with the number of loans and the money of each cell.

        With replay=False the rejected row is hidden, as it would be in production.
        """
        fig, ax = plt.subplots(figsize=(self._size[0] * 0.55, self._size[1] * 0.8))
        rows, columns = ["Approved", "Rejected"], ["Repaid", "Defaulted"]
        money = _money(self._currency)
        for _, cell in errors.iterrows():
            x, y = columns.index(cell["Outcome"]), rows.index(cell["Decision"])
            hidden = not replay and not cell["Observable in production"]
            color = "#EEF0F3" if hidden else GAIN if cell["Result"] == "Correct" else LOSS
            ax.add_patch(Rectangle((x, y), 1, 1, color=color, alpha=1 if hidden else 0.25))
            text = (
                "Unknown in production:\nrejected customers\nnever get the loan"
                if hidden
                else f"{cell['Meaning']}\n{cell['Applications']} loans\n{money(cell['Amount'])}"
            )
            ax.text(
                x + 0.5,
                y + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=11,
                color=NEUTRAL if hidden else "#2C2C2A",
                fontweight="normal" if hidden else "bold",
            )
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_xticks([0.5, 1.5], labels=[f"Customer {name.lower()}" for name in columns])
        ax.set_yticks([0.5, 1.5], labels=[f"Model: {name.lower()}" for name in rows])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(
            "Model decisions against real outcomes"
            + ("" if replay else " (production view)")
            + "\ngreen: correct decision, red: model error"
        )
        fig.tight_layout()
        plt.close(fig)
        return fig

    def costly_errors(self, errors: pd.DataFrame, label_column: str) -> Figure:
        """Each approved loan that defaulted: its net loss and how close it was to the threshold."""
        fig, axes = plt.subplots(1, 2, figsize=self._size)
        ordered = errors.iloc[::-1]
        money = _money(self._currency)
        labels = [
            f"{label} · {installments}x · {money(amount)}"
            for label, installments, amount in zip(
                ordered[label_column], ordered["installments"], ordered["amount"], strict=True
            )
        ]
        ax = axes[0]
        ax.barh(labels, ordered["net_loss"], color=LOSS, alpha=0.85)
        ax.xaxis.set_major_formatter(_money(self._currency))
        ax.set(
            title=f"{len(errors)} approved loans that defaulted: "
            f"{_money(self._currency)(errors['net_loss'].sum())} lost",
            xlabel="Net loss of the loan",
        )
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.2)

        ax = axes[1]
        ax.scatter(
            errors["default_probability"],
            errors["break_even_pd"],
            s=40 + 160 * errors["net_loss"] / max(errors["net_loss"].max(), 1),
            color=LOSS,
            alpha=0.7,
            edgecolor="white",
        )
        limit = max(errors["break_even_pd"].max(), errors["default_probability"].max()) * 1.15
        ax.plot([0, limit], [0, limit], "--", color=NEUTRAL, label="Probability = break-even PD")
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            title="Were they borderline? (size = loss)",
            xlabel="Predicted probability of default",
            ylabel="Break-even PD of the loan",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def error_costs_by_threshold(
        self, curve: pd.DataFrame, thresholds: Mapping[str, float]
    ) -> Figure:
        """Cost of each kind of error as the approval threshold moves."""
        fig, ax = plt.subplots(figsize=self._size)
        ax.plot(
            curve.index,
            curve["Credit losses"],
            color=LOSS,
            label="Credit losses (approved defaulters)",
        )
        ax.plot(
            curve.index,
            curve["Profit forgone"],
            color=COLORS["accent"],
            label="Profit forgone (rejected good customers)",
        )
        ax.plot(
            curve.index,
            curve["Credit losses"] + curve["Profit forgone"],
            color="#2C2C2A",
            linewidth=2,
            label="Total cost of errors",
        )
        for (name, threshold), color in zip(thresholds.items(), STRATEGY_COLORS[2:], strict=False):
            ax.axvline(threshold, color=color, linestyle="--", linewidth=1.2, label=name)
        ax.yaxis.set_major_formatter(_money(self._currency))
        ax.set(
            title="Test: the two kinds of error cost money in opposite directions",
            xlabel="Approve when P(default) < threshold",
            ylabel="Amount",
            xlim=(0, 0.8),
        )
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def pnl_waterfalls(self, strategy_table: pd.DataFrame, strategies: list[str]) -> Figure:
        """Revenue minus each cost, down to net profit, for each strategy."""
        # Own y-axis per strategy: a loss-making baseline would flatten the others.
        fig, axes = plt.subplots(1, len(strategies), figsize=(self._size[0], self._size[1] * 0.9))
        for ax, name in zip(np.atleast_1d(axes), strategies, strict=True):
            row = strategy_table.T[name]
            self._waterfall(ax, row, f"{name}\napproval {row['Approval rate']:.0%}")
        fig.suptitle("Simulated test P&L by strategy")
        fig.tight_layout()
        plt.close(fig)
        return fig

    def profit_by_risk_group(self, table: pd.DataFrame) -> Figure:
        """Net profit per risk group, with default rate against break-even PD."""
        fig, ax = plt.subplots(figsize=self._size)
        positions = table.index.astype(int)
        ax.bar(
            positions,
            table["Net_profit"],
            color=[GAIN if value >= 0 else LOSS for value in table["Net_profit"]],
            alpha=0.85,
        )
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.yaxis.set_major_formatter(_money(self._currency))
        ax.set(
            title="Test: net profit if every application of the group were approved",
            xlabel="Risk group (1 = lowest predicted risk)",
            ylabel="Net profit of the group",
            xticks=positions,
        )
        rates = ax.twinx()
        rates.plot(
            positions,
            table["Observed_default_rate"],
            "o-",
            color="#2C2C2A",
            label="Observed default rate",
        )
        rates.plot(
            positions,
            table["Mean_break_even_pd"],
            "--",
            color=COLORS["accent"],
            label="Break-even default rate",
        )
        rates.yaxis.set_major_formatter(PercentFormatter(1))
        rates.set_ylabel("Default rate")
        rates.set_ylim(0, max(table["Observed_default_rate"].max(), 0.2) * 1.1)
        rates.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        plt.close(fig)
        return fig

    def bootstrap(self, samples: pd.DataFrame, baseline: str = "Approve all (no model)") -> Figure:
        """Spread of the test net profit if the same policy met another portfolio."""
        fig, axes = plt.subplots(1, 2, figsize=self._size, gridspec_kw={"width_ratios": [1, 2.2]})
        ax = axes[0]
        ax.hist(samples[baseline], bins=40, color=NEUTRAL, alpha=0.8)
        ax.axvline(0, color="#2C2C2A", linewidth=1)
        ax.xaxis.set_major_formatter(_money(self._currency))
        ax.set(title=baseline, xlabel="Net profit", ylabel="Resampled portfolios")
        ax.tick_params(axis="x", rotation=30)

        ax = axes[1]
        others = [name for name in samples if name != baseline]
        for name, color in zip(others, STRATEGY_COLORS[1:], strict=False):
            ax.hist(samples[name], bins=40, color=color, alpha=0.45, label=name)
            ax.axvline(samples[name].quantile(0.05), color=color, linestyle="--", linewidth=1)
        ax.axvline(0, color="#2C2C2A", linewidth=1)
        ax.xaxis.set_major_formatter(_money(self._currency))
        ax.set(title="Rule and model strategies (dashed: 5% worst case)", xlabel="Net profit")
        ax.legend(frameon=False, fontsize=8)
        fig.suptitle("Bootstrap of the test portfolio: how much could the result vary?")
        fig.tight_layout()
        plt.close(fig)
        return fig

    def sensitivity(self, grid: pd.DataFrame, title: str) -> Figure:
        """Heatmap of net profit under alternative business assumptions; red cells lose money."""
        fig, ax = plt.subplots(figsize=(self._size[0] * 0.6, self._size[1]))
        values = grid.to_numpy(dtype=float)
        limit = max(abs(values).max(), 1.0)
        image = ax.imshow(values, cmap="RdYlGn", aspect="auto", vmin=-limit, vmax=limit)
        money = _money(self._currency)
        for (row, column), value in np.ndenumerate(values):
            ax.text(
                column,
                row,
                money(value),
                ha="center",
                va="center",
                color="white" if abs(value) > limit * 0.6 else "#2C2C2A",
            )
        ax.set_xticks(range(grid.shape[1]), labels=[f"{value:g}" for value in grid.columns])
        ax.set_yticks(range(grid.shape[0]), labels=[f"{value:g}" for value in grid.index])
        ax.set(xlabel=grid.columns.name, ylabel=grid.index.name, title=title)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, format=money)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def annual_projection(self, projection: Mapping[str, float]) -> Figure:
        """Yearly gain of the model against its yearly cost."""
        fig, ax = plt.subplots(figsize=(self._size[0] * 0.6, self._size[1] * 0.8))
        labels = list(projection)
        values = list(projection.values())
        ax.barh(labels, values, color=[GAIN if value >= 0 else LOSS for value in values])
        for position, value in enumerate(values):
            ax.text(value, position, f" {_money(self._currency)(value)}", va="center")
        ax.xaxis.set_major_formatter(_money(self._currency))
        ax.axvline(0, color=NEUTRAL, linewidth=1)
        ax.invert_yaxis()
        ax.set_title("Projected over one year")
        fig.tight_layout()
        plt.close(fig)
        return fig
