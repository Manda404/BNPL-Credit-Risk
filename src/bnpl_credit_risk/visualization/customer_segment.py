"""Training-set plots for the customer segment leakage investigation."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


@dataclass(frozen=True)
class CustomerSegmentAnalysis:
    """Compare segment labels with outcomes and recorded risk indicators."""

    target_column: str
    segment_order: tuple[str, ...]
    segment_column: str = "customer_segment"

    def default_by_segment(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Figure]:
        segment = self.segment_column
        target = self.target_column
        segment_order = self.segment_order
        segment_summary = df.groupby(segment, dropna=False).agg(
            applications=(target, "size"),
            labeled_applications=(target, "count"),
            defaults=(target, "sum"),
            default_rate=(target, "mean"),
        )
        segment_summary["default_rate_pct"] = 100 * segment_summary.pop("default_rate")
        segment_labels = segment_summary.rename(
            index=lambda label: label if pd.notna(label) else "Missing"
        )
        segment_labels = segment_labels.reindex(
            [label for label in [*segment_order, "Missing"] if label in segment_labels.index]
        )
        baseline_pct = 100 * df[target].mean()

        fig, (ax_count, ax_rate) = plt.subplots(1, 2, figsize=(11, 4))
        counts = ax_count.bar(segment_labels.index, segment_labels["applications"], color="#4477AA")
        ax_count.bar_label(
            counts, labels=[f"{count:,}" for count in segment_labels["applications"]]
        )
        ax_count.set(title="Applications by segment", ylabel="Applications")
        ax_count.margins(y=0.15)

        rates = ax_rate.bar(
            segment_labels.index, segment_labels["default_rate_pct"], color="#AA4466"
        )
        ax_rate.bar_label(
            rates,
            labels=[
                f"{rate:.1f}%" if pd.notna(rate) else "n/a"
                for rate in segment_labels["default_rate_pct"]
            ],
        )
        ax_rate.axhline(
            baseline_pct, color="0.35", linestyle="--", label=f"Train average ({baseline_pct:.1f}%)"
        )
        ax_rate.set(title="Default rate by segment", ylabel="Observed default rate")
        ax_rate.yaxis.set_major_formatter(PercentFormatter())
        ax_rate.margins(y=0.15)
        ax_rate.legend()
        fig.tight_layout()
        plt.close(fig)
        return segment_summary.round(2), fig

    def score_overlap(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, Figure]:
        segment = self.segment_column
        segment_order = self.segment_order
        segment_scores = df[[segment, "risk_score"]].dropna()
        summary = segment_scores.groupby(segment)["risk_score"].agg(
            ["size", "min", "median", "max"]
        )
        segments_per_score = segment_scores.groupby("risk_score")[segment].nunique()
        shared_scores = segments_per_score[segments_per_score.gt(1)].index
        shared_score_rows = segment_scores["risk_score"].isin(shared_scores)
        overlap = pd.Series(
            {
                "Complete segment and score pairs": len(segment_scores),
                "Distinct risk scores": len(segments_per_score),
                "Scores shared across segments": len(shared_scores),
                "Complete rows with a shared score": int(shared_score_rows.sum()),
            },
            name="Count",
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.boxplot(
            [
                segment_scores.loc[segment_scores[segment].eq(label), "risk_score"]
                for label in segment_order
            ],
            vert=False,
            whis=(0, 100),
        )
        ax.set_yticks(range(1, len(segment_order) + 1), labels=segment_order)
        ax.set(
            title="Recorded risk score by customer segment",
            xlabel="Risk score (whiskers show observed minimum and maximum)",
            ylabel="Customer segment",
        )
        fig.tight_layout()
        plt.close(fig)
        return summary.round(2), overlap, fig

    def default_by_score_band(self, df: pd.DataFrame) -> Figure | None:
        segment = self.segment_column
        target = self.target_column
        segment_order = self.segment_order
        band_data = df[[segment, "risk_score", target]].dropna().copy()
        band_data["score_band"] = pd.qcut(band_data["risk_score"], q=5, duplicates="drop")
        band_summary = band_data.groupby(["score_band", segment], observed=True)[target].agg(
            rate="mean",
            applications="size",
        )
        band_rates = band_summary["rate"].unstack().reindex(columns=segment_order)
        band_counts = band_summary["applications"].unstack().reindex_like(band_rates)

        if band_rates.empty:
            return None
        fig, ax = plt.subplots(figsize=(9, 5))
        heatmap = ax.imshow(band_rates.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(heatmap, ax=ax, label="Observed default rate", format=PercentFormatter(xmax=1))
        ax.set_xticks(range(len(band_rates.columns)), labels=band_rates.columns)
        ax.set_yticks(range(len(band_rates.index)), labels=band_rates.index.astype(str))
        for row, (rates, counts) in enumerate(
            zip(band_rates.to_numpy(), band_counts.to_numpy(), strict=True)
        ):
            for column, (rate, count) in enumerate(zip(rates, counts, strict=True)):
                if pd.notna(rate):
                    ax.text(
                        column,
                        row,
                        f"{rate:.1%}\n(n={count:,.0f})",
                        ha="center",
                        va="center",
                        color="white" if rate >= 0.6 else "black",
                    )
        ax.set(
            title="Default rates within risk-score bands",
            xlabel="Customer segment",
            ylabel="Recorded risk-score band",
        )
        ax.tick_params(axis="y", labelrotation=0)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def default_by_repayment(self, df: pd.DataFrame) -> Figure:
        segment = self.segment_column
        target = self.target_column
        segment_order = self.segment_order
        repayment_indicators = {
            "missed_payments": "Missed payments",
            "repayment_delay_days": "Repayment delay",
        }
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

        for ax, (feature, label) in zip(axes, repayment_indicators.items(), strict=True):
            repayment = df[[segment, target, feature]].dropna().copy()
            repayment["event_recorded"] = repayment[feature].gt(0)
            repayment_summary = repayment.groupby([segment, "event_recorded"], observed=True)[
                target
            ].agg(
                default_rate="mean",
                applications="size",
            )
            for recorded, offset, color in [(False, -0.19, "#4477AA"), (True, 0.19, "#AA4466")]:
                group_index = pd.MultiIndex.from_product([segment_order, [recorded]])
                group = repayment_summary.reindex(group_index)
                bars = ax.bar(
                    [position + offset for position in range(len(segment_order))],
                    group["default_rate"],
                    width=0.36,
                    color=color,
                    label="Recorded" if recorded else "Zero recorded",
                )
                ax.bar_label(
                    bars,
                    labels=[
                        f"{rate:.1%}\n(n={count:,.0f})" if pd.notna(rate) else "—"
                        for rate, count in zip(
                            group["default_rate"], group["applications"], strict=True
                        )
                    ],
                    padding=3,
                    fontsize=8,
                )
            ax.set(title=label, xlabel="Customer segment", ylim=(0, 1))
            ax.set_xticks(range(len(segment_order)), labels=segment_order)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.legend(loc="upper left")

        axes[0].set_ylabel("Observed default rate")
        fig.tight_layout()
        plt.close(fig)
        return fig
