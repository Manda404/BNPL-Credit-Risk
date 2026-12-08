"""Views that check the calendar gap from several angles (notebook 01).

The monthly bar chart shows that whole months are empty. These views check
that the gap is in the source rather than introduced by cleaning, look at it
day by day, and compare the two observed periods.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bnpl_credit_risk.visualization.eda import COLORS

GAP_COLOR = "#EEF0F3"
PERIOD_COLORS = (COLORS["main"], COLORS["accent"], COLORS["paid"], COLORS["default"])


def observed_periods(
    dates: pd.Series, min_gap_days: int = 31
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous date blocks separated by more than `min_gap_days` without records."""
    days = pd.DatetimeIndex(
        pd.to_datetime(dates, errors="coerce").dropna().dt.normalize().sort_values().unique()
    )
    if len(days) == 0:
        return []
    breaks = np.flatnonzero(np.diff(days) > pd.Timedelta(days=min_gap_days))
    starts = [days[0], *days[breaks + 1]]
    ends = [*days[breaks], days[-1]]
    return list(zip(starts, ends, strict=True))


def period_labels(dates: pd.Series, min_gap_days: int = 31) -> pd.Series:
    """Label each row with its observed period, e.g. 'Jan 2023 – Jun 2023'."""
    parsed = pd.to_datetime(dates, errors="coerce").dt.normalize()
    labels = pd.Series(pd.NA, index=dates.index, dtype="string")
    for start, end in observed_periods(parsed, min_gap_days):
        label = f"{start:%b %Y} – {end:%b %Y}"
        labels[parsed.between(start, end)] = label
    return labels


def period_summary(
    df: pd.DataFrame, date_column: str, target_column: str, min_gap_days: int = 31
) -> pd.DataFrame:
    """Rows, first and last day, calendar coverage and default rate per period."""
    dates = pd.to_datetime(df[date_column], errors="coerce").dt.normalize()
    labels = period_labels(df[date_column], min_gap_days)
    rows = []
    for (start, end), (label, frame) in zip(
        observed_periods(dates, min_gap_days),
        df.groupby(labels, sort=False),
        strict=True,
    ):
        period_dates = dates.loc[frame.index]
        calendar_days = (end - start).days + 1
        rows.append(
            {
                "period": label,
                "first_day": start.date(),
                "last_day": end.date(),
                "applications": len(frame),
                "calendar_days": calendar_days,
                "days_with_applications": period_dates.nunique(),
                "applications_per_day": len(frame) / calendar_days,
                "default_rate": float(frame[target_column].mean()),
            }
        )
    summary = pd.DataFrame(rows).set_index("period")
    gaps = [
        (later - earlier).days - 1
        for (_, earlier), (later, _) in zip(
            observed_periods(dates, min_gap_days)[:-1],
            observed_periods(dates, min_gap_days)[1:],
            strict=True,
        )
    ]
    summary["empty_days_after"] = [*gaps, 0]
    return summary


def _shade_gaps(ax: Axes, dates: pd.Series, min_gap_days: int = 31) -> None:
    periods = observed_periods(dates, min_gap_days)
    for (_, end), (start, _) in zip(periods[:-1], periods[1:], strict=True):
        # Matplotlib accepts datetimes on a date axis; its stubs only declare floats.
        ax.axvspan(end + pd.Timedelta(days=1), start, color=GAP_COLOR, zorder=0)  # type: ignore[arg-type]
        ax.text(
            end + (start - end) / 2,  # type: ignore[arg-type]
            0.5,
            f"No records\n{(start - end).days - 1} days",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
        )


def plot_raw_vs_clean_monthly(raw_monthly: pd.Series, clean_monthly: pd.Series) -> Figure:
    """Same monthly counts before and after cleaning: cleaning did not create the gap."""
    calendar = pd.PeriodIndex(raw_monthly.index.union(clean_monthly.index))
    raw = raw_monthly.reindex(calendar, fill_value=0)
    clean = clean_monthly.reindex(calendar, fill_value=0)
    positions = np.arange(len(calendar))
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(positions - 0.2, raw, width=0.4, color="#B4B2A9", label="Raw file")
    ax.bar(positions + 0.2, clean, width=0.4, color=COLORS["main"], label="After cleaning")
    ax.set_xticks(positions[::2], labels=calendar[::2].strftime("%b %Y"), rotation=35, ha="right")
    removed = int(raw.sum() - clean.sum())
    ax.set(
        title=f"Raw file vs cleaned rows per month ({removed} rows removed by cleaning)",
        ylabel="Applications",
    )
    ax.legend(frameon=False, loc="upper center", ncols=2)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_daily_applications(df: pd.DataFrame, date_column: str) -> Figure:
    """Day-by-day counts with a 7-day mean: the edges of the gap are exact days."""
    dates = pd.to_datetime(df[date_column], errors="coerce").dropna().dt.normalize()
    daily = dates.value_counts().sort_index()
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(calendar, fill_value=0)
    observed = daily.where(daily.gt(0))
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(daily.index, daily, width=1.0, color=COLORS["main"], alpha=0.35, label="Per day")
    ax.plot(
        observed.index,
        observed.rolling(7, min_periods=1).mean(),
        color=COLORS["main"],
        linewidth=1.6,
        label="7-day mean",
    )
    _shade_gaps(ax, dates)
    ax.set(title="Applications per day", ylabel="Applications")
    ax.legend(frameon=False, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_calendar_heatmap(monthly_counts: pd.Series) -> Figure:
    """Year × month grid of counts; empty months show 0 explicitly."""
    frame = monthly_counts.rename("count").to_frame()
    months = pd.PeriodIndex(monthly_counts.index)
    frame["year"] = months.year
    frame["month"] = months.month
    grid = frame.pivot(index="year", columns="month", values="count").reindex(columns=range(1, 13))
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.7 * len(grid)))
    image = ax.imshow(grid.fillna(0).to_numpy(), cmap="Blues", aspect="auto", vmin=0)
    for (row, column), value in np.ndenumerate(grid.to_numpy()):
        if np.isnan(value):
            continue
        ax.text(
            column,
            row,
            f"{int(value)}",
            ha="center",
            va="center",
            color="white" if value > grid.max().max() * 0.6 else "#2C2C2A",
            fontweight="bold" if value == 0 else "normal",
        )
    ax.set_xticks(
        range(12), labels=pd.date_range("2000-01-01", periods=12, freq="MS").strftime("%b")
    )
    ax.set_yticks(range(len(grid)), labels=grid.index.astype(str))
    ax.set_title("Applications by year and month")
    fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_id_vs_date(df: pd.DataFrame, id_column: str, date_column: str) -> Figure:
    """Record ID against transaction date.

    If IDs were assigned in time order, points would rise from left to right.
    A uniform cloud means IDs are unrelated to dates, a common sign of a
    generated or reshuffled extract rather than a chronological export.
    """
    dates = pd.to_datetime(df[date_column], errors="coerce")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.scatter(dates, df[id_column], s=3, alpha=0.35, color=COLORS["main"], linewidths=0)
    _shade_gaps(ax, dates.dropna())
    ax.set(title="Record ID vs transaction date", ylabel=id_column)
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_period_profile(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    numeric_features: list[str],
) -> Figure:
    """Monthly default rate, then each numeric feature split by observed period.

    Similar distributions on both sides of the gap mean the two blocks describe
    the same population; a clear shift would make the gap matter for modeling.
    """
    labels = period_labels(df[date_column])
    periods = list(dict.fromkeys(labels.dropna()))
    months = pd.to_datetime(df[date_column], errors="coerce").dt.to_period("M")
    panels = 1 + len(numeric_features)
    fig, axes = plt.subplots(1, panels, figsize=(3.4 * panels + 2, 3.6))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    for index, period in enumerate(periods):
        rate = df[labels.eq(period)].groupby(months[labels.eq(period)])[target_column].mean()
        ax.plot(
            pd.PeriodIndex(rate.index).to_timestamp(),
            rate.to_numpy(),
            marker="o",
            color=PERIOD_COLORS[index % len(PERIOD_COLORS)],
            label=period,
        )
    ax.axhline(df[target_column].mean(), color="#888780", linestyle="--", linewidth=1)
    ax.set(title="Default rate per month", ylabel="Default rate")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(frameon=False, fontsize=8)

    for ax, feature in zip(axes[1:], numeric_features, strict=True):
        groups = [df.loc[labels.eq(period), feature].dropna() for period in periods]
        box = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=0.6)
        for index, patch in enumerate(box["boxes"]):
            patch.set_facecolor(PERIOD_COLORS[index % len(PERIOD_COLORS)])
            patch.set_alpha(0.55)
        ax.set_xticks(
            range(1, len(periods) + 1),
            labels=[period.replace(" – ", "\n– ") for period in periods],
            fontsize=8,
        )
        ax.set_title(feature)
    fig.suptitle("Do the two observed periods describe the same population?")
    fig.tight_layout()
    plt.close(fig)
    return fig
