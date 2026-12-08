"""EDA plotting functions — reproduce the notebook's Step 3 visualizations as
reusable functions instead of inline cell code.

Every function returns a `matplotlib.figure.Figure` and never calls
`plt.show()`, so the same function works in a notebook (where the figure
auto-displays) and in an automated pipeline (where the caller saves and
closes it via `save_and_close`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

COLORS = {"default": "#E24B4A", "paid": "#1D9E75", "main": "#378ADD", "accent": "#BA7517"}


def save_and_close(fig: Figure, path: str | Path | None) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str = "default_flag",
    save_path: str | Path | None = None,
    *,
    size: tuple[float, float] = (10, 4),
) -> Figure:
    counts = df[target_column].value_counts().sort_index()
    labels = ["Paid on Time", "Defaulted"]
    colors = [COLORS["paid"], COLORS["default"]]

    fig, axes = plt.subplots(1, 2, figsize=size)
    axes[0].pie(counts, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    axes[0].set_title("Default vs Paid — Overall Split", fontweight="bold")
    bars = axes[1].bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values, strict=False):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            fontweight="bold",
        )
    axes[1].set_title("Count of Each Class", fontweight="bold")
    fig.suptitle(f"Target Variable: {target_column}", fontweight="bold")
    fig.tight_layout()
    save_and_close(fig, save_path)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    numeric_columns: list[str],
    save_path: str | Path | None = None,
    *,
    size: tuple[float, float] = (10, 8),
) -> Figure:
    """Pure-matplotlib heatmap (no seaborn dependency) of the lower triangle
    of the correlation matrix, annotated with each coefficient."""
    corr = df[numeric_columns].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    masked = np.ma.masked_where(mask, corr.to_numpy())

    fig, ax = plt.subplots(figsize=size)
    # ``imshow`` defaults to ``aspect='equal'``, which forces a square matrix.
    # Notebook renderers then crop the unused canvas width, making different
    # configured figure sizes appear identical. ``auto`` lets the heatmap use
    # the full configured width and height.
    im = ax.imshow(masked, cmap="RdYlGn_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(numeric_columns)))
    ax.set_yticks(range(len(numeric_columns)))
    ax.set_xticklabels(numeric_columns, rotation=45, ha="right")
    ax.set_yticklabels(numeric_columns)
    for i in range(len(numeric_columns)):
        for j in range(len(numeric_columns)):
            if not mask[i, j]:
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation Heatmap — Numeric Features", fontweight="bold")
    fig.tight_layout()
    save_and_close(fig, save_path)
    return fig
