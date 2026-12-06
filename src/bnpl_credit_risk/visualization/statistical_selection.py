"""Visual diagnostics for model-independent feature screening."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from bnpl_credit_risk.features.statistical_selection import StatisticalSelectionResult


def plot_target_association(result: StatisticalSelectionResult) -> Figure:
    evidence = result.screening.dropna(subset=["target_information"]).sort_values(
        "target_information"
    )
    fig, ax = plt.subplots(figsize=(9, max(4, len(evidence) * 0.34)))
    colors = np.where(evidence["decision"].eq("Shortlist"), "#25796E", "#8695A5")
    ax.barh(evidence.index, evidence["target_information"], color=colors)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    ax.set(
        title="Association with observed default", xlabel="Target information captured (in-sample)"
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_temporal_effects(result: StatisticalSelectionResult) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, kind, measure in zip(
        axes,
        ("Numeric", "Categorical"),
        ("Rank-biserial correlation", "Cramér’s V"),
        strict=True,
    ):
        features = result.screening.index[result.screening["type"].eq(kind)]
        effects = result.stability.reindex(features).dropna(how="all")
        positions = np.arange(len(effects))
        for year in effects:
            ax.scatter(effects[year], positions, label=str(year), s=32)
        ax.axvline(0, color="0.6", linewidth=1)
        ax.set_yticks(positions, labels=effects.index)
        ax.invert_yaxis()
        ax.set(title=f"{kind} features", xlabel=measure)
        if not effects.empty:
            ax.legend()
    plt.close(fig)
    return fig


def plot_numeric_redundancy(correlations: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    positions = range(len(correlations))
    ax.set_xticks(positions, labels=correlations.columns, rotation=45, ha="right")
    ax.set_yticks(positions, labels=correlations.index)
    ax.set(title="Redundancy among numeric features")
    fig.colorbar(image, ax=ax, label="Spearman rank correlation")
    plt.close(fig)
    return fig
