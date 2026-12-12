"""Visualisation: charts drawn only from what the other agents returned (sprint S14).

Every tool result of a specialist gets a reference (r1, r2...) in the orchestrator's
session. `make_chart` takes a template and a reference, never values: a chart can
only show data a specialist's tool returned, and its result lists the values it
drew so the answer can be checked. Templates only (decision Q7): no generated code.

Templates and the results they read:
- pd_distribution: a numeric column of `run_select` rows (PD by default), as a histogram.
- gain_vs_uplift: the sensitivity of `simulate_campaign`.
- top_reasons: SHAP contributions of `explain_application`, or an importance column
  of `global_drivers`.
- segment_comparison: one numeric column per group, from `segment_analysis` or
  `run_select` rows.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from bnpl_credit_risk.agent.tools import Tool, ToolResult  # noqa: E402
from bnpl_credit_risk.visualization.eda import COLORS, save_and_close  # noqa: E402

TEMPLATES = ("pd_distribution", "gain_vs_uplift", "top_reasons", "segment_comparison")
SOURCES = {
    "pd_distribution": ("run_select",),
    "gain_vs_uplift": ("simulate_campaign",),
    "top_reasons": ("explain_application", "global_drivers"),
    "segment_comparison": ("segment_analysis", "run_select"),
}
BINS = 20


def _rows(data: Any) -> pd.DataFrame:
    """`run_select` rows, or the records of `segment_analysis`, as a frame."""
    if isinstance(data, dict) and "rows" in data:
        return pd.DataFrame(data["rows"], columns=data["columns"])
    return pd.DataFrame(data["figures"])


def chart_data(kind: str, tool: str, data: Any, column: str) -> pd.DataFrame:
    """The (label, value) pairs a template draws from one tool result."""
    if tool not in SOURCES[kind]:
        raise ValueError(f"{kind} draws a result of {list(SOURCES[kind])}, not of {tool}")
    if kind == "gain_vs_uplift":
        sensitivity = data["figures"]["sensitivity"]
        return pd.DataFrame(
            {"label": [float(k) for k in sensitivity], "value": list(sensitivity.values())}
        ).sort_values("label")
    if kind == "top_reasons":
        if tool == "explain_application":
            rows = pd.DataFrame(data["shap_contributions"])
            return pd.DataFrame({"label": rows["feature"], "value": rows["contribution"]})
        rows = pd.DataFrame(data["importance"])
        value = column or "mean_abs_shap"
        return pd.DataFrame({"label": rows["feature"], "value": rows[value]}).sort_values(
            "value", ascending=False
        )
    frame = _rows(data)
    value = column or ("pd" if kind == "pd_distribution" else "")
    if value not in frame.columns:
        raise ValueError(f"No column {value!r}; the result has {list(frame.columns)}")
    numbers = pd.to_numeric(frame[value], errors="coerce")
    if numbers.isna().any():
        raise ValueError(f"Column {value!r} is not numeric")
    if kind == "pd_distribution":
        return pd.DataFrame({"label": range(len(numbers)), "value": numbers})
    groups = [
        c for c in frame.columns if c != value and not pd.api.types.is_numeric_dtype(frame[c])
    ]
    labels = (
        frame[groups].astype(str).agg(" · ".join, axis=1) if groups else frame.index.astype(str)
    )
    return pd.DataFrame({"label": labels, "value": numbers})


def draw(kind: str, points: pd.DataFrame, title: str) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if kind == "pd_distribution":
        ax.hist(points["value"], bins=BINS, color=COLORS["main"], edgecolor="white")
        ax.set(xlabel="Value", ylabel="Rows")
    elif kind == "gain_vs_uplift":
        ax.plot(points["label"], points["value"], marker="o", color=COLORS["main"])
        ax.axhline(0, color="#888780", linewidth=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(xlabel="Assumed uplift (relative PD cut)", ylabel="Expected gain")
    else:
        ordered = points.iloc[::-1]  # largest at the top
        colors = [COLORS["default"] if v > 0 else COLORS["paid"] for v in ordered["value"]]
        if kind == "segment_comparison":
            colors = [COLORS["main"]] * len(ordered)
        ax.barh(ordered["label"].astype(str), ordered["value"], color=colors)
        ax.axvline(0, color="#888780", linewidth=1)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def chart_tool(store: dict[str, dict[str, Any]], directory: Path) -> Tool:
    """`make_chart`, drawing results of `store` (reference -> {agent, tool, data})."""

    def make_chart(kind: str, ref: str, column: str, title: str) -> ToolResult:
        if ref not in store:
            raise ValueError(
                f"No tool result {ref!r}: a chart only draws a result a specialist returned "
                f"({sorted(store) or 'none yet'})"
            )
        result = store[ref]
        points = chart_data(kind, result["tool"], result["data"], column)
        path = save_and_close(
            draw(kind, points, title), directory / f"{kind}_{uuid.uuid4().hex[:8]}.png"
        )
        if kind == "pd_distribution":
            counts, edges = np.histogram(points["value"], bins=BINS)  # what ax.hist draws
            drawn: Any = {
                "rows": len(points),
                "bins": [
                    {"from": float(a), "to": float(b), "rows": int(n)}
                    for a, b, n in zip(edges[:-1], edges[1:], counts, strict=True)
                ],
            }
        else:
            drawn = points.to_dict("records")
        source = f"{ref}: {result['tool']} of {result['agent']}"
        return ToolResult(data={"path": str(path), "kind": kind, "values": drawn}, source=source)

    return Tool(
        name="make_chart",
        description=(
            "Draw a chart from one earlier tool result, given by its reference (ref, e.g. r2). "
            "Templates: pd_distribution (histogram of a numeric column of run_select rows, pd "
            "by default), gain_vs_uplift (simulate_campaign), top_reasons (explain_application, "
            "or global_drivers with an importance column), segment_comparison (one numeric "
            "column of segment_analysis or run_select rows, by group). `column` empty: the "
            "template's default. Returns the image path and the values drawn."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": list(TEMPLATES)},
                "ref": {"type": "string"},
                "column": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": ["kind", "ref", "column", "title"],
            "additionalProperties": False,
        },
        run=make_chart,
    )
