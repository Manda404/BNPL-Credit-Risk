"""Chart templates of the visualisation agent (sprint S14): each draws exactly the
values of the tool result it is given, and nothing else."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bnpl_credit_risk.agent.viz_agent import BINS, chart_data, chart_tool, draw

PDS = [0.05, 0.12, 0.3, 0.31, 0.44, 0.62, 0.71, 0.08]
RESULTS = {
    "r1": {
        "agent": "sql_agent",
        "tool": "run_select",
        "data": {
            "columns": ["application_id", "pd"],
            "rows": [[i, p] for i, p in enumerate(PDS)],
            "truncated": False,
        },
    },
    "r2": {
        "agent": "decision_agent",
        "tool": "simulate_campaign",
        "data": {"figures": {"sensitivity": {"0.3": 4544.6, "0.05": 682.43, "0.15": 2227.3}}},
    },
    "r3": {
        "agent": "explain_agent",
        "tool": "explain_application",
        "data": {
            "shap_contributions": [
                {"rank": 1, "feature": "credit_score", "feature_value": 449, "contribution": 1.2},
                {
                    "rank": 2,
                    "feature": "monthly_income",
                    "feature_value": 60987,
                    "contribution": -0.27,
                },
            ]
        },
    },
    "r4": {
        "agent": "decision_agent",
        "tool": "segment_analysis",
        "data": {
            "figures": [
                {"country": "India", "applications": 166, "average_pd": 0.41},
                {"country": "UK", "applications": 170, "average_pd": 0.38},
            ]
        },
    },
}


def run(kind: str, ref: str, tmp_path: Path, column: str = "") -> dict:
    tool = chart_tool(RESULTS, tmp_path)
    data = tool.run(kind=kind, ref=ref, column=column, title="t").data
    assert Path(data["path"]).is_file()
    return data


def test_pd_distribution_counts_every_row(tmp_path) -> None:
    data = run("pd_distribution", "r1", tmp_path)

    counts, _ = np.histogram(PDS, bins=BINS)
    assert [b["rows"] for b in data["values"]["bins"]] == counts.tolist()
    points = chart_data("pd_distribution", "run_select", RESULTS["r1"]["data"], "")
    heights = [p.get_height() for p in draw("pd_distribution", points, "t").axes[0].patches]
    assert heights == counts.tolist()


def test_gain_vs_uplift_draws_the_sensitivity(tmp_path) -> None:
    data = run("gain_vs_uplift", "r2", tmp_path)

    assert data["values"] == [
        {"label": 0.05, "value": 682.43},
        {"label": 0.15, "value": 2227.3},
        {"label": 0.3, "value": 4544.6},
    ]
    points = chart_data("gain_vs_uplift", "simulate_campaign", RESULTS["r2"]["data"], "")
    line = draw("gain_vs_uplift", points, "t").axes[0].lines[0]
    assert line.get_ydata().tolist() == [682.43, 2227.3, 4544.6]


def test_top_reasons_draws_the_shap_contributions(tmp_path) -> None:
    data = run("top_reasons", "r3", tmp_path)

    assert [(v["label"], v["value"]) for v in data["values"]] == [
        ("credit_score", 1.2),
        ("monthly_income", -0.27),
    ]
    points = chart_data("top_reasons", "explain_application", RESULTS["r3"]["data"], "")
    widths = sorted(p.get_width() for p in draw("top_reasons", points, "t").axes[0].patches)
    assert widths == [-0.27, 1.2]


def test_segment_comparison_draws_the_chosen_column_by_group(tmp_path) -> None:
    data = run("segment_comparison", "r4", tmp_path, column="average_pd")

    assert [(v["label"], v["value"]) for v in data["values"]] == [("India", 0.41), ("UK", 0.38)]


def test_a_chart_only_draws_a_result_a_specialist_returned(tmp_path) -> None:
    with pytest.raises(ValueError, match="only draws a result a specialist returned"):
        run("gain_vs_uplift", "r9", tmp_path)


def test_a_template_refuses_a_result_of_another_tool(tmp_path) -> None:
    with pytest.raises(ValueError, match="draws a result of"):
        run("gain_vs_uplift", "r1", tmp_path)
    with pytest.raises(ValueError, match="No column"):
        run("segment_comparison", "r4", tmp_path, column="expected_gain")
