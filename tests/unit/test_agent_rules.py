"""Rules the explainability and decision agents follow (sprint S12). No model is called."""

from __future__ import annotations

import pytest

from bnpl_credit_risk.agent.decision_agent import ACTIONS, recommend_action
from bnpl_credit_risk.agent.figures import numbers, unsupported_figures


@pytest.mark.parametrize(
    ("pd_", "counterfactual", "action"),
    [
        (0.10, "already_under_threshold", "accept"),
        (0.60, "found", "counter_offer"),
        (0.60, "not_reachable", "reject"),
        (0.29, "found", "manual_review"),  # within the margin, above
        (0.27, "already_under_threshold", "manual_review"),  # within the margin, below
    ],
)
def test_the_action_table(pd_, counterfactual, action) -> None:
    assert recommend_action(pd_, 0.28, counterfactual) == action
    assert action in ACTIONS


def test_numbers_are_read_in_both_conventions() -> None:
    text = "2,166 loans, 41,0 % and 0.4104, 10 345, 50 963,06, 2,166.5 and 0,27591"

    assert [value for _, value, _ in numbers(text)] == [
        2166,
        41.0,
        0.4104,
        10345,
        50963.06,
        2166.5,
        0.27591,
    ]


def test_a_number_after_an_underscore_counts() -> None:
    assert unsupported_figures("5-95 % interval", ['{"gain_5%": 1, "gain_95%": 2}']) == []


OUTPUT = (
    '{"pd": 0.7237937993914155, "threshold": 0.2759, "expected_gain": 2227.300548, "targets": 50}'
)


def test_figures_from_tools_pass_at_the_shown_precision() -> None:
    answer = "PD 72.4 % (threshold 27.6 %), 50 targets, expected gain $2,227.30, or 0.72."

    assert unsupported_figures(answer, [OUTPUT]) == []


def test_a_figure_no_tool_gave_is_flagged() -> None:
    answer = "PD 72.4 %, which is 44.8 points above the threshold."  # a difference of its own

    assert unsupported_figures(answer, [OUTPUT]) == ["44.8"]


def test_a_rounded_figure_is_flagged_when_too_far() -> None:
    assert unsupported_figures("PD 73 %", [OUTPUT]) == ["73"]


def test_small_counts_and_ranks_are_not_checked_but_small_rates_are() -> None:
    assert unsupported_figures("7 merchants; rank 3 of 6", [OUTPUT]) == []
    assert unsupported_figures("a rate of 7 %", [OUTPUT]) == ["7"]


def test_the_question_list_markers_and_code_are_not_figures() -> None:
    answer = "1. Application 8146:\n2. see `SELECT 99`"

    assert unsupported_figures(answer, [OUTPUT], question="Why application 8146?") == []


def test_a_percentage_of_the_question_may_be_written_as_a_fraction() -> None:
    assert unsupported_figures("uplift 0.15", [], question="with a 15 % uplift") == []


def test_a_number_in_a_name_is_not_a_figure() -> None:
    assert unsupported_figures("Found by the SHA-256 of the email, ISO-8601 dates.", []) == []
    assert unsupported_figures("Interval 5-95 %.", ['{"x": 5}']) == ["95"]
