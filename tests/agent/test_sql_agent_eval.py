"""Evaluation of the SQL agent on reference questions (sprint S11).

Calls the Claude API (about 20 questions, a few cents each): it only runs with
BNPL_RUN_AGENT_EVAL=1, on the database of `make db-load && make db-score`:

    BNPL_RUN_AGENT_EVAL=1 poetry run python -m pytest tests/agent -s --no-cov

A question passes when one of the agent's queries returns the same values as the
reference query: the SQL text, column names and order, extra columns and rounding
do not matter. The agent must answer at least 90 % of the questions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from bnpl_credit_risk.agent.sql_agent import ask_sql_agent, sql_tools
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.settings import get_settings, load_config

pytestmark = pytest.mark.skipif(
    os.environ.get("BNPL_RUN_AGENT_EVAL") != "1",
    reason="calls the Claude API: set BNPL_RUN_AGENT_EVAL=1 to run it",
)

QUESTIONS = yaml.safe_load((Path(__file__).parent / "sql_eval.yaml").read_text())
PASS_RATE = 0.90


def frame(data: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(data["rows"], columns=range(len(data["columns"])))


def as_numbers(values: pd.Series) -> np.ndarray | None:
    numbers = pd.to_numeric(
        values.map(lambda v: int(v) if isinstance(v, bool) else v), errors="coerce"
    )
    return None if numbers.isna().any() else numbers.to_numpy(dtype=float)


def same_values(reference: pd.Series, candidate: pd.Series) -> bool:
    """Equal, as numbers (to rounding, or ×100 for a rate given as a percentage) or as text."""
    expected, actual = as_numbers(reference), as_numbers(candidate)
    if expected is not None and actual is not None:
        return any(
            np.allclose(expected * scale, actual, rtol=1e-6, atol=5e-3 * scale)
            for scale in (1, 100)
        )
    return reference.astype(str).tolist() == candidate.astype(str).tolist()


def matches(reference: pd.DataFrame, candidate: pd.DataFrame) -> bool:
    """Every reference column has an equal column in the candidate, row for row,
    whatever the order of the rows."""
    if len(reference) != len(candidate):
        return False
    key = reference.columns[0]
    for column in candidate.columns:  # align the rows on the reference's first column
        ordered = candidate.iloc[candidate[column].astype(str).argsort(kind="stable")]
        expected = reference.iloc[reference[key].astype(str).argsort(kind="stable")]
        expected, ordered = expected.reset_index(drop=True), ordered.reset_index(drop=True)
        if same_values(expected[key], ordered[column]) and all(
            any(same_values(expected[c], ordered[o]) for o in ordered.columns)
            for c in expected.columns
        ):
            return True
    return False


def results(answer) -> list[pd.DataFrame]:
    """What each successful query of the agent returned: it may check its answer with
    a second query."""
    return [
        frame(json.loads(call["output"])["data"])
        for call in answer.tool_calls
        if call["tool"] == "run_select" and not call["is_error"]
    ]


def test_the_sql_agent_answers_the_reference_questions() -> None:
    settings, config = get_settings(), load_config()
    engine = create_db_engine(readonly=True)
    run_select = next(tool for tool in sql_tools(engine) if tool.name == "run_select").run

    failures, cost = [], 0.0
    for item in QUESTIONS:
        reference = frame(run_select(sql=item["sql"]).data)
        answer = ask_sql_agent(item["question"], settings, config, "sql_agent_eval", engine)
        cost += answer.cost_usd or 0.0
        if not any(matches(reference, candidate) for candidate in results(answer)):
            failures.append(item["question"])

    passed = 1 - len(failures) / len(QUESTIONS)
    print(f"\nSQL agent: {passed:.0%} of {len(QUESTIONS)} questions, ${cost:.2f}")
    for question in failures:
        print("  failed:", question)
    assert passed >= PASS_RATE, failures
