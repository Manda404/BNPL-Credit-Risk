"""What the chat app shows under an answer (sprint S17): every tool call behind it,
with its source, model version, SQL query, table or chart. Nothing is recomputed:
each item is a tool output as the agent read it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bnpl_credit_risk.agent.llm import Answer


@dataclass
class Step:
    agent: str
    tool: str
    arguments: dict[str, Any]
    source: str | None = None
    model_version: str | None = None
    sql: str | None = None
    table: pd.DataFrame | None = None
    chart: str | None = None  # image path
    error: str | None = None
    ref: str | None = None  # what make_chart calls this result


def _table(data: Any) -> pd.DataFrame | None:
    if isinstance(data, dict) and {"columns", "rows"} <= data.keys():
        return pd.DataFrame(data["rows"], columns=data["columns"])
    if isinstance(data, dict) and isinstance(data.get("figures"), list):
        return pd.DataFrame(data["figures"])
    if isinstance(data, list) and data and all(isinstance(row, dict) for row in data):
        return pd.DataFrame(data)
    return None


def _step(agent: str, tool: str, arguments: dict[str, Any], output: str, failed: bool) -> Step:
    if failed:
        return Step(agent, tool, arguments, error=output)
    result = json.loads(output)
    data = result["data"]
    return Step(
        agent,
        tool,
        arguments,
        source=result.get("source"),
        model_version=result.get("model_version"),
        sql=result.get("sql"),
        table=_table(data),
        chart=data.get("path") if tool == "make_chart" else None,
    )


def answer_steps(answer: Answer, agent: str = "orchestrator") -> list[Step]:
    """The tool calls behind `answer`, the specialists' own calls in place of the
    orchestrator's `ask_*` calls."""
    steps = []
    for call in answer.tool_calls:
        if call["tool"].startswith("ask_") and not call["is_error"]:
            specialist = call["tool"].removeprefix("ask_")
            for inner in json.loads(call["output"])["data"]["tool_results"]:
                step = _step(
                    specialist,
                    inner["tool"],
                    inner.get("input", {}),
                    inner["output"],
                    inner["is_error"],
                )
                step.ref = inner.get("ref")
                steps.append(step)
        else:
            steps.append(
                _step(agent, call["tool"], call["input"], call["output"], call["is_error"])
            )
    return steps
