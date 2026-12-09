"""What every agent shares (sprint S10): a tool call leaves a row in `audit_log` and
a trace in MLflow. The Claude API is replaced by a client that plays back answers."""

from __future__ import annotations

import json
from typing import Any

import pytest
from anthropic.types.beta import BetaMessage
from sqlalchemy import text

from bnpl_credit_risk.agent import Tool, ToolResult, ask, load_prompt
from bnpl_credit_risk.data_platform.db import SCHEMA


class PlaybackClient:
    """Stands in for `anthropic.Anthropic`: returns the given messages in order and
    keeps the requests it received."""

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = [BetaMessage.model_validate(reply) for reply in replies]
        self.requests: list[dict[str, Any]] = []
        self.beta = self
        self.messages = self

    def create(self, **request: Any) -> BetaMessage:
        # The agent keeps appending to its list: keep the messages as they were sent.
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies[len(self.requests) - 1]


def reply(stop_reason: str, *content: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    }


def count_rows(view: str) -> ToolResult:
    if view != "v_portfolio":
        raise ValueError(f"Unknown view {view}")
    return ToolResult(data=1038, source=view, model_version="v1", sql="SELECT count(*) ...")


COUNT_ROWS = Tool(
    name="count_rows",
    description="Number of rows of a view.",
    input_schema={
        "type": "object",
        "properties": {"view": {"type": "string"}},
        "required": ["view"],
        "additionalProperties": False,
    },
    run=count_rows,
)


def ask_with(client, engine, settings, config, view: str = "v_portfolio"):
    return ask(
        "How many applications?",
        agent="test_agent",
        prompt=load_prompt("risk_analyst"),
        tools=[COUNT_ROWS],
        user_name="analyst",
        settings=settings,
        config=config,
        audit_engine=engine,
        client=PlaybackClient(
            reply(
                "tool_use",
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "count_rows",
                    "input": {"view": view},
                },
            ),
            reply(
                "end_turn", {"type": "text", "text": "1038 applications (v_portfolio, model v1)."}
            ),
        )
        if client is None
        else client,
    )


def audit_rows(engine) -> list[dict[str, Any]]:
    with engine.connect() as connection:
        return [
            dict(row._mapping)
            for row in connection.execute(
                text(
                    f"SELECT user_name, agent, question, tool, arguments, sql_text, model_version "
                    f"FROM {SCHEMA}.audit_log"
                )
            )
        ]


def test_a_tool_call_leaves_an_audit_row_and_an_mlflow_trace(
    engine, test_settings, tracked_config
) -> None:
    answer = ask_with(None, engine, test_settings, tracked_config)

    assert answer.text == "1038 applications (v_portfolio, model v1)."
    (call,) = answer.tool_calls
    assert (call["tool"], call["input"], call["is_error"]) == (
        "count_rows",
        {"view": "v_portfolio"},
        False,
    )
    assert json.loads(call["output"])["data"] == 1038
    assert audit_rows(engine) == [
        {
            "user_name": "analyst",
            "agent": "test_agent",
            "question": "How many applications?",
            "tool": "count_rows",
            "arguments": {"view": "v_portfolio"},
            "sql_text": "SELECT count(*) ...",
            "model_version": "v1",
        }
    ]
    # 2 calls x (1000 x $4 + 100 x $20) per million tokens
    assert answer.cost_usd == pytest.approx(0.012)

    import mlflow

    trace = mlflow.get_trace(answer.trace_id)
    spans = {span.name: span for span in trace.data.spans}
    assert {span.span_type for span in trace.data.spans} == {"AGENT", "LLM", "TOOL"}
    root = spans["test_agent"]
    assert root.attributes["prompt_version"] == load_prompt("risk_analyst").version
    assert root.attributes["cost_usd"] == pytest.approx(0.012)
    assert spans["count_rows"].inputs == {"view": "v_portfolio"}


def test_the_model_receives_its_tools_and_the_tool_results(engine, test_settings, config) -> None:
    client = PlaybackClient(
        reply(
            "tool_use",
            {"type": "tool_use", "id": "toolu_1", "name": "count_rows", "input": {"view": "x"}},
        ),
        reply("end_turn", {"type": "text", "text": "I cannot count that view."}),
    )

    answer = ask_with(client, engine, test_settings, config)

    first, second = client.requests
    assert first["tools"] == [COUNT_ROWS.definition()]
    assert first["system"] == load_prompt("risk_analyst").text
    result = second["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "toolu_1"
    assert result["is_error"] is True
    assert "Unknown view x" in result["content"]
    assert answer.trace_id is None  # tracking disabled in the test configuration
    assert [row["tool"] for row in audit_rows(engine)] == ["count_rows"]  # failures are logged too
