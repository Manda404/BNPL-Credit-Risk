"""Ask an agent a question: the Claude API with the agent's prompt and tools (sprint S10).

The tool loop is written here rather than left to an SDK helper, so that every
tool call goes through `run_tool` (audit log) and the whole exchange is one MLflow
trace: one span per model call (tokens, latency, cost) and per tool call, under a
root span that records the agent, the prompt version and the total cost.

Credentials: `ANTHROPIC_API_KEY` in .env, or `ant auth login` once.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import anthropic
from sqlalchemy import Engine

from bnpl_credit_risk.agent.audit import AuditContext
from bnpl_credit_risk.agent.prompts import Prompt
from bnpl_credit_risk.agent.tools import Tool, run_tool
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.exceptions import ConfigError
from bnpl_credit_risk.settings import ProjectConfig, Settings
from bnpl_credit_risk.tracking.mlflow_tracker import MLflowTracker

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
MAX_TURNS = 10
# On a refusal, the API answers with another model in the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Dollars per million tokens: input, output, cache read, cache write.
PRICES = {"claude-opus-5-5": (4.00, 20.00, 0.20, 5.00)}
USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


@dataclass
class Answer:
    text: str
    stop_reason: str | None  # end_turn, or refusal when every model declined
    tool_calls: list[dict[str, Any]]
    usage: dict[str, int]
    cost_usd: float | None  # None when a model without a known price answered
    prompt_version: str
    trace_id: str | None


def ask(
    question: str,
    *,
    agent: str,
    prompt: Prompt,
    tools: Sequence[Tool],
    user_name: str,
    settings: Settings,
    config: ProjectConfig,
    audit_engine: Engine | None = None,
    client: Any | None = None,
) -> Answer:
    """Let the agent answer `question`, calling its tools as often as it needs."""
    key = settings.anthropic_api_key
    if client is None:
        client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
        if not (client.api_key or client.auth_token or client.credentials):
            raise ConfigError(
                "No access to the Claude API: run `ant auth login`, or set ANTHROPIC_API_KEY in .env"
            )
    context = AuditContext(audit_engine or create_db_engine(), user_name, agent, question)
    mlflow = MLflowTracker(config).tracing()
    by_name = {tool.name: tool for tool in tools}
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    usage: Counter[str] = Counter()
    cost: float | None = 0.0
    calls: list[dict[str, Any]] = []

    root = mlflow.start_span(name=agent, span_type="AGENT") if mlflow else nullcontext()
    with root as trace:
        for _ in range(MAX_TURNS):
            response = _call_model(client, prompt, tools, messages, mlflow)
            turn = {field: getattr(response.usage, field) or 0 for field in USAGE_FIELDS}
            usage.update(turn)
            price = PRICES.get(response.model)
            cost = None if cost is None or price is None else cost + _cost(price, turn)
            # Appended unchanged: the model's thinking blocks must come back as they were.
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                break
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tool = by_name.get(block.name)
                if tool is None:
                    content, failed = f"Unknown tool {block.name}", True
                else:
                    content, failed = run_tool(tool, block.input, context, mlflow)
                calls.append(
                    {
                        "tool": block.name,
                        "input": block.input,
                        "output": content,
                        "is_error": failed,
                    }
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                        "is_error": failed,
                    }
                )
            messages.append({"role": "user", "content": results})
        else:
            raise RuntimeError(f"Agent {agent} did not answer within {MAX_TURNS} model calls")

        text = "".join(block.text for block in response.content if block.type == "text")
        if trace is not None:
            trace.set_inputs({"question": question, "user": user_name})
            trace.set_outputs(text)
            trace.set_attributes(
                {
                    "prompt": prompt.name,
                    "prompt_version": prompt.version,
                    "stop_reason": response.stop_reason,
                    "cost_usd": cost,
                    **usage,
                }
            )
    if mlflow:
        mlflow.flush_trace_async_logging()  # traces are written in the background
    return Answer(
        text=text,
        stop_reason=response.stop_reason,
        tool_calls=calls,
        usage=dict(usage),
        cost_usd=cost,
        prompt_version=prompt.version,
        trace_id=mlflow.get_last_active_trace_id() if mlflow else None,
    )


def _call_model(
    client: Any,
    prompt: Prompt,
    tools: Sequence[Tool],
    messages: list[dict[str, Any]],
    mlflow: Any | None,
) -> Any:
    span = mlflow.start_span(name="claude", span_type="LLM") if mlflow else nullcontext()
    with span as live:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=prompt.text,
            tools=[tool.definition() for tool in tools],
            messages=messages,
            output_config={"effort": EFFORT},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if live is not None:
            live.set_attributes(
                {
                    "model": response.model,
                    "stop_reason": response.stop_reason,
                    **{field: getattr(response.usage, field) or 0 for field in USAGE_FIELDS},
                }
            )
    return response


def _cost(price: tuple[float, float, float, float], usage: dict[str, int]) -> float:
    tokens = [usage[field] for field in USAGE_FIELDS]
    return sum(count * rate for count, rate in zip(tokens, price, strict=True)) / 1e6
