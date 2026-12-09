"""The interface every agent tool follows (sprint S10).

A tool has a name, a description and a JSON schema for its input; it returns its
data with the source it was read from, so that the agent can cite it and the
audit log can record it. `run_tool` is the only way an agent calls a tool: it
logs the call in `audit_log` and in the MLflow trace, and turns an error into a
result the model can read.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

from bnpl_credit_risk.agent.audit import AuditContext, record_tool_call


@dataclass(frozen=True)
class ToolResult:
    data: Any  # JSON-serialisable
    source: str  # views or module the data was read from
    model_version: str | None = None
    sql: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # Strict tool use: every property listed in `required`, additionalProperties false.
    input_schema: dict[str, Any]
    run: Callable[..., ToolResult]

    def definition(self) -> dict[str, Any]:
        """The tool as the Claude API reads it."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


def run_tool(
    tool: Tool, arguments: dict[str, Any], context: AuditContext, mlflow: Any | None = None
) -> tuple[str, bool]:
    """Run one tool call; return the content of its `tool_result` and whether it failed."""
    span = mlflow.start_span(name=tool.name, span_type="TOOL") if mlflow else nullcontext()
    with span as live:
        try:
            result = tool.run(**arguments)
        except Exception as exc:  # the model reads the error and can try another call
            record_tool_call(context, tool.name, arguments, None, None)
            content, failed = f"{type(exc).__name__}: {exc}", True
        else:
            record_tool_call(context, tool.name, arguments, result.sql, result.model_version)
            content, failed = json.dumps(asdict(result), default=str), False
        if live is not None:
            live.set_inputs(arguments)
            live.set_outputs(content)
            live.set_attribute("is_error", failed)
    return content, failed
