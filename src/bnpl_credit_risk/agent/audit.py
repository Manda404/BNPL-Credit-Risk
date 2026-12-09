"""Every tool call of an agent leaves a row in `audit_log` (sprint S10).

The row is written with the owner role: the agent's read-only role cannot write
or erase its own log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import Engine, insert

from bnpl_credit_risk.data_platform.models import AuditLog


@dataclass(frozen=True)
class AuditContext:
    """Who asked what, to which agent; the same for every tool call of one question."""

    engine: Engine
    user_name: str
    agent: str
    question: str


def record_tool_call(
    context: AuditContext,
    tool: str,
    arguments: dict[str, Any],
    sql_text: str | None,
    model_version: str | None,
) -> None:
    with context.engine.begin() as connection:
        connection.execute(
            insert(AuditLog).values(
                user_name=context.user_name,
                agent=context.agent,
                question=context.question,
                tool=tool,
                arguments=arguments,
                sql_text=sql_text,
                model_version=model_version,
            )
        )
