"""SQL agent: answers exploration questions with read-only queries (sprint S11).

Three tools: `list_tables`, `describe_table`, `run_select`. The barrier is the
database, not the prompt: queries run with the `agent_readonly` role, which reads
four views and nothing else, inside a read-only transaction with a statement
timeout. The check that the text is one SELECT only gives the model a clear error
early; it does not protect anything on its own.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import yaml
from sqlalchemy import Engine

from bnpl_credit_risk.agent.llm import Answer, ask
from bnpl_credit_risk.agent.prompts import Prompt, load_prompt
from bnpl_credit_risk.agent.tools import Tool, ToolResult
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.settings import ProjectConfig, Settings, project_root

AGENT = "sql_agent"
SEMANTIC_LAYER_PATH = project_root() / "configs" / "semantic_layer.yaml"
STATEMENT_TIMEOUT_MS = 5000
MAX_ROWS = 200
SOURCE = "agent_readonly"
READ_STATEMENT = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)

COLUMN_TYPES = """
SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'bnpl' AND table_name = %s
ORDER BY ordinal_position
"""


def sql_tools(
    engine: Engine,
    timeout_ms: int = STATEMENT_TIMEOUT_MS,
    max_rows: int = MAX_ROWS,
) -> list[Tool]:
    """The SQL agent's tools, reading with `engine` (the agent's read-only role)."""
    views = yaml.safe_load(SEMANTIC_LAYER_PATH.read_text())["views"]

    def query(sql: str, params: tuple[Any, ...] | None = None) -> tuple[list[str], list[Any], bool]:
        with engine.connect() as connection:
            driver = connection.connection.driver_connection
            assert driver is not None
            try:
                with driver.cursor() as cursor:
                    cursor.execute("SET TRANSACTION READ ONLY")
                    cursor.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                    # No parameters: psycopg leaves '%' in the agent's SQL alone.
                    cursor.execute(sql, params)
                    columns = [column.name for column in cursor.description or []]
                    rows = cursor.fetchmany(max_rows + 1)
            finally:
                driver.rollback()
        # numeric columns come back as Decimal: floats keep the JSON result readable
        values = [[float(v) if isinstance(v, Decimal) else v for v in row] for row in rows]
        return columns, values[:max_rows], len(rows) > max_rows

    def list_tables() -> ToolResult:
        data = {name: view["description"] for name, view in views.items()}
        return ToolResult(data=data, source="configs/semantic_layer.yaml")

    def describe_table(name: str) -> ToolResult:
        if name not in views:
            raise ValueError(f"Unknown view {name!r}; the views are {sorted(views)}")
        _, rows, _ = query(COLUMN_TYPES, (name,))
        columns = {
            column: {"type": data_type, "description": views[name]["columns"].get(column)}
            for column, data_type in rows
        }
        return ToolResult(data=columns, source=f"information_schema, {name}")

    def run_select(sql: str) -> ToolResult:
        statement = COMMENTS.sub(" ", sql).strip().rstrip(";")
        if not READ_STATEMENT.match(statement) or ";" in statement:
            raise PermissionError("Only one SELECT (or WITH ... SELECT) statement is allowed")
        columns, rows, truncated = query(statement)
        data = {"columns": columns, "rows": rows, "truncated": truncated}
        return ToolResult(data=data, source=SOURCE, sql=statement)

    return [
        Tool(
            name="list_tables",
            description="The views you can read, each with a one-line description.",
            input_schema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            run=list_tables,
        ),
        Tool(
            name="describe_table",
            description="Columns of one view, with their PostgreSQL type and description.",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string", "enum": sorted(views)}},
                "required": ["name"],
                "additionalProperties": False,
            },
            run=describe_table,
        ),
        Tool(
            name="run_select",
            description=(
                "Run one read-only PostgreSQL SELECT on the views and return its columns and "
                f"rows (at most {max_rows}; `truncated` is true when there were more). "
                f"Queries stop after {timeout_ms / 1000:g} s."
            ),
            input_schema={
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "One SELECT statement."}},
                "required": ["sql"],
                "additionalProperties": False,
            },
            run=run_select,
        ),
    ]


def sql_prompt() -> Prompt:
    """The shared analyst rules, the SQL agent's own, and the semantic layer: the
    prompt's version changes when any of them does."""
    text = "\n\n".join(
        [
            load_prompt("risk_analyst").text,
            load_prompt(AGENT).text,
            SEMANTIC_LAYER_PATH.read_text(),
        ]
    )
    return Prompt(AGENT, text)


def ask_sql_agent(
    question: str,
    settings: Settings,
    config: ProjectConfig,
    user_name: str,
    engine: Engine | None = None,
    audit_engine: Engine | None = None,
    client: Any | None = None,
) -> Answer:
    """Answer an exploration question with the SQL agent."""
    return ask(
        question,
        agent=AGENT,
        prompt=sql_prompt(),
        tools=sql_tools(engine or create_db_engine(readonly=True)),
        user_name=user_name,
        settings=settings,
        config=config,
        audit_engine=audit_engine,
        client=client,
    )
