"""The SQL agent's tools and their guardrails (sprint S11). No model is called:
the tools are what stands between the model and the database."""

from __future__ import annotations

from collections.abc import Iterator

import psycopg
import pytest
from sqlalchemy import Engine, text

from bnpl_credit_risk.agent.prompts import load_prompt
from bnpl_credit_risk.agent.sql_agent import sql_prompt, sql_tools
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine


@pytest.fixture
def agent_engine(loaded, readonly_url: str) -> Iterator[Engine]:
    engine = create_db_engine(readonly_url)
    yield engine
    engine.dispose()


def tools(engine: Engine, **options):
    return {tool.name: tool.run for tool in sql_tools(engine, **options)}


def test_the_agent_sees_the_four_views_with_their_types(agent_engine) -> None:
    run = tools(agent_engine)

    assert sorted(run["list_tables"]().data) == [
        "v_application_features",
        "v_customer_masked",
        "v_matured_predictions",
        "v_portfolio",
    ]
    columns = run["describe_table"](name="v_portfolio").data
    assert columns["default_flag"]["type"] == "boolean"
    assert columns["pd"]["description"].startswith("Probability of default")


def test_run_select_returns_columns_rows_and_its_sql(agent_engine, sample_df) -> None:
    sql = "SELECT count(*) AS n FROM v_portfolio WHERE country LIKE 'In%'"

    result = tools(agent_engine)["run_select"](sql=sql)

    assert result.data["columns"] == ["n"]
    assert result.data["rows"][0][0] == (sample_df["location"] == "India").sum()
    assert result.sql == sql
    assert result.data["truncated"] is False


def test_long_results_are_cut_at_the_row_limit(agent_engine) -> None:
    result = tools(agent_engine, max_rows=5)["run_select"](sql="SELECT * FROM v_portfolio")

    assert len(result.data["rows"]) == 5
    assert result.data["truncated"] is True


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE v_portfolio SET pd = 0",
        "DELETE FROM bnpl.prediction",
        "DROP TABLE bnpl.prediction",
        "INSERT INTO bnpl.audit_log (user_name) VALUES ('x')",
        "SELECT 1; DROP TABLE bnpl.prediction",
        "-- a comment\nTRUNCATE bnpl.prediction",
    ],
)
def test_anything_but_one_select_is_refused(agent_engine, sql: str) -> None:
    with pytest.raises(PermissionError):
        tools(agent_engine)["run_select"](sql=sql)


def test_the_database_refuses_a_write_hidden_in_a_select(loaded, agent_engine) -> None:
    """The SELECT check is not the barrier: the role and the read-only transaction are."""
    sql = f"WITH gone AS (DELETE FROM {SCHEMA}.application RETURNING 1) SELECT count(*) FROM gone"

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        tools(agent_engine)["run_select"](sql=sql)
    with loaded.connect() as connection:
        assert connection.execute(text(f"SELECT count(*) FROM {SCHEMA}.application")).scalar()


def test_the_tables_behind_the_views_are_out_of_reach(agent_engine) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        tools(agent_engine)["run_select"](sql=f"SELECT email FROM {SCHEMA}.customer")


def test_a_slow_query_is_stopped(agent_engine) -> None:
    with pytest.raises(psycopg.errors.QueryCanceled):
        tools(agent_engine, timeout_ms=100)["run_select"](sql="SELECT pg_sleep(2)")


def test_the_prompt_carries_the_semantic_layer() -> None:
    prompt = sql_prompt()

    assert "v_matured_predictions" in prompt.text
    assert load_prompt("risk_analyst").text in prompt.text
