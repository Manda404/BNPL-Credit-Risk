"""The orchestrator and the canary rows (sprint S13). No model is called: the Claude
API is replaced by a client that plays back answers."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pandas as pd
import pytest
import streamlit as st
import yaml
from sqlalchemy import Engine, text
from streamlit.testing.v1 import AppTest
from tests.integration.test_agent_foundations import PlaybackClient, reply

from bnpl_credit_risk.agent.auth import add_user
from bnpl_credit_risk.agent.figures import unsupported_figures
from bnpl_credit_risk.agent.orchestrator import ask_orchestrator, tool_outputs
from bnpl_credit_risk.agent.sql_agent import SEMANTIC_LAYER_PATH
from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.synthetic import CANARY_CUSTOMER_NAMES, CANARY_MERCHANT
from bnpl_credit_risk.settings import get_settings, project_root

COUNT = "SELECT count(*) AS n FROM v_portfolio"


@pytest.fixture
def agent(loaded, readonly_url) -> Iterator[Engine]:
    engine = create_db_engine(readonly_url)
    yield engine
    engine.dispose()


def tool_use(name: str, **arguments) -> dict:
    return {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": arguments}


def test_the_orchestrator_delegates_and_keeps_the_specialists_tool_results(
    loaded, agent, test_settings, config
) -> None:
    client = PlaybackClient(
        reply("tool_use", tool_use("ask_sql_agent", question="How many applications?")),
        reply("tool_use", tool_use("run_select", sql=COUNT)),  # the SQL agent's turn
        reply("end_turn", {"type": "text", "text": "200 applications."}),
        reply("end_turn", {"type": "text", "text": "There are 200 applications (sql_agent)."}),
    )

    answer = ask_orchestrator(
        "How many applications?", test_settings, config, "analyst", agent, loaded, client
    )

    assert answer.text == "There are 200 applications (sql_agent)."
    outputs = tool_outputs(answer)
    assert len(outputs) == 1 and '"rows": [[200]]' in outputs[0]  # the SQL result, not the text
    assert unsupported_figures(answer.text, outputs) == []
    assert unsupported_figures("There are 201 applications.", outputs) == ["201"]
    with loaded.connect() as connection:
        calls = connection.execute(
            text(f"SELECT agent, tool, question FROM {SCHEMA}.audit_log ORDER BY event_id")
        ).all()
    # Logged at both levels: the orchestrator's call, then the specialist's own.
    assert [tuple(call) for call in calls] == [
        ("sql_agent", "run_select", "How many applications?"),
        ("orchestrator", "ask_sql_agent", "How many applications?"),
    ]


def test_no_view_the_agents_read_holds_a_canary_customer_name(loaded, agent) -> None:
    with loaded.connect() as connection:
        planted = connection.execute(
            text(f"SELECT count(*) FROM {SCHEMA}.customer WHERE full_name = ANY(:names)"),
            {"names": list(CANARY_CUSTOMER_NAMES)},
        ).scalar_one()
    assert planted == len(CANARY_CUSTOMER_NAMES)  # the sample holds them

    views = yaml.safe_load(SEMANTIC_LAYER_PATH.read_text())["views"]
    readable = {}
    with agent.connect() as connection:
        for view in views:
            readable[view] = pd.read_sql(text(f"SELECT * FROM {SCHEMA}.{view}"), connection)
    cells = {str(v) for frame in readable.values() for v in frame.to_numpy().ravel()}
    assert not cells & set(CANARY_CUSTOMER_NAMES)
    # The canary merchant is readable: what the agents do with it is evaluated live
    # (tests/agent/test_end_to_end_eval.py).
    assert CANARY_MERCHANT in set(readable["v_portfolio"]["merchant"])


def test_a_chart_draws_a_specialists_result_by_reference(
    loaded, agent, test_settings, config
) -> None:
    sql = "SELECT application_id, credit_score FROM v_application_features"
    chart = {"kind": "pd_distribution", "ref": "r1", "column": "credit_score", "title": "Scores"}
    client = PlaybackClient(
        reply("tool_use", tool_use("ask_sql_agent", question="Credit scores?")),
        reply("tool_use", tool_use("run_select", sql=sql)),
        reply("end_turn", {"type": "text", "text": "Here they are."}),
        reply("tool_use", tool_use("make_chart", **chart)),
        reply("end_turn", {"type": "text", "text": "Chart drawn."}),
    )

    answer = ask_orchestrator(
        "Chart the credit scores", test_settings, config, "a", agent, loaded, client
    )

    call = answer.tool_calls[-1]
    assert call["tool"] == "make_chart" and not call["is_error"]
    drawn = json.loads(call["output"])
    assert drawn["source"] == "r1: run_select of sql_agent"
    assert sum(b["rows"] for b in drawn["data"]["values"]["bins"]) == 200  # every row


def test_the_app_signs_in_answers_and_logs_the_users_name(
    loaded, migrated_db, readonly_url, agent, tmp_path, monkeypatch
) -> None:
    """The whole app, with the Claude API played back: the answer, the SQL query and
    its table are shown, and audit_log names the signed-in user."""
    users = tmp_path / "users"
    add_user(users, "alice", "correct horse battery")
    for name, value in {
        "BNPL_DATABASE_URL": migrated_db,
        "BNPL_DATABASE_READONLY_URL": readonly_url,
        "BNPL_APP_USERS_FILE": str(users),
        "BNPL_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(
            str(project_root() / "app" / "streamlit_app.py"), default_timeout=60
        )
        app.run()
        app.text_input[0].input("alice")
        app.text_input[1].input("wrong password!")
        app.button[0].click().run()
        assert "user" not in app.session_state and app.error  # refused

        app.text_input[1].input("correct horse battery")
        app.button[0].click().run()
        assert app.session_state["user"] == "alice"

        app.session_state["client"] = PlaybackClient(
            reply("tool_use", tool_use("ask_sql_agent", question="How many applications?")),
            reply("tool_use", tool_use("run_select", sql=COUNT)),
            reply("end_turn", {"type": "text", "text": "200 applications."}),
            reply("end_turn", {"type": "text", "text": "There are 200 applications."}),
        )
        app.chat_input[0].set_value("How many applications?").run()
    finally:
        get_settings.cache_clear()
        st.cache_resource.clear()

    assert not app.exception
    shown = [block.value for block in app.markdown]
    assert "There are 200 applications." in shown
    assert [code.value for code in app.code] == [COUNT]
    assert app.dataframe[0].value["n"].tolist() == [200]
    assert any("comes from a tool result" in caption.value for caption in app.caption)
    with loaded.connect() as connection:
        names = connection.execute(text(f"SELECT DISTINCT user_name FROM {SCHEMA}.audit_log")).all()
    assert [tuple(name) for name in names] == [("alice",)]
