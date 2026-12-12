"""Chat with the BNPL credit platform (sprint S17). Run: `make app`.

Each question goes to the orchestrator under the signed-in user's name (it is the
name `audit_log` keeps). Under each answer: the figure check, then every tool call
behind it with its source, model version, SQL query, table and chart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st

from bnpl_credit_risk.agent.auth import sign_in
from bnpl_credit_risk.agent.figures import unsupported_figures
from bnpl_credit_risk.agent.orchestrator import ask_orchestrator, tool_outputs
from bnpl_credit_risk.agent.steps import Step, answer_steps
from bnpl_credit_risk.data_platform.db import create_db_engine
from bnpl_credit_risk.settings import get_settings, load_config

EXAMPLES = (
    "Give me the information on customer <email>.",
    "Is application <id> at risk, with what probability, and why?",
    "Analyse applications 120 to 340 and tell me what we gain by relaunching them.",
)


@dataclass
class Turn:
    question: str
    text: str = ""
    steps: list[Step] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    cost: float | None = None
    error: str | None = None


@st.cache_resource
def platform() -> dict[str, Any]:
    """Settings and database engines, shared by every session of the app."""
    return {
        "settings": get_settings(),
        "config": load_config(),
        "engine": create_db_engine(readonly=True),
        "writer": create_db_engine(),
    }


def answer(question: str, user: str) -> Turn:
    p = platform()
    turn = Turn(question)
    try:
        result = ask_orchestrator(
            question,
            p["settings"],
            p["config"],
            user,
            engine=p["engine"],
            writer=p["writer"],
            client=st.session_state.get("client"),  # a playback client in tests
        )
    except Exception as exc:  # shown to the user, who may rephrase
        turn.error = f"{type(exc).__name__}: {exc}"
        return turn
    turn.text = result.text
    turn.steps = answer_steps(result)
    turn.unsupported = [
        str(n) for n in unsupported_figures(result.text, tool_outputs(result), question)
    ]
    turn.cost = result.cost_usd
    return turn


def show_step(step: Step) -> None:
    title = f"{step.agent} · {step.tool}" + (f" ({step.ref})" if step.ref else "")
    with st.expander(("⚠️ " if step.error else "") + title):
        if step.error:
            st.error(step.error)
        if step.arguments:
            st.json(step.arguments, expanded=False)
        if step.sql:
            st.code(step.sql, language="sql")
        if step.table is not None:
            st.dataframe(step.table, hide_index=True)
        if step.chart and Path(step.chart).is_file():
            st.image(step.chart)
        source = step.source or "-"
        st.caption(
            f"Source: {source}" + (f" · model {step.model_version}" if step.model_version else "")
        )


def show_turn(turn: Turn) -> None:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        if turn.error:
            st.error(turn.error)
            return
        st.markdown(turn.text)
        for step in turn.steps:  # charts in the answer itself, not only in the details
            if step.chart and Path(step.chart).is_file():
                st.image(step.chart)
        if turn.unsupported:
            st.warning("No tool returned these figures; check them: " + ", ".join(turn.unsupported))
        else:
            st.caption("Every figure of this answer comes from a tool result.")
        st.markdown(f"**Details** ({len(turn.steps)} tool calls)")
        for step in turn.steps:
            show_step(step)
        if turn.cost is not None:
            st.caption(f"Cost of this answer: ${turn.cost:.4f}")


def login() -> None:
    settings = platform()["settings"]
    st.title("BNPL credit copilot")
    with st.form("login"):
        name = st.text_input("Name")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            user = sign_in(settings.resolve(settings.app_users_file), name, password)
            if user:
                st.session_state["user"] = user
                st.rerun()
            st.error("Unknown name or wrong password. An admin adds users with make app-user.")


def chat() -> None:
    user = st.session_state["user"]
    with st.sidebar:
        st.write(f"Signed in as **{user}**")
        st.caption("Your questions and every tool call are logged under this name.")
        st.markdown("**Examples**\n" + "\n".join(f"- {q}" for q in EXAMPLES))
        st.caption(
            "Each question is answered on its own: repeat the ids or filters it needs. "
            "Campaigns are only saved as drafts; a person approves them."
        )
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
    st.title("BNPL credit copilot")
    turns: list[Turn] = st.session_state.setdefault("turns", [])
    for turn in turns:
        show_turn(turn)
    if question := st.chat_input("Ask about customers, applications, risk or campaigns"):
        with st.spinner("The agents are working..."):
            turns.append(answer(question, user))
        st.rerun()


if "user" in st.session_state:
    chat()
else:
    login()
