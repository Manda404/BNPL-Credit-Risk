"""The agent's views, their description and the reference questions (sprint S5).

Expected answers are computed with pandas from the source CSV, never from the
database, so a wrong view cannot validate itself.
"""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
import yaml
from sqlalchemy import Engine, text
from sqlalchemy.exc import ProgrammingError

from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.ingestion import load_database
from bnpl_credit_risk.data_platform.synthetic import generate_synthetic_tables
from bnpl_credit_risk.settings import project_root

SEMANTIC_LAYER = yaml.safe_load((project_root() / "configs" / "semantic_layer.yaml").read_text())
EXAMPLES = {example["question"]: example["sql"] for example in SEMANTIC_LAYER["examples"]}
CONTACTED = 3  # the three highest-PD customers were contacted


@pytest.fixture
def scored(engine, test_settings, config, split, sample_df) -> pd.DataFrame:
    """The sample loaded, its 50 test-side applications scored by model v1, and the
    three highest-PD customers contacted. Returns the scored source rows with their pd."""
    load_database(test_settings, config, engine)
    test_side = sample_df[sample_df["user_id"].isin(split["test_ids"])].copy()
    test_side["pd"] = (test_side["user_id"] * 37 % 100) / 100
    contacted = test_side.nlargest(CONTACTED, "pd")["user_id"]
    with engine.begin() as connection:
        connection.execute(
            text(
                f"INSERT INTO {SCHEMA}.prediction "
                "(application_id, model_version, pd, decision, threshold) "
                "VALUES (:user_id, 'v1', :pd, 'approve', 0.5)"
            ),
            test_side[["user_id", "pd"]].to_dict("records"),
        )
        connection.execute(
            text(
                f"INSERT INTO {SCHEMA}.contact_history (customer_id, contacted_at, channel) "
                "VALUES (:user_id, now(), 'email')"
            ),
            [{"user_id": int(user_id)} for user_id in contacted],
        )
    test_side["contacted"] = test_side["user_id"].isin(contacted)
    return test_side


@pytest.fixture
def agent(readonly_url: str) -> Iterator[Engine]:
    engine = create_db_engine(readonly_url)
    yield engine
    engine.dispose()


def _ask(agent: Engine, question: str, **params) -> pd.DataFrame:
    with agent.connect() as connection:
        return pd.read_sql(text(EXAMPLES[question]), connection, params=params)


def test_semantic_layer_describes_every_view_column(engine) -> None:
    with engine.connect() as connection:
        for view, spec in SEMANTIC_LAYER["views"].items():
            columns = connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = :schema AND table_name = :view ORDER BY ordinal_position"
                ),
                {"schema": SCHEMA, "view": view},
            ).scalars()
            assert list(columns) == list(spec["columns"]), view


def test_agent_reads_the_views_and_no_table(agent) -> None:
    with agent.connect() as connection:
        for view in SEMANTIC_LAYER["views"]:
            connection.execute(text(f"SELECT * FROM {SCHEMA}.{view} LIMIT 1"))
    for table in ("customer", "loan_outcome", "prediction"):
        with agent.connect() as connection, pytest.raises(ProgrammingError, match="permission"):
            connection.execute(text(f"SELECT * FROM {SCHEMA}.{table} LIMIT 1"))


def test_no_personal_data_in_the_agent_views(engine, scored) -> None:
    with engine.connect() as connection:
        customer = pd.read_sql(text(f"SELECT * FROM {SCHEMA}.customer"), connection)
        exposed = " ".join(
            pd.read_sql(text(f"SELECT * FROM {SCHEMA}.{view}"), connection).to_string()
            for view in SEMANTIC_LAYER["views"]
        )
    for column in ("email", "full_name", "phone"):
        assert not any(value in exposed for value in customer[column]), column


def test_application_features_are_the_dataset_columns(engine, scored, sample_df) -> None:
    with engine.connect() as connection:
        view = pd.read_sql(text(f"SELECT * FROM {SCHEMA}.v_application_features"), connection)
    columns = [c for c in sample_df.columns if c in view.columns]
    view = view[columns].sort_values("user_id").reset_index(drop=True)
    view["transaction_date"] = pd.to_datetime(view["transaction_date"])
    source = sample_df[columns].sort_values("user_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(view, source, check_dtype=False)
    assert "default_flag" not in view.columns


def test_profile_from_an_email(agent, scored, sample_df) -> None:
    customer = generate_synthetic_tables(sample_df)["customer"].iloc[0]

    answer = _ask(
        agent, "Full profile of a customer from their email", email=customer["email"].upper()
    )

    source = sample_df.set_index("user_id").loc[customer["customer_id"]]
    assert len(answer) == 1
    row = answer.iloc[0]
    assert row["customer_id"] == customer["customer_id"]
    assert row["email_masked"] == customer["email"][0] + "***@example.com"
    assert row["country"] == source["location"]
    assert row["credit_score"] == source["credit_score"]
    assert row["purchase_amount"] == pytest.approx(source["purchase_amount"])
    assert row["category"] == source["product_category"]


def test_average_pd_and_default_rate_by_country_and_category(agent, scored) -> None:
    answer = _ask(agent, "Average PD and observed default rate by country and category")

    expected = (
        scored.groupby(["location", "product_category"])
        .agg(
            average_pd=("pd", "mean"),
            observed_default_rate=("default_flag", "mean"),
            applications=("pd", "size"),
        )
        .reset_index()
        .rename(columns={"location": "country", "product_category": "category"})
    )
    pd.testing.assert_frame_equal(answer, expected, check_dtype=False)


def test_high_pd_customers_never_contacted(agent, scored) -> None:
    answer = _ask(agent, "Customers with a PD above 30 % never contacted")

    expected = scored[(scored["pd"] > 0.30) & ~scored["contacted"]]
    assert answer["customer_id"].tolist() == (
        expected.sort_values(["pd", "user_id"], ascending=[False, True])["user_id"].tolist()
    )
    assert len(answer) == (scored["pd"] > 0.30).sum() - CONTACTED
