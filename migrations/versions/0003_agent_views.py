"""Views for the agent, and the agent's read access to them (sprint S5).

The agent role `agent_readonly` reads these views and nothing else: no table,
no raw email, name or phone. A view runs with its owner's rights, so the agent
needs no privilege on the tables behind it. Columns are described in
configs/semantic_layer.yaml.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-08 21:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_ROLE = "agent_readonly"

VIEWS = {
    # Identity without personal data: masked email, and its hash to find a customer
    # from an email typed by the user.
    "v_customer_masked": """
        SELECT c.customer_id,
               left(c.email, 1) || '***@' || split_part(c.email, '@', 2) AS email_masked,
               encode(sha256(convert_to(lower(c.email), 'UTF8')), 'hex') AS email_sha256,
               c.city,
               co.name AS country,
               c.signup_date,
               c.preferred_channel
        FROM bnpl.customer c
        JOIN bnpl.country co ON co.code = c.country_code
    """,
    # What the model reads, with the dataset's column names: only what is known
    # when the customer applies (never loan_outcome).
    "v_application_features": """
        SELECT a.application_id AS user_id,
               a.application_id,
               a.customer_id,
               p.age,
               p.employment_type,
               p.monthly_income::float8 AS monthly_income,
               p.credit_score,
               a.purchase_amount::float8 AS purchase_amount,
               a.product_category,
               a.bnpl_installments,
               p.app_usage_frequency,
               co.name AS location,
               a.transaction_date,
               a.debt_to_income_ratio
        FROM bnpl.application a
        JOIN bnpl.customer_profile p ON p.customer_id = a.customer_id
        JOIN bnpl.customer c ON c.customer_id = a.customer_id
        JOIN bnpl.country co ON co.code = c.country_code
    """,
    # One row per application: who, what, where, the observed outcome, the latest
    # prediction and the last contact.
    "v_portfolio": """
        SELECT a.application_id,
               a.customer_id,
               co.name AS country,
               pc.label AS category,
               m.name AS merchant,
               a.purchase_amount::float8 AS purchase_amount,
               a.bnpl_installments,
               a.transaction_date,
               o.default_flag,
               o.repayment_delay_days,
               o.missed_payments,
               o.customer_segment,
               o.observed_at,
               lp.pd,
               lp.decision,
               lp.threshold,
               lp.model_version,
               lp.scored_at,
               (SELECT max(h.contacted_at)
                FROM bnpl.contact_history h
                WHERE h.customer_id = a.customer_id) AS last_contacted_at
        FROM bnpl.application a
        JOIN bnpl.customer c ON c.customer_id = a.customer_id
        JOIN bnpl.country co ON co.code = c.country_code
        JOIN bnpl.product_category pc ON pc.code = a.product_category
        JOIN bnpl.merchant m ON m.merchant_id = a.merchant_id
        LEFT JOIN bnpl.loan_outcome o ON o.application_id = a.application_id
        LEFT JOIN LATERAL (
            SELECT pr.pd, pr.decision, pr.threshold, pr.model_version, pr.scored_at
            FROM bnpl.prediction pr
            WHERE pr.application_id = a.application_id
            ORDER BY pr.scored_at DESC, pr.prediction_id DESC
            LIMIT 1
        ) lp ON true
    """,
    # Predictions whose outcome is known: to compare what the model said with what happened.
    "v_matured_predictions": """
        SELECT pr.prediction_id,
               pr.application_id,
               pr.model_version,
               pr.pd,
               pr.decision,
               pr.threshold,
               pr.scored_at,
               o.default_flag,
               o.observed_at
        FROM bnpl.prediction pr
        JOIN bnpl.loan_outcome o ON o.application_id = pr.application_id
        WHERE o.observed_at <= current_date
    """,
}


def upgrade() -> None:
    op.execute(f"GRANT USAGE ON SCHEMA bnpl TO {AGENT_ROLE}")
    # The agent writes `v_portfolio`, not `bnpl.v_portfolio`.
    op.execute(f"ALTER ROLE {AGENT_ROLE} SET search_path = bnpl")
    for name, query in VIEWS.items():
        op.execute(f"CREATE VIEW bnpl.{name} AS {query}")
        op.execute(f"GRANT SELECT ON bnpl.{name} TO {AGENT_ROLE}")


def downgrade() -> None:
    for name in reversed(VIEWS):
        op.execute(f"DROP VIEW bnpl.{name}")
    op.execute(f"ALTER ROLE {AGENT_ROLE} RESET search_path")
    op.execute(f"REVOKE USAGE ON SCHEMA bnpl FROM {AGENT_ROLE}")
