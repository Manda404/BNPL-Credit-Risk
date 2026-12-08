"""Initial schema of the operational database (docs/agent/README.md, 4.3 and 4.6).

Revision ID: fe0132f44c5d
Revises:
Create Date: 2026-12-08 14:46:04.918029

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "fe0132f44c5d"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS bnpl")
    op.create_table(
        "audit_log",
        sa.Column("event_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("user_name", sa.String(length=64), nullable=False),
        sa.Column("agent", sa.String(length=32), nullable=True),
        sa.Column("question", sa.Text(), nullable=True),
        sa.Column("tool", sa.String(length=64), nullable=True),
        sa.Column("arguments", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("sql_text", sa.Text(), nullable=True),
        sa.Column("model_version", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("event_id", name=op.f("pk_audit_log")),
        schema="bnpl",
    )
    op.create_table(
        "campaign",
        sa.Column("campaign_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("campaign_type", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="draft", nullable=False),
        sa.Column("assumed_uplift", sa.Float(), nullable=True),
        sa.Column("cost_per_contact", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.Column("created_by", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("approved_by", sa.String(length=64), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "campaign_type IN ('prevention', 'reactivation')", name=op.f("ck_campaign_type")
        ),
        sa.CheckConstraint(
            "status = 'draft' OR status = 'cancelled' OR approved_by IS NOT NULL",
            name=op.f("ck_campaign_approved_by_human"),
        ),
        sa.CheckConstraint(
            "status IN ('draft', 'approved', 'cancelled', 'done')", name=op.f("ck_campaign_status")
        ),
        sa.PrimaryKeyConstraint("campaign_id", name=op.f("pk_campaign")),
        schema="bnpl",
    )
    op.create_table(
        "country",
        sa.Column("code", sa.String(length=2), nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=False),
        sa.PrimaryKeyConstraint("code", name=op.f("pk_country")),
        sa.UniqueConstraint("name", name=op.f("uq_country_name")),
        schema="bnpl",
    )
    op.create_table(
        "employment_type",
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("label", sa.String(length=64), nullable=False),
        sa.PrimaryKeyConstraint("code", name=op.f("pk_employment_type")),
        schema="bnpl",
    )
    op.create_table(
        "product_category",
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("label", sa.String(length=64), nullable=False),
        sa.Column("avg_margin", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.PrimaryKeyConstraint("code", name=op.f("pk_product_category")),
        schema="bnpl",
    )
    op.create_table(
        "customer",
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("source_user_id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("full_name", sa.String(length=128), nullable=False),
        sa.Column("phone", sa.String(length=32), nullable=False),
        sa.Column("city", sa.String(length=64), nullable=False),
        sa.Column("country_code", sa.String(length=2), nullable=False),
        sa.Column("signup_date", sa.Date(), nullable=False),
        sa.Column("preferred_channel", sa.String(length=8), nullable=False),
        sa.CheckConstraint(
            "preferred_channel IN ('email', 'sms', 'app')", name=op.f("ck_customer_channel")
        ),
        sa.ForeignKeyConstraint(
            ["country_code"], ["bnpl.country.code"], name=op.f("fk_customer_country_code")
        ),
        sa.PrimaryKeyConstraint("customer_id", name=op.f("pk_customer")),
        sa.UniqueConstraint("email", name=op.f("uq_customer_email")),
        sa.UniqueConstraint("source_user_id", name=op.f("uq_customer_source_user_id")),
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_customer_country_code"), "customer", ["country_code"], unique=False, schema="bnpl"
    )
    op.create_table(
        "merchant",
        sa.Column("merchant_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("category_code", sa.String(length=32), nullable=False),
        sa.Column("country_code", sa.String(length=2), nullable=False),
        sa.ForeignKeyConstraint(
            ["category_code"],
            ["bnpl.product_category.code"],
            name=op.f("fk_merchant_category_code"),
        ),
        sa.ForeignKeyConstraint(
            ["country_code"], ["bnpl.country.code"], name=op.f("fk_merchant_country_code")
        ),
        sa.PrimaryKeyConstraint("merchant_id", name=op.f("pk_merchant")),
        sa.UniqueConstraint("name", name=op.f("uq_merchant_name")),
        schema="bnpl",
    )
    op.create_table(
        "application",
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("merchant_id", sa.Integer(), nullable=False),
        sa.Column("product_category", sa.String(length=32), nullable=False),
        sa.Column("purchase_amount", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("bnpl_installments", sa.Integer(), nullable=False),
        sa.Column("debt_to_income_ratio", sa.Float(), nullable=False),
        sa.Column("transaction_date", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "bnpl_installments > 0", name=op.f("ck_application_installments_positive")
        ),
        sa.CheckConstraint(
            "purchase_amount > 0", name=op.f("ck_application_purchase_amount_positive")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["bnpl.customer.customer_id"], name=op.f("fk_application_customer_id")
        ),
        sa.ForeignKeyConstraint(
            ["merchant_id"], ["bnpl.merchant.merchant_id"], name=op.f("fk_application_merchant_id")
        ),
        sa.ForeignKeyConstraint(
            ["product_category"],
            ["bnpl.product_category.code"],
            name=op.f("fk_application_product_category"),
        ),
        sa.PrimaryKeyConstraint("application_id", name=op.f("pk_application")),
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_application_customer_id"),
        "application",
        ["customer_id"],
        unique=False,
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_application_merchant_id"),
        "application",
        ["merchant_id"],
        unique=False,
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_application_transaction_date"),
        "application",
        ["transaction_date"],
        unique=False,
        schema="bnpl",
    )
    op.create_table(
        "contact_history",
        sa.Column("contact_id", sa.BigInteger(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("campaign_id", sa.Integer(), nullable=True),
        sa.Column("contacted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("channel", sa.String(length=8), nullable=False),
        sa.Column("outcome", sa.String(length=32), nullable=True),
        sa.CheckConstraint(
            "channel IN ('email', 'sms', 'app')", name=op.f("ck_contact_history_channel")
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["bnpl.campaign.campaign_id"],
            name=op.f("fk_contact_history_campaign_id"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["bnpl.customer.customer_id"],
            name=op.f("fk_contact_history_customer_id"),
        ),
        sa.PrimaryKeyConstraint("contact_id", name=op.f("pk_contact_history")),
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_contact_history_customer_id"),
        "contact_history",
        ["customer_id"],
        unique=False,
        schema="bnpl",
    )
    op.create_table(
        "customer_profile",
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("employment_type", sa.String(length=32), nullable=False),
        sa.Column("monthly_income", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("credit_score", sa.Integer(), nullable=False),
        sa.Column("app_usage_frequency", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["bnpl.customer.customer_id"],
            name=op.f("fk_customer_profile_customer_id"),
        ),
        sa.ForeignKeyConstraint(
            ["employment_type"],
            ["bnpl.employment_type.code"],
            name=op.f("fk_customer_profile_employment_type"),
        ),
        sa.PrimaryKeyConstraint("customer_id", name=op.f("pk_customer_profile")),
        schema="bnpl",
    )
    op.create_table(
        "campaign_target",
        sa.Column("campaign_id", sa.Integer(), nullable=False),
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("arm", sa.String(length=8), nullable=False),
        sa.CheckConstraint("arm IN ('treated', 'control')", name=op.f("ck_campaign_target_arm")),
        sa.ForeignKeyConstraint(
            ["application_id"],
            ["bnpl.application.application_id"],
            name=op.f("fk_campaign_target_application_id"),
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["bnpl.campaign.campaign_id"],
            name=op.f("fk_campaign_target_campaign_id"),
        ),
        sa.PrimaryKeyConstraint("campaign_id", "application_id", name=op.f("pk_campaign_target")),
        schema="bnpl",
    )
    op.create_table(
        "installment_schedule",
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("installment_number", sa.Integer(), nullable=False),
        sa.Column("due_date", sa.Date(), nullable=False),
        sa.Column("amount_due", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.ForeignKeyConstraint(
            ["application_id"],
            ["bnpl.application.application_id"],
            name=op.f("fk_installment_schedule_application_id"),
        ),
        sa.PrimaryKeyConstraint(
            "application_id", "installment_number", name=op.f("pk_installment_schedule")
        ),
        schema="bnpl",
    )
    op.create_table(
        "loan_outcome",
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("default_flag", sa.Boolean(), nullable=False),
        sa.Column("repayment_delay_days", sa.Integer(), nullable=False),
        sa.Column("missed_payments", sa.Integer(), nullable=False),
        sa.Column("risk_score", sa.Float(), nullable=True),
        sa.Column("customer_segment", sa.String(length=32), nullable=True),
        sa.Column("observed_at", sa.Date(), nullable=False),
        sa.ForeignKeyConstraint(
            ["application_id"],
            ["bnpl.application.application_id"],
            name=op.f("fk_loan_outcome_application_id"),
        ),
        sa.PrimaryKeyConstraint("application_id", name=op.f("pk_loan_outcome")),
        schema="bnpl",
    )
    op.create_table(
        "prediction",
        sa.Column("prediction_id", sa.BigInteger(), nullable=False),
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("pd", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(length=8), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column(
            "scored_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.CheckConstraint(
            "decision IN ('approve', 'reject', 'review')", name=op.f("ck_prediction_decision")
        ),
        sa.CheckConstraint("pd BETWEEN 0 AND 1", name=op.f("ck_prediction_pd_probability")),
        sa.ForeignKeyConstraint(
            ["application_id"],
            ["bnpl.application.application_id"],
            name=op.f("fk_prediction_application_id"),
        ),
        sa.PrimaryKeyConstraint("prediction_id", name=op.f("pk_prediction")),
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_prediction_application_id"),
        "prediction",
        ["application_id"],
        unique=False,
        schema="bnpl",
    )
    op.create_table(
        "explanation",
        sa.Column("prediction_id", sa.BigInteger(), nullable=False),
        sa.Column("method", sa.String(length=16), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("feature", sa.String(length=64), nullable=False),
        sa.Column("feature_value", sa.String(length=64), nullable=False),
        sa.Column("contribution", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(
            ["prediction_id"],
            ["bnpl.prediction.prediction_id"],
            name=op.f("fk_explanation_prediction_id"),
        ),
        sa.PrimaryKeyConstraint("prediction_id", "method", "rank", name=op.f("pk_explanation")),
        schema="bnpl",
    )


def downgrade() -> None:
    op.drop_table("explanation", schema="bnpl")
    op.drop_index(op.f("ix_prediction_application_id"), table_name="prediction", schema="bnpl")
    op.drop_table("prediction", schema="bnpl")
    op.drop_table("loan_outcome", schema="bnpl")
    op.drop_table("installment_schedule", schema="bnpl")
    op.drop_table("campaign_target", schema="bnpl")
    op.drop_table("customer_profile", schema="bnpl")
    op.drop_index(
        op.f("ix_contact_history_customer_id"), table_name="contact_history", schema="bnpl"
    )
    op.drop_table("contact_history", schema="bnpl")
    op.drop_index(op.f("ix_application_transaction_date"), table_name="application", schema="bnpl")
    op.drop_index(op.f("ix_application_merchant_id"), table_name="application", schema="bnpl")
    op.drop_index(op.f("ix_application_customer_id"), table_name="application", schema="bnpl")
    op.drop_table("application", schema="bnpl")
    op.drop_table("merchant", schema="bnpl")
    op.drop_index(op.f("ix_customer_country_code"), table_name="customer", schema="bnpl")
    op.drop_table("customer", schema="bnpl")
    op.drop_table("product_category", schema="bnpl")
    op.drop_table("employment_type", schema="bnpl")
    op.drop_table("country", schema="bnpl")
    op.drop_table("campaign", schema="bnpl")
    op.drop_table("audit_log", schema="bnpl")
    op.execute("DROP SCHEMA IF EXISTS bnpl")
