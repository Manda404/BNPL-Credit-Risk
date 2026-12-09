"""Schema of the operational database (docs/agent/README.md, sections 4.3 and 4.6).

The split between `application` (known when the customer applies) and
`loan_outcome` (known only after the loan is granted) is the leakage guard of
the project, written into the schema: scoring reads the former, never the latter.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from bnpl_credit_risk.data_platform.db import SCHEMA

Money = Numeric(12, 2)


class Base(DeclarativeBase):
    # Explicit constraint names, so migrations stay stable and readable.
    metadata = MetaData(
        schema=SCHEMA,
        naming_convention={
            "pk": "pk_%(table_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "ix": "ix_%(table_name)s_%(column_0_name)s",
        },
    )


# --------------------------------------------------------------------------- #
# Reference tables (values of the dataset) and synthetic join tables
# --------------------------------------------------------------------------- #
class Country(Base):
    __tablename__ = "country"

    code: Mapped[str] = mapped_column(String(2), primary_key=True)  # ISO 3166-1 alpha-2
    name: Mapped[str] = mapped_column(String(64), unique=True)  # value of `location`
    currency: Mapped[str] = mapped_column(String(3))
    timezone: Mapped[str] = mapped_column(String(64))


class ProductCategory(Base):
    __tablename__ = "product_category"

    code: Mapped[str] = mapped_column(String(32), primary_key=True)  # value of the dataset
    label: Mapped[str] = mapped_column(String(64))
    avg_margin: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))


class EmploymentType(Base):
    __tablename__ = "employment_type"

    code: Mapped[str] = mapped_column(String(32), primary_key=True)  # value of the dataset
    label: Mapped[str] = mapped_column(String(64))


class Merchant(Base):
    __tablename__ = "merchant"

    merchant_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    category_code: Mapped[str] = mapped_column(ForeignKey("product_category.code"))
    country_code: Mapped[str] = mapped_column(ForeignKey("country.code"))


# --------------------------------------------------------------------------- #
# Customers and applications
# --------------------------------------------------------------------------- #
class Customer(Base):
    """Synthetic identity (PII). Never sent to the model; masked for the agent."""

    __tablename__ = "customer"
    __table_args__ = (
        CheckConstraint("preferred_channel IN ('email', 'sms', 'app')", name="channel"),
    )

    customer_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=False
    )  # = user_id
    source_user_id: Mapped[int] = mapped_column(Integer, unique=True)  # `user_id` of the CSV
    email: Mapped[str] = mapped_column(String(254), unique=True)
    full_name: Mapped[str] = mapped_column(String(128))
    phone: Mapped[str] = mapped_column(String(32))
    city: Mapped[str] = mapped_column(String(64))
    country_code: Mapped[str] = mapped_column(ForeignKey("country.code"), index=True)
    signup_date: Mapped[date] = mapped_column(Date)
    preferred_channel: Mapped[str] = mapped_column(String(8))


class CustomerProfile(Base):
    """What is known about the customer when they apply."""

    __tablename__ = "customer_profile"

    customer_id: Mapped[int] = mapped_column(ForeignKey("customer.customer_id"), primary_key=True)
    age: Mapped[int] = mapped_column(Integer)
    employment_type: Mapped[str] = mapped_column(ForeignKey("employment_type.code"))
    monthly_income: Mapped[Decimal] = mapped_column(Money)
    credit_score: Mapped[int] = mapped_column(Integer)
    app_usage_frequency: Mapped[float] = mapped_column(Float)


class Application(Base):
    """One BNPL purchase request: only information available at decision time."""

    __tablename__ = "application"
    __table_args__ = (
        CheckConstraint("purchase_amount > 0", name="purchase_amount_positive"),
        CheckConstraint("bnpl_installments > 0", name="installments_positive"),
    )

    application_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=False
    )  # = user_id
    customer_id: Mapped[int] = mapped_column(ForeignKey("customer.customer_id"), index=True)
    merchant_id: Mapped[int] = mapped_column(ForeignKey("merchant.merchant_id"), index=True)
    product_category: Mapped[str] = mapped_column(ForeignKey("product_category.code"))
    purchase_amount: Mapped[Decimal] = mapped_column(Money)
    bnpl_installments: Mapped[int] = mapped_column(Integer)
    debt_to_income_ratio: Mapped[float] = mapped_column(Float)
    transaction_date: Mapped[date] = mapped_column(Date, index=True)


class LoanOutcome(Base):
    """Known only after the loan is granted: never readable by scoring (leakage guard)."""

    __tablename__ = "loan_outcome"

    application_id: Mapped[int] = mapped_column(
        ForeignKey("application.application_id"), primary_key=True
    )
    default_flag: Mapped[bool]
    repayment_delay_days: Mapped[int] = mapped_column(Integer)
    missed_payments: Mapped[int] = mapped_column(Integer)
    risk_score: Mapped[float | None] = mapped_column(Float)  # leaky, see configs/features.yaml
    customer_segment: Mapped[str | None] = mapped_column(String(32))  # derived from risk_score
    observed_at: Mapped[date] = mapped_column(Date)


class InstallmentSchedule(Base):
    __tablename__ = "installment_schedule"

    application_id: Mapped[int] = mapped_column(
        ForeignKey("application.application_id"), primary_key=True
    )
    installment_number: Mapped[int] = mapped_column(Integer, primary_key=True)
    due_date: Mapped[date] = mapped_column(Date)
    amount_due: Mapped[Decimal] = mapped_column(Money)


# --------------------------------------------------------------------------- #
# Train/test splits and model versions: which users each model has seen
# --------------------------------------------------------------------------- #
class DataSplit(Base):
    """One train/test partition of the dataset (`split_manifest.json`, D16)."""

    __tablename__ = "data_split"

    split_id: Mapped[str] = mapped_column(String(16), primary_key=True)  # split_fingerprint()
    id_column: Mapped[str] = mapped_column(String(32))
    n_train: Mapped[int] = mapped_column(Integer)
    n_test: Mapped[int] = mapped_column(Integer)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class DataSplitAssignment(Base):
    """Side of the split of each application: `train` (seen by the model) or `test`."""

    __tablename__ = "data_split_assignment"
    __table_args__ = (CheckConstraint("partition IN ('train', 'test')", name="partition"),)

    split_id: Mapped[str] = mapped_column(ForeignKey("data_split.split_id"), primary_key=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("application.application_id"), primary_key=True
    )
    partition: Mapped[str] = mapped_column(String(8))


class ModelVersion(Base):
    """An approved model (artifacts/models/<version>) and the split it was trained on."""

    __tablename__ = "model_version"

    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    split_id: Mapped[str] = mapped_column(ForeignKey("data_split.split_id"), index=True)
    algorithm: Mapped[str | None] = mapped_column(String(64))
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# --------------------------------------------------------------------------- #
# Model outputs
# --------------------------------------------------------------------------- #
class Prediction(Base):
    __tablename__ = "prediction"
    __table_args__ = (
        CheckConstraint("pd BETWEEN 0 AND 1", name="pd_probability"),
        CheckConstraint("decision IN ('approve', 'reject', 'review')", name="decision"),
    )

    prediction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("application.application_id"), index=True
    )
    # A trigger refuses applications the model saw in training (migration "split").
    model_version: Mapped[str] = mapped_column(ForeignKey("model_version.model_version"))
    pd: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(8))
    threshold: Mapped[float] = mapped_column(Float)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Explanation(Base):
    """Top contributions of one prediction, for one method (shap, lime, ...)."""

    __tablename__ = "explanation"

    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("prediction.prediction_id"), primary_key=True
    )
    method: Mapped[str] = mapped_column(String(16), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    feature: Mapped[str] = mapped_column(String(64))
    feature_value: Mapped[str] = mapped_column(String(64))
    contribution: Mapped[float] = mapped_column(Float)


class MonitoringReport(Base):
    """One cohort (month of application) of one monitoring run: how the model did on
    it, once all its outcomes are known (data_platform/monitoring.py)."""

    __tablename__ = "monitoring_report"

    model_version: Mapped[str] = mapped_column(
        ForeignKey("model_version.model_version"), primary_key=True
    )
    as_of: Mapped[date] = mapped_column(Date, primary_key=True)
    cohort: Mapped[date] = mapped_column(Date, primary_key=True)
    applications: Mapped[int] = mapped_column(Integer)
    mature: Mapped[bool] = mapped_column(Boolean)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)
    alerts: Mapped[list[str]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- #
# Campaigns and actions
# --------------------------------------------------------------------------- #
class Campaign(Base):
    __tablename__ = "campaign"
    __table_args__ = (
        CheckConstraint("campaign_type IN ('prevention', 'reactivation')", name="type"),
        CheckConstraint("status IN ('draft', 'approved', 'cancelled', 'done')", name="status"),
        # A human must approve: no approved campaign without an approver.
        CheckConstraint(
            "status = 'draft' OR status = 'cancelled' OR approved_by IS NOT NULL",
            name="approved_by_human",
        ),
    )

    campaign_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    campaign_type: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), server_default="draft")
    assumed_uplift: Mapped[float | None] = mapped_column(Float)
    cost_per_contact: Mapped[Decimal | None] = mapped_column(Money)
    created_by: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    approved_by: Mapped[str | None] = mapped_column(String(64))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CampaignTarget(Base):
    __tablename__ = "campaign_target"
    __table_args__ = (CheckConstraint("arm IN ('treated', 'control')", name="arm"),)

    campaign_id: Mapped[int] = mapped_column(ForeignKey("campaign.campaign_id"), primary_key=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("application.application_id"), primary_key=True
    )
    arm: Mapped[str] = mapped_column(String(8))  # `group` is a reserved SQL word


class ContactHistory(Base):
    __tablename__ = "contact_history"
    __table_args__ = (CheckConstraint("channel IN ('email', 'sms', 'app')", name="channel"),)

    contact_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customer.customer_id"), index=True)
    campaign_id: Mapped[int | None] = mapped_column(ForeignKey("campaign.campaign_id"))
    contacted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    channel: Mapped[str] = mapped_column(String(8))
    outcome: Mapped[str | None] = mapped_column(String(32))


class AuditLog(Base):
    """Who asked what, which agent and tool answered, with which SQL and model version."""

    __tablename__ = "audit_log"

    event_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    user_name: Mapped[str] = mapped_column(String(64))
    agent: Mapped[str | None] = mapped_column(String(32))
    question: Mapped[str | None] = mapped_column(Text)
    tool: Mapped[str | None] = mapped_column(String(64))
    arguments: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    sql_text: Mapped[str | None] = mapped_column(Text)
    model_version: Mapped[str | None] = mapped_column(String(64))
