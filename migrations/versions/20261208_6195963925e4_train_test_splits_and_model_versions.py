"""Train/test splits, model versions, and the "never seen" guard on predictions.

The platform only scores applications a model has never seen: a trigger refuses
a prediction for an application that was in the training side of the model's
split (docs/agent/decisions.md, D16). customer_id and application_id are the
dataset's user_id (D14), so they lose their auto-increment counters.

Revision ID: 6195963925e4
Revises: fe0132f44c5d
Create Date: 2026-12-08 16:49:29.369217

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "6195963925e4"
down_revision: str | Sequence[str] | None = "fe0132f44c5d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


USER_ID_KEYS = (("customer", "customer_id"), ("application", "application_id"))

GUARD_FUNCTION = """
CREATE FUNCTION bnpl.refuse_seen_applications() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM bnpl.model_version mv
        JOIN bnpl.data_split_assignment a ON a.split_id = mv.split_id
        WHERE mv.model_version = NEW.model_version
          AND a.application_id = NEW.application_id
          AND a.partition = 'train'
    ) THEN
        RAISE EXCEPTION 'application % was used to train model %: the platform only '
            'scores applications the model has never seen', NEW.application_id, NEW.model_version
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$$
"""

GUARD_TRIGGER = """
CREATE TRIGGER prediction_unseen_only
BEFORE INSERT OR UPDATE OF application_id, model_version ON bnpl.prediction
FOR EACH ROW EXECUTE FUNCTION bnpl.refuse_seen_applications()
"""


def upgrade() -> None:
    op.create_table(
        "data_split",
        sa.Column("split_id", sa.String(length=16), nullable=False),
        sa.Column("id_column", sa.String(length=32), nullable=False),
        sa.Column("n_train", sa.Integer(), nullable=False),
        sa.Column("n_test", sa.Integer(), nullable=False),
        sa.Column(
            "registered_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("split_id", name=op.f("pk_data_split")),
        schema="bnpl",
    )
    op.create_table(
        "model_version",
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("split_id", sa.String(length=16), nullable=False),
        sa.Column("algorithm", sa.String(length=64), nullable=True),
        sa.Column(
            "registered_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["split_id"], ["bnpl.data_split.split_id"], name=op.f("fk_model_version_split_id")
        ),
        sa.PrimaryKeyConstraint("model_version", name=op.f("pk_model_version")),
        schema="bnpl",
    )
    op.create_index(
        op.f("ix_model_version_split_id"),
        "model_version",
        ["split_id"],
        unique=False,
        schema="bnpl",
    )
    op.create_table(
        "data_split_assignment",
        sa.Column("split_id", sa.String(length=16), nullable=False),
        sa.Column("application_id", sa.Integer(), nullable=False),
        sa.Column("partition", sa.String(length=8), nullable=False),
        sa.CheckConstraint(
            "partition IN ('train', 'test')", name=op.f("ck_data_split_assignment_partition")
        ),
        sa.ForeignKeyConstraint(
            ["application_id"],
            ["bnpl.application.application_id"],
            name=op.f("fk_data_split_assignment_application_id"),
        ),
        sa.ForeignKeyConstraint(
            ["split_id"],
            ["bnpl.data_split.split_id"],
            name=op.f("fk_data_split_assignment_split_id"),
        ),
        sa.PrimaryKeyConstraint(
            "split_id", "application_id", name=op.f("pk_data_split_assignment")
        ),
        schema="bnpl",
    )
    op.create_foreign_key(
        op.f("fk_prediction_model_version"),
        "prediction",
        "model_version",
        ["model_version"],
        ["model_version"],
        source_schema="bnpl",
        referent_schema="bnpl",
    )
    op.execute(GUARD_FUNCTION)
    op.execute(GUARD_TRIGGER)
    for table, column in USER_ID_KEYS:
        op.execute(f"ALTER TABLE bnpl.{table} ALTER COLUMN {column} DROP DEFAULT")
        op.execute(f"DROP SEQUENCE IF EXISTS bnpl.{table}_{column}_seq")


def downgrade() -> None:
    for table, column in USER_ID_KEYS:
        sequence = f"bnpl.{table}_{column}_seq"
        op.execute(f"CREATE SEQUENCE {sequence} OWNED BY bnpl.{table}.{column}")
        op.execute(
            f"ALTER TABLE bnpl.{table} ALTER COLUMN {column} SET DEFAULT nextval('{sequence}')"
        )
    op.execute("DROP TRIGGER IF EXISTS prediction_unseen_only ON bnpl.prediction")
    op.execute("DROP FUNCTION IF EXISTS bnpl.refuse_seen_applications()")
    op.drop_constraint(
        op.f("fk_prediction_model_version"), "prediction", schema="bnpl", type_="foreignkey"
    )
    op.drop_table("data_split_assignment", schema="bnpl")
    op.drop_index(op.f("ix_model_version_split_id"), table_name="model_version", schema="bnpl")
    op.drop_table("model_version", schema="bnpl")
    op.drop_table("data_split", schema="bnpl")
