"""Campaigns: from a draft to contacts, approved by a person, measured with a control group (sprint S15).

1. `create_draft` saves a draft and its targets; a random share is drawn as the
   control group (seeded: the same targets and seed give the same group). The
   decision agent's `propose_action` calls it; it is the only write an agent makes.
2. `approve_campaign` is the human step, run from the command line: it records who
   approved and when, and writes one `contact_history` row per **treated** target, on
   the customer's preferred channel. No agent has a tool for it, and the database
   refuses an approved campaign without an approver.
3. `measure_campaign` compares, once their outcomes are known, the default rate of
   the contacted loans with the control group's: the measured uplift replaces the
   assumed one. Only loans whose outcome was observed after the contact count.

    make campaign-list
    make campaign-approve ID=3 BY="Jane Doe"
    make campaign-measure ID=3
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, insert, text, update

from bnpl_credit_risk.data_platform.db import SCHEMA, create_db_engine
from bnpl_credit_risk.data_platform.models import Campaign, CampaignTarget, ContactHistory

CONTROL_SHARE = 0.10
# Names the agents write under; an approval needs a person's name.
AGENT_NAMES = frozenset({"orchestrator", "sql_agent", "explain_agent", "decision_agent", "agent"})
INTERVAL = (0.05, 0.95)

TARGETS = f"""
SELECT t.application_id, t.arm, a.customer_id, c.preferred_channel
FROM {SCHEMA}.campaign_target t
JOIN {SCHEMA}.application a USING (application_id)
JOIN {SCHEMA}.customer c USING (customer_id)
WHERE t.campaign_id = :campaign_id
ORDER BY t.application_id
"""
OUTCOMES = f"""
SELECT t.arm, o.default_flag, p.pd
FROM {SCHEMA}.campaign_target t
JOIN {SCHEMA}.campaign c USING (campaign_id)
JOIN {SCHEMA}.loan_outcome o USING (application_id)
LEFT JOIN {SCHEMA}.v_portfolio p USING (application_id)
WHERE t.campaign_id = :campaign_id AND o.observed_at > c.approved_at::date
"""


def draw_control(targets: Sequence[int], share: float, rng: np.random.Generator) -> set[int]:
    """A random `share` of `targets` (taken in their sorted order), kept uncontacted."""
    if not 0 <= share < 1:
        raise ValueError("control share must be in [0, 1)")
    ordered = sorted(targets)
    picked = rng.choice(len(ordered), round(share * len(ordered)), replace=False)
    return {int(ordered[i]) for i in picked}


def create_draft(
    engine: Engine,
    name: str,
    targets: Sequence[int],
    assumed_uplift: float,
    cost_per_contact: float,
    created_by: str,
    seed: int,
    control_share: float = CONTROL_SHARE,
) -> tuple[int, set[int]]:
    """Save a draft prevention campaign; return its id and its control group."""
    if not targets:
        raise ValueError("A campaign needs at least one target")
    control = draw_control(targets, control_share, np.random.default_rng(seed))
    with engine.begin() as connection:
        campaign_id = connection.execute(
            insert(Campaign)
            .values(
                name=name,
                campaign_type="prevention",
                status="draft",
                assumed_uplift=assumed_uplift,
                cost_per_contact=cost_per_contact,
                created_by=created_by,
            )
            .returning(Campaign.campaign_id)
        ).scalar_one()
        connection.execute(
            insert(CampaignTarget),
            [
                {
                    "campaign_id": campaign_id,
                    "application_id": int(target),
                    "arm": "control" if target in control else "treated",
                }
                for target in sorted(targets)
            ],
        )
    return campaign_id, control


def _status(connection: Any, campaign_id: int) -> str:
    status = connection.execute(
        text(f"SELECT status FROM {SCHEMA}.campaign WHERE campaign_id = :id FOR UPDATE"),
        {"id": campaign_id},
    ).scalar_one_or_none()
    if status is None:
        raise ValueError(f"No campaign {campaign_id}")
    return str(status)


def approve_campaign(
    engine: Engine, campaign_id: int, approved_by: str, at: datetime | None = None
) -> dict[str, Any]:
    """A person approves a draft: the treated targets are contacted (contact_history)."""
    approver = approved_by.strip()
    if not approver or approver.lower() in AGENT_NAMES:
        raise PermissionError("A campaign is approved by a person: give your name")
    at = at or datetime.now(UTC)
    with engine.begin() as connection:
        if (status := _status(connection, campaign_id)) != "draft":
            raise ValueError(f"Campaign {campaign_id} is {status}: only a draft can be approved")
        targets = pd.read_sql(text(TARGETS), connection, params={"campaign_id": campaign_id})
        treated = targets[targets["arm"] == "treated"]
        connection.execute(
            update(Campaign)
            .where(Campaign.campaign_id == campaign_id)
            .values(status="approved", approved_by=approver, approved_at=at)
        )
        if not treated.empty:
            connection.execute(
                insert(ContactHistory),
                [
                    {
                        "customer_id": int(customer),
                        "campaign_id": campaign_id,
                        "contacted_at": at,
                        "channel": channel,
                    }
                    for customer, channel in zip(
                        treated["customer_id"], treated["preferred_channel"], strict=True
                    )
                ],
            )
    return {
        "campaign_id": campaign_id,
        "approved_by": approver,
        "approved_at": at.isoformat(),
        "contacted": len(treated),
        "control": int((targets["arm"] == "control").sum()),
    }


def cancel_campaign(engine: Engine, campaign_id: int) -> None:
    with engine.begin() as connection:
        if (status := _status(connection, campaign_id)) != "draft":
            raise ValueError(f"Campaign {campaign_id} is {status}: only a draft can be cancelled")
        connection.execute(
            update(Campaign).where(Campaign.campaign_id == campaign_id).values(status="cancelled")
        )


def measure_campaign(engine: Engine, campaign_id: int, seed: int = 42) -> dict[str, Any]:
    """Observed default rate of the contacted loans and of the control group, and the
    measured uplift (relative cut of the default rate) with a bootstrap interval."""
    with engine.connect() as connection:
        status = connection.execute(
            text(f"SELECT status FROM {SCHEMA}.campaign WHERE campaign_id = :id"),
            {"id": campaign_id},
        ).scalar_one_or_none()
        if status != "approved":
            raise ValueError(
                f"Campaign {campaign_id} is {status}: only an approved one is measured"
            )
        rows = pd.read_sql(text(OUTCOMES), connection, params={"campaign_id": campaign_id})
    arms = {arm: rows.loc[rows["arm"] == arm] for arm in ("treated", "control")}
    result: dict[str, Any] = {
        "campaign_id": campaign_id,
        **{
            arm: {
                "loans_with_outcome": len(frame),
                "observed_default_rate": float(frame["default_flag"].mean())
                if len(frame)
                else None,
                "average_pd": float(frame["pd"].mean()) if frame["pd"].notna().any() else None,
            }
            for arm, frame in arms.items()
        },
    }
    treated = arms["treated"]["default_flag"].to_numpy(dtype=float)
    control = arms["control"]["default_flag"].to_numpy(dtype=float)
    if not len(treated) or not len(control) or control.mean() == 0:
        return {**result, "measured_uplift": None, "note": "Not measurable yet: outcomes missing."}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(2000):
        base = rng.choice(control, len(control)).mean()
        if base > 0:
            samples.append(1 - rng.choice(treated, len(treated)).mean() / base)
    low, high = np.quantile(samples, INTERVAL)
    return {
        **result,
        "measured_uplift": float(1 - treated.mean() / control.mean()),
        "interval_90": [float(low), float(high)],
        "note": "Relative cut of the default rate, contacted vs control; small groups give wide intervals.",
    }


def list_campaigns(engine: Engine) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(
            text(
                f"SELECT c.campaign_id, c.name, c.status, c.assumed_uplift, c.cost_per_contact, "
                f"c.created_by, c.created_at, c.approved_by, c.approved_at, "
                f"count(*) FILTER (WHERE t.arm = 'treated') AS treated, "
                f"count(*) FILTER (WHERE t.arm = 'control') AS control "
                f"FROM {SCHEMA}.campaign c LEFT JOIN {SCHEMA}.campaign_target t USING (campaign_id) "
                f"GROUP BY c.campaign_id ORDER BY c.campaign_id"
            ),
            connection,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Review, approve and measure campaigns.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    approve = commands.add_parser("approve")
    approve.add_argument("campaign_id", type=int)
    approve.add_argument("--by", required=True, help="Your name: who approves")
    commands.add_parser("cancel").add_argument("campaign_id", type=int)
    commands.add_parser("measure").add_argument("campaign_id", type=int)
    args = parser.parse_args(argv)

    engine = create_db_engine()
    if args.command == "list":
        campaigns = list_campaigns(engine)
        print(campaigns.to_string(index=False) if len(campaigns) else "No campaign yet.")
    elif args.command == "approve":
        print(json.dumps(approve_campaign(engine, args.campaign_id, args.by), indent=2))
    elif args.command == "cancel":
        cancel_campaign(engine, args.campaign_id)
        print(f"Campaign {args.campaign_id} cancelled")
    else:
        print(json.dumps(measure_campaign(engine, args.campaign_id), indent=2))


if __name__ == "__main__":
    main()
