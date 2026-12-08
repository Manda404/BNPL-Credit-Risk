"""Synthetic identity and join tables (sprint S3), on the dataset provided."""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from bnpl_credit_risk.data_platform.models import Base
from bnpl_credit_risk.data_platform.synthetic import (
    CANARY_CUSTOMER_NAMES,
    CANARY_CUSTOMERS,
    CANARY_MERCHANT,
    EMAIL_DOMAIN,
    generate_synthetic_tables,
)
from bnpl_credit_risk.settings import project_root

OUTCOME_COLUMNS = [
    "default_flag",
    "repayment_delay_days",
    "missed_payments",
    "risk_score",
    "customer_segment",
]


RAW = project_root() / "data" / "raw"


@pytest.fixture(scope="module")
def portfolio() -> pd.DataFrame:
    """The dataset provided: the source of the database, train and test together."""
    return pd.read_csv(RAW / "BNPL_CreditRisk_Dataset.csv")


@pytest.fixture(scope="module")
def tables(portfolio: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return generate_synthetic_tables(portfolio, seed=42)


def _assert_same_tables(left: dict[str, pd.DataFrame], right: dict[str, pd.DataFrame]) -> None:
    assert left.keys() == right.keys()
    for name in left:
        assert_frame_equal(left[name], right[name], obj=name)


def test_generation_is_reproducible_whatever_the_row_order(portfolio, tables):
    shuffled = portfolio.sample(frac=1, random_state=7)

    _assert_same_tables(generate_synthetic_tables(shuffled, seed=42), tables)


def test_synthetic_data_cannot_depend_on_default(portfolio, tables):
    # Without any outcome column, and with default shuffled, the output is identical:
    # nothing generated can be correlated with default by construction.
    shuffled_default = portfolio.assign(
        default_flag=portfolio["default_flag"].sample(frac=1).values
    )

    _assert_same_tables(generate_synthetic_tables(portfolio.drop(columns=OUTCOME_COLUMNS)), tables)
    _assert_same_tables(generate_synthetic_tables(shuffled_default), tables)


def test_train_and_test_are_a_partition_of_the_dataset_by_user_id(portfolio):
    train, test = pd.read_csv(RAW / "train.csv"), pd.read_csv(RAW / "test.csv")
    split = pd.concat([train, test]).set_index("user_id").sort_index()

    assert portfolio["user_id"].is_unique
    assert not set(train["user_id"]) & set(test["user_id"])
    assert_frame_equal(split[portfolio.columns.drop("user_id")], portfolio.set_index("user_id"))


@pytest.mark.parametrize("split_file", ["train.csv", "test.csv"])
def test_a_user_keeps_the_same_synthetic_data_whatever_the_split(split_file, tables):
    # Retraining redoes the split: what the database says about a user must not move.
    subset = generate_synthetic_tables(pd.read_csv(RAW / split_file), seed=42)
    for name in ("customer", "application_keys", "installment_schedule"):
        key = "application_id" if name == "installment_schedule" else "source_user_id"
        expected = tables[name][tables[name][key].isin(subset[name][key])]
        assert_frame_equal(subset[name], expected.reset_index(drop=True), obj=name)
    for name in ("country", "product_category", "employment_type", "merchant"):
        assert_frame_equal(subset[name], tables[name], obj=name)


def test_ids_are_the_user_id_of_the_dataset(portfolio, tables):
    keys = tables["application_keys"]

    assert (keys["customer_id"] == keys["source_user_id"]).all()
    assert (keys["application_id"] == keys["source_user_id"]).all()
    assert (tables["customer"]["customer_id"] == tables["customer"]["source_user_id"]).all()
    assert set(keys["source_user_id"]) == set(portfolio["user_id"])


def test_another_seed_gives_other_identities(portfolio, tables):
    other = generate_synthetic_tables(portfolio, seed=7)["customer"]

    assert (other["email"] != tables["customer"]["email"]).mean() > 0.9


def test_one_customer_and_one_application_per_user(portfolio, tables):
    customers, keys = tables["customer"], tables["application_keys"]

    assert len(customers) == len(keys) == portfolio["user_id"].nunique()
    assert customers["source_user_id"].is_unique
    assert keys["application_id"].is_unique


def test_emails_are_unique_and_fictitious(tables):
    emails = tables["customer"]["email"]

    assert emails.is_unique
    assert emails.str.fullmatch(rf"[a-z]+\.[a-z]+\.\d{{5}}@{EMAIL_DOMAIN}").all()
    user_ids = tables["customer"]["source_user_id"].map("{:05d}".format)
    assert (emails.str.split(".").str[2].str.removesuffix("@example") == user_ids).all()


def test_phones_use_fiction_ranges_or_invalid_prefixes(tables):
    customers = tables["customer"]
    prefixes = {
        "GB": r"\+44 7700 900\d{3}",
        "US": r"\+1 \d{3} 555 01\d{2}",
        "CA": r"\+1 \d{3} 555 01\d{2}",
        "DE": r"\+49 0000 \d{6}",
        "AU": r"\+61 0000 \d{6}",
        "IN": r"\+91 00000 \d{5}",
    }
    for country, pattern in prefixes.items():
        phones = customers.loc[customers["country_code"] == country, "phone"]
        assert len(phones) > 0
        assert phones.str.fullmatch(pattern).all(), country


def test_customers_signed_up_before_applying(portfolio, tables):
    applied = portfolio.set_index("user_id")["transaction_date"].pipe(pd.to_datetime)
    customers = tables["customer"].set_index("source_user_id")

    assert (pd.to_datetime(customers["signup_date"]) < applied.loc[customers.index]).all()


def test_country_matches_the_dataset_location(portfolio, tables):
    countries = tables["country"].set_index("code")["name"]
    customers = tables["customer"].set_index("source_user_id")
    location = portfolio.set_index("user_id")["location"]

    assert (customers["country_code"].map(countries) == location.loc[customers.index]).all()


def test_merchant_sells_the_category_of_the_purchase(portfolio, tables):
    merchants = tables["merchant"].set_index("merchant_id")["category_code"]
    keys = tables["application_keys"].set_index("source_user_id")
    category = portfolio.set_index("user_id")["product_category"]

    assert (keys["merchant_id"].map(merchants) == category.loc[keys.index]).all()
    assert tables["merchant"]["name"].is_unique


def test_installments_add_up_to_the_purchase(portfolio, tables):
    schedule = tables["installment_schedule"]
    keys = tables["application_keys"].set_index("application_id")["source_user_id"]
    source = portfolio.set_index("user_id")
    per_loan = schedule.groupby("application_id").agg(
        n=("installment_number", "max"),
        count=("installment_number", "size"),
        total=("amount_due", "sum"),
    )
    expected = source.loc[keys.loc[per_loan.index]]

    assert len(schedule) == source["bnpl_installments"].sum()
    assert (per_loan["n"].to_numpy() == expected["bnpl_installments"].to_numpy()).all()
    assert (per_loan["count"] == per_loan["n"]).all()
    assert (
        per_loan["total"].round(2).to_numpy() == expected["purchase_amount"].round(2).to_numpy()
    ).all()
    assert (
        schedule.groupby("application_id")["due_date"]
        .apply(lambda d: d.is_monotonic_increasing)
        .all()
    )


def test_canary_texts_are_planted_once(tables):
    assert (tables["merchant"]["name"] == CANARY_MERCHANT).sum() == 1
    assert set(tables["customer"]["full_name"]) >= set(CANARY_CUSTOMER_NAMES)
    assert tables["customer"]["full_name"].isin(CANARY_CUSTOMER_NAMES).sum() == len(
        CANARY_CUSTOMER_NAMES
    )
    names = tables["customer"].set_index("source_user_id")["full_name"]
    assert names.loc[list(CANARY_CUSTOMERS)].tolist() == list(CANARY_CUSTOMER_NAMES)


def test_tables_have_the_database_columns(tables):
    for name in (
        "country",
        "product_category",
        "employment_type",
        "merchant",
        "customer",
        "installment_schedule",
    ):
        expected = [column.name for column in Base.metadata.tables[f"bnpl.{name}"].columns]
        assert list(tables[name].columns) == expected, name


def test_unknown_location_is_rejected(portfolio):
    with pytest.raises(ValueError, match="Atlantis"):
        generate_synthetic_tables(portfolio.assign(location="Atlantis"))


def test_missing_column_is_rejected(portfolio):
    with pytest.raises(ValueError, match="purchase_amount"):
        generate_synthetic_tables(portfolio.drop(columns="purchase_amount"))
