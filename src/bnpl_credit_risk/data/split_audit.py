"""Structural checks that inform a split before inspecting the target."""

from dataclasses import dataclass

import pandas as pd
from loguru import logger


@dataclass(frozen=True)
class SplitAudit:
    id_column: str
    date_column: str

    def inspect(self, df: pd.DataFrame) -> pd.Series:
        """Count observed identity and record repetitions."""
        ids = df[self.id_column].dropna()
        days = pd.to_datetime(df[self.date_column], errors="coerce").dt.normalize()
        audit = pd.Series(
            {
                "Rows": len(df),
                "Missing customer IDs": df[self.id_column].isna().sum(),
                "Distinct customer IDs": ids.nunique(),
                "Rows with a repeated customer ID": ids.duplicated(keep=False).sum(),
                "Rows with an identical record": df.duplicated(keep=False).sum(),
                "Rows with an identical record ignoring customer ID": (
                    df.drop(columns=self.id_column).duplicated(keep=False).sum()
                ),
                "Missing or invalid transaction dates": days.isna().sum(),
            },
            name="Count",
        )
        log = logger.bind(pipeline="data.split_audit")
        log.info(
            "Identity audit rows={} distinct_ids={} repeated_id_rows={} duplicate_rows={} "
            "invalid_dates={}",
            audit["Rows"],
            audit["Distinct customer IDs"],
            audit["Rows with a repeated customer ID"],
            audit["Rows with an identical record"],
            audit["Missing or invalid transaction dates"],
        )
        if audit["Rows with an identical record"] or audit["Missing or invalid transaction dates"]:
            log.warning("Duplicate records or invalid dates found before splitting")
        return audit

    def monthly_coverage(self, df: pd.DataFrame) -> pd.Series:
        """Count applications by month, including months with no transactions."""
        dates = pd.to_datetime(df[self.date_column], errors="coerce").dropna()
        months = dates.dt.to_period("M")
        if months.empty:
            return months.value_counts().rename("Applications")
        calendar = pd.period_range(months.min(), months.max(), freq="M")
        coverage = months.value_counts().reindex(calendar, fill_value=0).rename("Applications")
        empty = coverage.index[coverage.eq(0)]
        log = logger.bind(pipeline="data.split_audit")
        log.info(
            "Monthly coverage first={} last={} months={} empty_months={}",
            calendar.min(),
            calendar.max(),
            len(calendar),
            len(empty),
        )
        if len(empty):
            log.warning("No transactions from {} to {}", empty.min(), empty.max())
        return coverage

    def compare(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        """Check the materialized split for date and customer overlap."""
        train_days = pd.to_datetime(train[self.date_column]).dt.normalize()
        test_days = pd.to_datetime(test[self.date_column]).dt.normalize()
        shared_days = len(set(train_days.dropna()) & set(test_days.dropna()))
        shared_ids = len(set(train[self.id_column].dropna()) & set(test[self.id_column].dropna()))
        log = logger.bind(pipeline="data.split_audit")
        log.info(
            "Split check train={} test={} train_last_day={} test_first_day={} "
            "shared_days={} shared_ids={}",
            len(train),
            len(test),
            train_days.max().date(),
            test_days.min().date(),
            shared_days,
            shared_ids,
        )
        if shared_days or shared_ids:
            log.warning(
                "Train and test overlap: shared_days={} shared_ids={}", shared_days, shared_ids
            )
        return pd.DataFrame(
            {
                "Applications": [len(train), len(test)],
                "First transaction day": [train_days.min().date(), test_days.min().date()],
                "Last transaction day": [train_days.max().date(), test_days.max().date()],
                "Shared transaction days": shared_days,
                "Shared customer IDs": shared_ids,
            },
            index=["Train", "Test"],
        )
