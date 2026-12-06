"""Structural checks that inform a split before inspecting the target."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitAudit:
    id_column: str
    date_column: str

    def inspect(self, df: pd.DataFrame) -> pd.Series:
        """Count observed identity and record repetitions."""
        ids = df[self.id_column].dropna()
        days = pd.to_datetime(df[self.date_column], errors="coerce").dt.normalize()
        return pd.Series(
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

    def monthly_coverage(self, df: pd.DataFrame) -> pd.Series:
        """Count applications by month, including months with no transactions."""
        dates = pd.to_datetime(df[self.date_column], errors="coerce").dropna()
        months = dates.dt.to_period("M")
        if months.empty:
            return months.value_counts().rename("Applications")
        calendar = pd.period_range(months.min(), months.max(), freq="M")
        return months.value_counts().reindex(calendar, fill_value=0).rename("Applications")

    def compare(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        """Check the materialized split for date and customer overlap."""
        train_days = pd.to_datetime(train[self.date_column]).dt.normalize()
        test_days = pd.to_datetime(test[self.date_column]).dt.normalize()
        shared_days = len(set(train_days.dropna()) & set(test_days.dropna()))
        shared_ids = len(set(train[self.id_column].dropna()) & set(test[self.id_column].dropna()))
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
