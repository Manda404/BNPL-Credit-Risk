"""Check the reserved test set before the final evaluation (notebook 06).

The frozen model only reports a trustworthy test metric if the test rows are
what it expects: its own features, valid values, categories it has seen, a
binary target with both classes, and dates after the development period.
Each check returns OK, WARNING or FAIL; any FAIL blocks the evaluation.

No prediction is made here: the checks read the data, never the model output.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from loguru import logger

from bnpl_credit_risk.data.schemas import DataSchema
from bnpl_credit_risk.data.validation import BNPLDataValidator
from bnpl_credit_risk.exceptions import DataValidationError
from bnpl_credit_risk.features.selected_features import SelectedFeatures
from bnpl_credit_risk.models.boosting import FittedBoostingModel
from bnpl_credit_risk.settings import DataConfig

OK, WARNING, FAIL = "OK", "WARNING", "FAIL"


@dataclass(frozen=True)
class TestContractResult:
    __test__ = False  # not a pytest test class

    checks: pd.DataFrame
    test_df: pd.DataFrame

    @property
    def passed(self) -> bool:
        return not self.checks["status"].eq(FAIL).any()

    @property
    def failures(self) -> list[str]:
        failed = self.checks[self.checks["status"].eq(FAIL)]
        return [f"{check}: {detail}" for check, detail in failed["detail"].items()]

    def raise_for_failures(self) -> None:
        if not self.passed:
            raise DataValidationError(
                "The test set violates the evaluation contract; final evaluation is blocked",
                violations=self.failures,
            )


@dataclass(frozen=True)
class TestSetContract:
    """Compare the test set with the frozen model and the development data."""

    __test__ = False  # not a pytest test class

    data_config: DataConfig
    max_unseen_category_rate: float = 0.01
    max_missing_rate_increase: float = 0.05

    def check(
        self,
        test_df: pd.DataFrame,
        model: FittedBoostingModel,
        development_df: pd.DataFrame,
        selected_features: SelectedFeatures | None = None,
    ) -> TestContractResult:
        rows: list[tuple[str, str, str]] = []
        features = list(model.feature_names)
        present = [name for name in features if name in test_df]
        missing = [name for name in features if name not in test_df]
        target = self.data_config.target_column

        rows.append(
            (
                "Model features present",
                FAIL if missing else OK,
                f"missing: {missing}" if missing else f"{len(features)} features found",
            )
        )
        if selected_features is not None:
            same = selected_features.feature_names == features
            rows.append(
                (
                    "Model features match selected_features.yaml",
                    OK if same else WARNING,
                    "identical"
                    if same
                    else (
                        f"model={features} yaml={selected_features.feature_names}; "
                        "the YAML changed after training, re-run notebook 05"
                    ),
                )
            )
        rows.append(self._target(test_df, target))
        rows.append(self._numeric_types(test_df, present, model))
        rows.append(self._data_contract(test_df, present, model))
        rows.extend(self._unseen_categories(test_df, model))
        rows.append(self._missing_rates(test_df, development_df, present))
        rows.extend(self._chronology_and_identity(test_df, development_df))

        checks = pd.DataFrame(rows, columns=["check", "status", "detail"]).set_index("check")
        result = TestContractResult(checks=checks, test_df=test_df)
        log = logger.bind(pipeline="evaluation.test_contract")
        counts = checks["status"].value_counts().to_dict()
        log.info("Test contract rows={} checks={} result={}", len(test_df), len(checks), counts)
        for check, row in checks[checks["status"].ne(OK)].iterrows():
            (log.error if row["status"] == FAIL else log.warning)("{}: {}", check, row["detail"])
        return result

    def _target(self, df: pd.DataFrame, target: str) -> tuple[str, str, str]:
        if target not in df:
            return ("Target binary with both classes", FAIL, f"column {target} is missing")
        values = df[target]
        invalid = int((values.notna() & ~values.isin([0, 1])).sum())
        n_missing = int(values.isna().sum())
        classes = sorted(values.dropna().unique().tolist())
        if invalid or n_missing or set(classes) != {0, 1}:
            return (
                "Target binary with both classes",
                FAIL,
                f"classes={classes} missing={n_missing} non_binary={invalid}",
            )
        return (
            "Target binary with both classes",
            OK,
            f"default rate {values.mean():.2%} on {len(values)} rows",
        )

    @staticmethod
    def _numeric_types(
        df: pd.DataFrame, present: list[str], model: FittedBoostingModel
    ) -> tuple[str, str, str]:
        categorical = set(model.adapter.categorical_features)
        wrong = [
            name
            for name in present
            if name not in categorical and not pd.api.types.is_numeric_dtype(df[name])
        ]
        return (
            "Numeric features have numeric types",
            FAIL if wrong else OK,
            f"not numeric: {wrong}" if wrong else "all numeric",
        )

    def _data_contract(
        self, df: pd.DataFrame, present: list[str], model: FittedBoostingModel
    ) -> tuple[str, str, str]:
        """Bounds, allowed categories, duplicate IDs and missing target: the notebook 01 rules."""
        config = self.data_config
        columns = [config.id_column, config.target_column, *present]
        categorical = set(model.adapter.categorical_features)
        schema = DataSchema(
            id_column=config.id_column,
            date_column=config.date_column,
            target_column=config.target_column,
            required_columns=[
                name for name in [config.id_column, config.target_column] if name in df
            ],
            numeric_columns=[name for name in present if name not in categorical],
            categorical_columns=[name for name in present if name in categorical],
            bounds={k: v for k, v in config.bounds.items() if k in columns},
            allowed_values={k: v for k, v in config.allowed_values.items() if k in columns},
        )
        # "warn" collects every issue without raising; the decision is made here.
        result = BNPLDataValidator(schema, strategy="warn").validate(df)
        issues = result.row_issue_counts
        return (
            "Data contract (bounds, categories, duplicate IDs)",
            FAIL if issues else OK,
            f"{issues}" if issues else "no violation",
        )

    def _unseen_categories(
        self, df: pd.DataFrame, model: FittedBoostingModel
    ) -> list[tuple[str, str, str]]:
        """A category absent from training becomes missing in the model, silently."""
        rows = []
        for name, known in model.adapter.categories.items():
            if name not in df:
                continue
            values = df[name].dropna().astype("string")
            unseen = values[~values.isin(known)]
            rate = len(unseen) / len(df) if len(df) else 0.0
            status = OK if rate == 0 else FAIL if rate > self.max_unseen_category_rate else WARNING
            detail = (
                "all categories seen in training"
                if rate == 0
                else f"{rate:.2%} rows with {sorted(unseen.unique().tolist())}"
            )
            rows.append((f"Known categories: {name}", status, detail))
        return rows

    def _missing_rates(
        self, test_df: pd.DataFrame, development_df: pd.DataFrame, present: list[str]
    ) -> tuple[str, str, str]:
        increase = (
            test_df[present].isna().mean() - development_df[present].isna().mean()
        ).sort_values(ascending=False)
        worse = increase[increase > self.max_missing_rate_increase]
        return (
            "Missing rate close to development",
            WARNING if len(worse) else OK,
            (
                f"higher in test: {worse.round(3).to_dict()}"
                if len(worse)
                else f"max increase {max(increase.max(), 0):.2%}"
            ),
        )

    def _chronology_and_identity(
        self, test_df: pd.DataFrame, development_df: pd.DataFrame
    ) -> list[tuple[str, str, str]]:
        date, identifier = self.data_config.date_column, self.data_config.id_column
        rows = []
        if date in test_df and date in development_df:
            development_end = pd.to_datetime(development_df[date]).max()
            test_start = pd.to_datetime(test_df[date]).min()
            rows.append(
                (
                    "Test dates after development",
                    OK if test_start > development_end else FAIL,
                    f"development ends {development_end.date()}, test starts {test_start.date()}",
                )
            )
        if identifier in test_df and identifier in development_df:
            shared = len(set(test_df[identifier]) & set(development_df[identifier]))
            rows.append(
                (
                    "No customer shared with development",
                    FAIL if shared else OK,
                    f"{shared} shared IDs",
                )
            )
        return rows
