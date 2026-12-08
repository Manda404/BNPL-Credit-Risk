from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.evaluation.test_contract import FAIL, OK, WARNING, TestSetContract
from bnpl_credit_risk.exceptions import DataValidationError
from bnpl_credit_risk.models.boosting import CategoricalFrameAdapter, FittedBoostingModel


class _Estimator:
    def predict_proba(self, frame):
        return np.column_stack([np.full(len(frame), 0.7), np.full(len(frame), 0.3)])


def _frame(start: str, ids: range, employment: str = "Salaried") -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame(
        {
            "user_id": list(ids),
            "transaction_date": pd.date_range(start, periods=n, freq="D"),
            "credit_score": np.linspace(400, 800, n),
            "employment_type": [employment] * n,
            "default_flag": [0, 1] * (n // 2),
        }
    )


@pytest.fixture
def development():
    return _frame("2024-01-01", range(0, 40))


@pytest.fixture
def model(development):
    return FittedBoostingModel(
        model_name="CatBoost",
        estimator=_Estimator(),
        adapter=CategoricalFrameAdapter.fit(development, ["employment_type"]),
        feature_names=["credit_score", "employment_type"],
    )


def _status(result, check):
    return result.checks.loc[check, "status"]


def test_clean_test_set_passes(test_config, development, model):
    test = _frame("2024-03-01", range(100, 120))

    result = TestSetContract(test_config.data).check(test, model, development)

    assert result.passed
    assert set(result.checks["status"]) == {OK}


def test_unseen_category_and_out_of_bounds_block_evaluation(test_config, development, model):
    test = _frame("2024-03-01", range(100, 120), employment="Unemployed")
    test.loc[0, "credit_score"] = -5

    result = TestSetContract(test_config.data).check(test, model, development)

    assert _status(result, "Known categories: employment_type") == FAIL
    assert _status(result, "Data contract (bounds, categories, duplicate IDs)") == FAIL
    with pytest.raises(DataValidationError):
        result.raise_for_failures()


def test_missing_feature_single_class_and_overlap_fail(test_config, development, model):
    test = _frame("2024-01-20", range(30, 50)).drop(columns="credit_score")
    test["default_flag"] = 0

    result = TestSetContract(test_config.data).check(test, model, development)

    assert _status(result, "Model features present") == FAIL
    assert _status(result, "Target binary with both classes") == FAIL
    assert _status(result, "Test dates after development") == FAIL
    assert _status(result, "No customer shared with development") == FAIL


def test_higher_missing_rate_is_a_warning(test_config, development, model):
    test = _frame("2024-03-01", range(100, 120))
    test.loc[test.index[:10], "credit_score"] = np.nan

    result = TestSetContract(test_config.data).check(test, model, development)

    assert _status(result, "Missing rate close to development") == WARNING
    assert result.passed
