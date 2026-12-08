from __future__ import annotations

import json

import pandas as pd
import pytest

from bnpl_credit_risk.data.partitioning import (
    SPLIT_MANIFEST_FILENAME,
    model_split_record,
    save_train_test_csv,
    split_fingerprint,
    stratified_train_test_split,
)
from bnpl_credit_risk.exceptions import ConfigError, DataValidationError


def test_stratified_split_uses_ten_percent_for_test_by_default(sample_df):
    original = sample_df.copy(deep=True)

    split = stratified_train_test_split(sample_df, target_column="default_flag")

    assert len(split.train) == 180
    assert len(split.test) == 20
    assert len(split.train) + len(split.test) == len(sample_df)
    assert abs(split.train["default_flag"].mean() - sample_df["default_flag"].mean()) < 0.01
    assert abs(split.test["default_flag"].mean() - sample_df["default_flag"].mean()) < 0.01
    pd.testing.assert_frame_equal(sample_df, original)


def test_stratified_split_is_reproducible(sample_df):
    first = stratified_train_test_split(sample_df, target_column="default_flag", random_seed=17)
    second = stratified_train_test_split(sample_df, target_column="default_flag", random_seed=17)

    pd.testing.assert_frame_equal(first.train, second.train)
    pd.testing.assert_frame_equal(first.test, second.test)


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.1])
def test_stratified_split_rejects_invalid_test_size(sample_df, test_size):
    with pytest.raises(ConfigError, match="test_size"):
        stratified_train_test_split(
            sample_df,
            target_column="default_flag",
            test_size=test_size,
        )


def test_stratified_split_rejects_missing_target(sample_df):
    with pytest.raises(DataValidationError, match="missing"):
        stratified_train_test_split(
            sample_df.drop(columns=["default_flag"]), target_column="default_flag"
        )


def test_save_train_test_csv_writes_without_index(sample_df, tmp_path):
    split = stratified_train_test_split(sample_df, target_column="default_flag")

    paths = save_train_test_csv(split.train, split.test, output_dir=tmp_path)

    saved_train = pd.read_csv(paths.train_path)
    saved_test = pd.read_csv(paths.test_path)
    assert paths.train_path == tmp_path / "train.csv"
    assert paths.test_path == tmp_path / "test.csv"
    assert "Unnamed: 0" not in saved_train.columns
    assert "Unnamed: 0" not in saved_test.columns
    assert len(saved_train) == 180
    assert len(saved_test) == 20


def test_save_train_test_csv_rejects_nested_filename(sample_df, tmp_path):
    split = stratified_train_test_split(sample_df, target_column="default_flag")

    with pytest.raises(ConfigError, match="filename"):
        save_train_test_csv(
            split.train,
            split.test,
            output_dir=tmp_path,
            train_filename="nested/train.csv",
        )


def test_split_fingerprint_ignores_order_but_not_sides():
    reference = split_fingerprint([1, 2, 3], [4, 5])

    assert split_fingerprint([3, 1, 2], [5, 4]) == reference
    assert split_fingerprint([1, 2], [3, 4, 5]) != reference  # user 3 moved to test
    assert split_fingerprint([1, 2, 3, 4, 5], []) != reference


def test_saving_a_split_writes_its_manifest(sample_df, tmp_path):
    split = stratified_train_test_split(sample_df, target_column="default_flag")

    paths = save_train_test_csv(split.train, split.test, output_dir=tmp_path)

    manifest = json.loads((tmp_path / SPLIT_MANIFEST_FILENAME).read_text())
    assert paths.manifest_path == tmp_path / SPLIT_MANIFEST_FILENAME
    assert manifest["split_id"] == paths.split_id
    assert manifest["split_id"] == split_fingerprint(split.train["user_id"], split.test["user_id"])
    assert (manifest["n_train"], manifest["n_test"]) == (180, 20)
    assert manifest["id_column"] == "user_id"


def test_same_split_saved_twice_keeps_its_id(sample_df, tmp_path):
    split = stratified_train_test_split(sample_df, target_column="default_flag")

    first = save_train_test_csv(split.train, split.test, output_dir=tmp_path / "a")
    again = save_train_test_csv(
        split.train.sample(frac=1, random_state=1), split.test, output_dir=tmp_path / "b"
    )

    assert first.split_id == again.split_id


def test_no_manifest_without_id_column(sample_df, tmp_path):
    split = stratified_train_test_split(sample_df, target_column="default_flag")

    paths = save_train_test_csv(
        split.train.drop(columns="user_id"), split.test.drop(columns="user_id"), output_dir=tmp_path
    )

    assert paths.manifest_path is None and paths.split_id is None
    assert not (tmp_path / SPLIT_MANIFEST_FILENAME).exists()


def test_model_split_record_lists_the_users_seen():
    record = model_split_record([3, 1], [2], "user_id")

    assert record == {
        "split_id": split_fingerprint([1, 3], [2]),
        "id_column": "user_id",
        "train_ids": [1, 3],
        "test_ids": [2],
    }


def test_model_split_record_refuses_a_user_on_both_sides():
    with pytest.raises(DataValidationError, match="both in training and test"):
        model_split_record([1, 2], [2, 3], "user_id")
