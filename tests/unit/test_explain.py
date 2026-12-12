"""Explanations of the published model (sprint S7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bnpl_credit_risk.explain.shap_explainer import (
    ACTIONABLE_LEVERS,
    CAUTION,
    counterfactual,
    global_importance,
    individual_conditional_expectation,
    local_contributions,
    permutation_importance,
    reason_sentences,
    shap_interactions,
    top_agreement,
)


class AgeAndAmountModel:
    """PD driven by age (not actionable) and by the amount (actionable)."""

    model_name = "Stub"
    feature_names = ["age", "location", "purchase_amount", "bnpl_installments"]

    def predict_default_probability(self, frame: pd.DataFrame) -> np.ndarray:
        young = (frame["age"].astype(float) < 30).to_numpy()
        return np.clip(
            frame["purchase_amount"].astype(float).to_numpy() / 10_000 + 0.5 * young, 0, 1
        )


def _application(age: int, amount: float) -> pd.Series:
    return pd.Series(
        {"age": age, "location": "UK", "purchase_amount": amount, "bnpl_installments": 6}
    )


def test_shap_contributions_add_up_to_the_model_score(fitted_model, sample_df) -> None:
    contributions = local_contributions(fitted_model, sample_df.head(20))

    scores = contributions.groupby("row").agg(
        total=("contribution", "sum"), base=("base_value", "first")
    )
    rebuilt = 1 / (1 + np.exp(-(scores["total"] + scores["base"])))
    expected = fitted_model.predict_default_probability(sample_df.head(20))
    np.testing.assert_allclose(rebuilt.sort_index().to_numpy(), expected, atol=1e-6)


def test_contributions_are_ranked_by_strength(fitted_model, sample_df) -> None:
    contributions = local_contributions(fitted_model, sample_df.head(5))

    for _, rows in contributions.groupby("row"):
        strengths = rows.sort_values("rank")["contribution"].abs().to_numpy()
        assert (np.diff(strengths) <= 0).all()
        assert rows["rank"].tolist() == list(range(1, len(fitted_model.feature_names) + 1))


def test_reasons_are_three_to_five_sentences_ending_with_the_caution(
    fitted_model, sample_df
) -> None:
    contributions = local_contributions(fitted_model, sample_df.head(1))

    sentences = reason_sentences(contributions)

    assert 3 <= len(sentences) <= 5
    assert sentences[-1] == CAUTION
    strongest = contributions.nsmallest(1, "rank").iloc[0]
    assert sentences[0].startswith(f"{strongest['feature']} = ")


def test_counterfactual_reduces_the_amount_when_it_is_enough() -> None:
    result = counterfactual(AgeAndAmountModel(), _application(age=40, amount=8_000), 0.5)

    assert result["status"] == "found"
    # -40 % is the smallest tried reduction under 0.5: 4,800 / 10,000 = 0.48.
    assert (result["lever"], result["from"], result["to"]) == ("purchase_amount", 8_000, 4_800)
    assert result["pd_after"] == pytest.approx(0.48)


def test_counterfactual_never_changes_age_or_country() -> None:
    # Only a younger-to-older age change would bring this PD under the threshold.
    result = counterfactual(AgeAndAmountModel(), _application(age=25, amount=4_000), 0.5)

    assert result["status"] == "not_reachable"
    assert set(result["levers_tried"]) <= set(ACTIONABLE_LEVERS)
    assert "age" not in result["levers_tried"] and "location" not in result["levers_tried"]


def test_counterfactual_on_an_application_already_under_the_threshold() -> None:
    result = counterfactual(AgeAndAmountModel(), _application(age=40, amount=1_000), 0.5)

    assert result["status"] == "already_under_threshold"


def test_counterfactuals_of_the_real_model_only_use_actionable_levers(
    fitted_model, sample_df
) -> None:
    probabilities = fitted_model.predict_default_probability(sample_df)
    threshold = float(np.median(probabilities))
    for _, application in sample_df.iterrows():
        result = counterfactual(fitted_model, application, threshold)
        assert result.get("lever") in {None, *ACTIONABLE_LEVERS}


def test_permutation_importance_ignores_unused_features(sample_df) -> None:
    importance = permutation_importance(
        AgeAndAmountModel(), sample_df, sample_df["default_flag"], n_repeats=2
    )

    assert importance["bnpl_installments"] == 0
    assert importance["location"] == 0
    assert set(importance.index) == set(AgeAndAmountModel.feature_names)


def test_partial_dependence_is_the_mean_of_the_ice_curves() -> None:
    frame = pd.DataFrame([_application(40, 1_000), _application(25, 1_000)])

    ice = individual_conditional_expectation(
        AgeAndAmountModel(), frame, "purchase_amount", [0, 2_000]
    )

    assert ice.to_numpy().tolist() == [[0.0, 0.2], [0.5, 0.7]]
    assert ice.mean().tolist() == pytest.approx([0.25, 0.45])


def test_global_importance_and_interactions(fitted_model, sample_df) -> None:
    importance = global_importance(fitted_model, sample_df)
    interactions = shap_interactions(fitted_model, sample_df)

    assert list(importance) == sorted(importance, reverse=True)
    assert set(importance.index) == set(fitted_model.feature_names)
    assert interactions.shape == (len(fitted_model.feature_names),) * 2
    np.testing.assert_allclose(interactions.to_numpy(), interactions.to_numpy().T, atol=1e-6)


def test_top_agreement() -> None:
    a = pd.Series([3, 2, 1, 0], index=["x", "y", "z", "w"])
    b = pd.Series([3, 2, 1, 0], index=["z", "x", "y", "w"])
    c = pd.Series([3, 2, 1, 0], index=["x", "y", "w", "z"])

    assert top_agreement({"a": a, "b": b})["same_top"]
    assert not top_agreement({"a": a, "c": c})["same_top"]


def test_occlusion_ranks_the_feature_that_moves_the_pd() -> None:
    from bnpl_credit_risk.explain.shap_explainer import occlusion_effects

    model = AgeAndAmountModel()
    portfolio = pd.DataFrame([_application(45, 1000.0), _application(50, 2000.0)])

    effects = occlusion_effects(model, _application(25, 1500.0), portfolio)

    assert effects.index[0] == "age"  # being under 30 adds 0.5 to the PD
    assert effects["age"] == pytest.approx(0.5)
    assert effects["purchase_amount"] == pytest.approx(0.0)  # 1500 is the median
