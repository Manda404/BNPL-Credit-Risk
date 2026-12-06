"""Model-independent feature screening on a labeled development partition."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, mannwhitneyu
from sklearn.metrics import mutual_info_score


@dataclass(frozen=True)
class StatisticalSelectionResult:
    screening: pd.DataFrame
    stability: pd.DataFrame
    correlations: pd.DataFrame
    redundant_pairs: pd.DataFrame


@dataclass(frozen=True)
class StatisticalFeatureSelection:
    target_column: str
    date_column: str
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    alpha: float = 0.05
    minimum_information: float = 0.001
    redundancy_threshold: float = 0.90

    def analyze(self, train: pd.DataFrame) -> StatisticalSelectionResult:
        """Screen associations, compare calendar windows and flag numeric redundancy."""
        if set(train[self.target_column].dropna().unique()) != {0, 1}:
            raise ValueError("Statistical selection requires both binary target classes")
        numeric = train.loc[:, self.numeric_features].replace([np.inf, -np.inf], np.nan)
        train = train.assign(**{name: numeric[name] for name in numeric})
        screening = self._screen(train)
        screening["q_value"] = _benjamini_hochberg(screening["p_value"])
        screening["decision"] = np.select(
            [
                screening["distinct_values"].le(1),
                screening["coverage"].lt(0.90),
                screening["q_value"].le(self.alpha)
                & screening["target_information"].ge(self.minimum_information),
                screening["q_value"].isna(),
            ],
            [
                "Exclude: constant or empty",
                "Review: low coverage",
                "Shortlist",
                "Review: test unavailable",
            ],
            default="Lower priority",
        )

        years = pd.to_datetime(train[self.date_column], errors="raise").dt.year
        stability = pd.concat(
            {int(year): self._screen(window)["effect"] for year, window in train.groupby(years)},
            axis=1,
        )
        stability.columns.name = "Transaction year"
        correlations = numeric.corr(method="spearman", min_periods=3)
        upper = correlations.where(np.triu(np.ones(correlations.shape, dtype=bool), k=1))
        pairs = upper.stack().rename("spearman").rename_axis(["feature_a", "feature_b"])
        pairs = pairs[pairs.abs().ge(self.redundancy_threshold)].sort_values(
            key=lambda values: values.abs(),
            ascending=False,
        )
        return StatisticalSelectionResult(
            screening.sort_values("target_information", ascending=False),
            stability,
            correlations,
            pairs.to_frame(),
        )

    def _screen(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = {}
        for kind, features in (
            ("Numeric", self.numeric_features),
            ("Categorical", self.categorical_features),
        ):
            for name in features:
                complete = df[[name, self.target_column]].dropna()
                values = complete[name]
                target = complete[self.target_column]
                row = {
                    "type": kind,
                    "n": len(complete),
                    "coverage": len(complete) / len(df),
                    "distinct_values": values.nunique(),
                    "effect": np.nan,
                    "p_value": np.nan,
                    "ks_d": np.nan,
                    "target_information": np.nan,
                }
                if values.nunique() > 1 and target.nunique() == 2:
                    if kind == "Numeric":
                        default, paid = values[target.eq(1)], values[target.eq(0)]
                        test = mannwhitneyu(default, paid, alternative="two-sided")
                        row["effect"] = 2 * test.statistic / (len(default) * len(paid)) - 1
                        row["p_value"] = test.pvalue
                        row["ks_d"] = ks_2samp(default, paid, method="asymp").statistic
                        levels = (
                            pd.factorize(values)[0]
                            if row["distinct_values"] <= 10
                            else pd.qcut(values, q=10, duplicates="drop").cat.codes
                        )
                    else:
                        counts = pd.crosstab(values, target)
                        chi2, p_value, _, expected = chi2_contingency(counts, correction=False)
                        row["effect"] = np.sqrt(chi2 / len(complete))
                        if (expected >= 5).all():
                            row["p_value"] = p_value
                        levels = pd.factorize(values)[0]
                    target_entropy = mutual_info_score(target, target)
                    row["target_information"] = mutual_info_score(levels, target) / target_entropy
                rows[name] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("feature")


def _benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Adjust the available primary p-values across the tested features."""
    ordered = p_values.dropna().sort_values()
    ranks = np.arange(1, len(ordered) + 1)
    scaled = ordered * len(ordered) / ranks
    return scaled.iloc[::-1].cummin().iloc[::-1].clip(upper=1).reindex(p_values.index)
