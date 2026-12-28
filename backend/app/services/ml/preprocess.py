"""Leak-free preprocessing.

Everything that learns from data (medians, scaling, category lists) lives inside the sklearn
Pipeline, so cross-validation re-learns it on each fold's training part only.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_TYPES = ("numeric", "categorical", "boolean", "datetime")


class DateParts(BaseEstimator, TransformerMixin):
    """Date -> days since 2000, month as a circle, weekday, weekend flag."""

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        out = []
        for c in self.columns_:
            d = pd.to_datetime(X[c])
            angle = 2 * np.pi * (d.dt.dayofyear - 1) / 365.25
            out += [
                (d - pd.Timestamp("2000-01-01")).dt.days,
                np.sin(angle),
                np.cos(angle),
                d.dt.dayofweek,
                (d.dt.dayofweek >= 5).astype(float).where(d.notna()),
            ]
        return np.column_stack([np.asarray(o, dtype=float) for o in out])

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [
                f"{c}_{p}"
                for c in self.columns_
                for p in ("days", "season_sin", "season_cos", "weekday", "weekend")
            ],
            dtype=object,
        )


def as_matrix(df: pd.DataFrame, features: list[str], types: dict[str, str]) -> pd.DataFrame:
    """Type-cast columns for sklearn. Stateless, so it cannot leak."""
    out = {}
    for c in features:
        if types[c] == "numeric":
            out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        elif types[c] == "datetime":
            out[c] = pd.to_datetime(df[c], errors="coerce")
        else:
            out[c] = df[c].astype(object).map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return pd.DataFrame(out, index=df.index)


def preprocessor(features: list[str], types: dict[str, str], flag_missing: bool = True) -> ColumnTransformer:
    """`flag_missing` adds a was-missing column per gap. Supervised models can use it; distance-based
    methods must not, or rows with a gap would form a group of their own."""
    by = {t: [c for c in features if types[c] == t] for t in MODEL_TYPES}
    parts = []
    if by["numeric"]:
        parts.append(
            (
                "num",
                Pipeline(
                    [
                        (
                            "fill",
                            SimpleImputer(
                                strategy="median", add_indicator=flag_missing, keep_empty_features=True
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                by["numeric"],
            )
        )
    if by["categorical"] + by["boolean"]:
        parts.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "fill",
                            SimpleImputer(
                                strategy="constant", fill_value="(missing)", keep_empty_features=True
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=5,
                                max_categories=30,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                by["categorical"] + by["boolean"],
            )
        )
    if by["datetime"]:
        parts.append(
            (
                "date",
                Pipeline(
                    [
                        ("parts", DateParts()),
                        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                by["datetime"],
            )
        )
    return ColumnTransformer(parts, verbose_feature_names_out=False)
