"""Leakage-safe preprocessing definitions for natality prediction models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)


PUBLIC_SET_NAMES = ("prenatal_baseline", "extended_pregnancy", "retrospective_benchmark")
CONFIG_SET_ORDER = (
    "prenatal_baseline",
    "extended_pregnancy_additions",
    "retrospective_additions",
)


@dataclass(frozen=True)
class FeatureColumns:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    binary: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return self.numeric + self.categorical + self.binary


def configured_columns(config: dict[str, Any], public_set_name: str) -> FeatureColumns:
    if public_set_name not in PUBLIC_SET_NAMES:
        raise ValueError(f"unknown feature set: {public_set_name}")
    final_index = PUBLIC_SET_NAMES.index(public_set_name)
    combined: dict[str, list[str]] = {"numeric": [], "categorical": [], "binary": []}
    seen: set[str] = set()
    for config_name in CONFIG_SET_ORDER[: final_index + 1]:
        groups = config["feature_sets"][config_name]
        for kind in combined:
            for feature in groups[kind]:
                if feature in seen:
                    raise ValueError(f"duplicate configured feature: {feature}")
                seen.add(feature)
                combined[kind].append(feature)
    return FeatureColumns(
        numeric=tuple(combined["numeric"]),
        categorical=tuple(combined["categorical"]),
        binary=tuple(combined["binary"]),
    )


def to_float32(values: Any) -> Any:
    return values.astype(np.float32, copy=False)


class NatalityFeatureEngineer(BaseEstimator, TransformerMixin):
    """Apply deterministic, non-learned transformations before fitted preprocessing."""

    def __init__(self, categorical: Iterable[str], binary: Iterable[str]):
        self.categorical = tuple(categorical)
        self.binary = tuple(binary)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NatalityFeatureEngineer":
        required = set(self.categorical) | set(self.binary)
        required.update({"interpregnancy_interval_months", "interpregnancy_interval_status"})
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"feature engineering columns missing: {missing}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        interval = pd.to_numeric(X["interpregnancy_interval_months"], errors="coerce")
        previous = X["interpregnancy_interval_status"].eq("Previous pregnancy")
        previous_values = interval.loc[previous].dropna()
        if previous_values.empty:
            raise ValueError("cannot estimate interpregnancy interval median")
        self.interpregnancy_previous_median_ = float(previous_values.median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy(deep=False)
        interval = pd.to_numeric(frame["interpregnancy_interval_months"], errors="coerce").copy()
        no_previous = frame["interpregnancy_interval_status"].eq("No previous pregnancy")
        interval.loc[no_previous] = 0.0
        interval.loc[interval.isna() & ~no_previous] = self.interpregnancy_previous_median_
        frame["interpregnancy_interval_months"] = interval

        for column in self.categorical:
            series = frame[column]
            if column in {
                "live_birth_order",
                "total_birth_order",
                "prenatal_care_start_month",
            }:
                frame[column] = series.map(
                    lambda value: str(int(value)) if pd.notna(value) else np.nan
                )
            else:
                frame[column] = series.map(lambda value: str(value) if pd.notna(value) else np.nan)
        for column in self.binary:
            series = frame[column]
            frame[column] = series.map({True: "true", False: "false"}).astype(object)
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)


class EBMPreprocessor(BaseEstimator, TransformerMixin):
    """Transparent 2022-fitted preparation for native EBM feature functions."""

    def __init__(self, columns: FeatureColumns):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "EBMPreprocessor":
        self.feature_engineering_ = NatalityFeatureEngineer(
            self.columns.categorical,
            self.columns.binary,
        ).fit(X)
        frame = self.feature_engineering_.transform(X)
        self.numeric_medians_ = {}
        self.numeric_missing_columns_ = []
        for column in self.columns.numeric:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().sum() == 0:
                raise ValueError(f"EBM numeric feature is entirely missing: {column}")
            self.numeric_medians_[column] = float(values.median())
            if values.isna().any():
                self.numeric_missing_columns_.append(column)
        self.output_feature_names_ = [
            *self.columns.numeric,
            *(f"{column}_missing" for column in self.numeric_missing_columns_),
            *self.columns.categorical,
            *self.columns.binary,
        ]
        self.output_feature_types_ = [
            *("continuous" for _ in self.columns.numeric),
            *("nominal" for _ in self.numeric_missing_columns_),
            *("nominal" for _ in self.columns.categorical),
            *("nominal" for _ in self.columns.binary),
        ]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_engineering_"):
            raise ValueError("EBMPreprocessor must be fitted before transform")
        frame = self.feature_engineering_.transform(X).copy()
        for column in self.columns.numeric:
            values = pd.to_numeric(frame[column], errors="coerce")
            if column in self.numeric_missing_columns_:
                frame[f"{column}_missing"] = np.where(
                    values.isna(),
                    "missing",
                    "observed",
                )
            frame[column] = values.fillna(self.numeric_medians_[column]).astype(np.float32)
        for column in (*self.columns.categorical, *self.columns.binary):
            frame[column] = frame[column].where(frame[column].notna(), "<Missing>").astype(str)
        return frame.loc[:, self.output_feature_names_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_feature_names_, dtype=object)


def build_ebm_preprocessor(config: dict[str, Any], feature_set: str) -> EBMPreprocessor:
    return EBMPreprocessor(configured_columns(config, feature_set))


def build_preprocessor(config: dict[str, Any], feature_set: str, scale_numeric: bool = True) -> Pipeline:
    columns = configured_columns(config, feature_set)

    numeric_steps: list[tuple[str, Any]] = [
        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        )
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_steps.append(
        (
            "float32",
            FunctionTransformer(to_float32, feature_names_out="one-to-one"),
        )
    )

    categorical_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant",
                    fill_value="<Missing>",
                    keep_empty_features=True,
                ),
            ),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), list(columns.numeric)),
            (
                "categorical",
                categorical_pipeline,
                list(columns.categorical + columns.binary),
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )

    return Pipeline(
        [
            (
                "feature_engineering",
                NatalityFeatureEngineer(columns.categorical, columns.binary),
            ),
            ("preprocess", column_transformer),
        ]
    )


def build_prenatal_spline_preprocessor(
    config: dict[str, Any],
    *,
    n_knots: int = 5,
    degree: int = 3,
) -> Pipeline:
    """Build the prespecified prenatal sensitivity preprocessor.

    Maternal age and pre-pregnancy BMI receive quantile-knot spline bases. The
    remaining prenatal numeric field stays linear, while categorical handling
    is identical to the primary prenatal preprocessor. All learned quantities,
    including knots and medians, are fitted by ``Pipeline.fit`` on 2022 only.
    """
    if n_knots < 3:
        raise ValueError("n_knots must be at least 3")
    if degree < 1:
        raise ValueError("degree must be positive")

    columns = configured_columns(config, "prenatal_baseline")
    spline_columns = ("maternal_age", "prepregnancy_bmi")
    linear_columns = tuple(column for column in columns.numeric if column not in spline_columns)
    if set(spline_columns) - set(columns.numeric):
        raise ValueError("spline columns are absent from the prenatal feature set")

    spline_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "spline",
                SplineTransformer(
                    n_knots=n_knots,
                    degree=degree,
                    knots="quantile",
                    extrapolation="linear",
                    include_bias=False,
                    sparse_output=True,
                ),
            ),
            ("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one")),
        ]
    )
    missing_indicator_pipeline = Pipeline(
        [
            ("indicator", MissingIndicator(features="missing-only", error_on_new=False)),
            ("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one")),
        ]
    )
    linear_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
            ("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one")),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant",
                    fill_value="<Missing>",
                    keep_empty_features=True,
                ),
            ),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [
        ("spline", spline_pipeline, list(spline_columns)),
        ("spline_missing", missing_indicator_pipeline, list(spline_columns)),
    ]
    if linear_columns:
        transformers.append(("linear", linear_pipeline, list(linear_columns)))
    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            list(columns.categorical + columns.binary),
        )
    )
    column_transformer = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )
    return Pipeline(
        [
            (
                "feature_engineering",
                NatalityFeatureEngineer(columns.categorical, columns.binary),
            ),
            ("preprocess", column_transformer),
        ]
    )


def build_tree_preprocessor(config: dict[str, Any], feature_set: str) -> Pipeline:
    """Build a 2022-fitted dense preprocessor for histogram boosting.

    Numeric inputs are not scaled. Categorical and binary inputs receive stable
    ordinal codes solely for native categorical split handling by the fitted
    tree model; the codes must never be treated as ordered continuous values.
    """
    columns = configured_columns(config, feature_set)
    numeric_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one")),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant",
                    fill_value="<Missing>",
                    keep_empty_features=True,
                ),
            ),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    column_transformer = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(columns.numeric)),
            (
                "categorical",
                categorical_pipeline,
                list(columns.categorical + columns.binary),
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    return Pipeline(
        [
            (
                "feature_engineering",
                NatalityFeatureEngineer(columns.categorical, columns.binary),
            ),
            ("preprocess", column_transformer),
        ]
    )


def build_prenatal_tree_preprocessor(config: dict[str, Any]) -> Pipeline:
    """Backward-compatible prenatal tree-preprocessor constructor."""
    return build_tree_preprocessor(config, "prenatal_baseline")

