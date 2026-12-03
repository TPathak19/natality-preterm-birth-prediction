import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.modeling.preprocessing import (
    build_prenatal_spline_preprocessor,
    build_prenatal_tree_preprocessor,
    build_ebm_preprocessor,
    build_preprocessor,
    build_tree_preprocessor,
    configured_columns,
)


ROOT = Path(__file__).resolve().parents[1]


def config() -> dict:
    return json.loads((ROOT / "config" / "model_feature_sets.json").read_text())


def example_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "maternal_age": [20, 30, 40],
            "prepregnancy_bmi": [22.0, np.nan, 31.0],
            "interpregnancy_interval_months": [np.nan, 24.0, np.nan],
            "maternal_education": ["High school or GED", None, "Bachelor's degree"],
            "live_birth_order": [1, 2, None],
            "interpregnancy_interval_status": [
                "No previous pregnancy",
                "Previous pregnancy",
                "Unknown or not stated",
            ],
            "prepregnancy_diabetes": [False, False, None],
            "prepregnancy_hypertension": [False, True, None],
            "previous_preterm_birth": [False, True, None],
        }
    )


def test_feature_sets_are_cumulative() -> None:
    cfg = config()
    prenatal = set(configured_columns(cfg, "prenatal_baseline").all)
    extended = set(configured_columns(cfg, "extended_pregnancy").all)
    retrospective = set(configured_columns(cfg, "retrospective_benchmark").all)
    assert len(prenatal) == 9
    assert len(extended) == 13
    assert len(retrospective) == 19
    assert prenatal < extended < retrospective
    extended_columns = configured_columns(cfg, "extended_pregnancy")
    assert "prenatal_care_start_month" in extended_columns.categorical
    assert "prenatal_care_start_month" not in extended_columns.numeric


def test_prenatal_preprocessor_is_sparse_and_finite() -> None:
    pipeline = build_preprocessor(config(), "prenatal_baseline", scale_numeric=True)
    transformed = pipeline.fit_transform(example_frame())
    assert sp.issparse(transformed)
    assert np.isfinite(transformed.data).all()
    assert transformed.shape[0] == 3


def test_no_previous_pregnancy_gets_structural_zero() -> None:
    pipeline = build_preprocessor(config(), "prenatal_baseline", scale_numeric=False)
    frame = example_frame()
    engineered = pipeline.named_steps["feature_engineering"].fit_transform(frame)
    assert engineered.loc[0, "interpregnancy_interval_months"] == 0.0
    assert engineered.loc[2, "interpregnancy_interval_months"] == 24.0


def test_prenatal_spline_preprocessor_is_sparse_finite_and_named() -> None:
    pipeline = build_prenatal_spline_preprocessor(config(), n_knots=4, degree=3)
    transformed = pipeline.fit_transform(example_frame())
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    assert sp.issparse(transformed)
    assert np.isfinite(transformed.data).all()
    assert transformed.shape == (3, len(names))
    assert any("maternal_age_sp_" in name for name in names)
    assert any("prepregnancy_bmi_sp_" in name for name in names)
    assert any("missingindicator_prepregnancy_bmi" in name for name in names)


def test_spline_knots_are_fitted_without_outcomes() -> None:
    pipeline = build_prenatal_spline_preprocessor(config())
    frame = example_frame()
    pipeline.fit(frame)
    spline = pipeline.named_steps["preprocess"].named_transformers_["spline"].named_steps["spline"]
    assert spline.bsplines_[0].t.size > 0
    assert "ptb" not in pipeline.feature_names_in_


def test_prenatal_tree_preprocessor_is_dense_finite_and_unscaled() -> None:
    pipeline = build_prenatal_tree_preprocessor(config())
    transformed = pipeline.fit_transform(example_frame())
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    assert isinstance(transformed, np.ndarray)
    assert transformed.dtype == np.float32
    assert np.isfinite(transformed).all()
    assert transformed.shape == (3, len(names))
    assert any(name.startswith("categorical__maternal_education") for name in names)
    assert pipeline.named_steps["preprocess"].named_transformers_["numeric"].get_params().get("scale") is None


def test_tree_preprocessor_supports_all_feature_sets() -> None:
    cfg = config()
    base = example_frame()
    base["prenatal_care_start_month"] = [2, 0, np.nan]
    base["smoked_during_pregnancy"] = [False, True, None]
    base["gestational_diabetes"] = [False, False, True]
    base["gestational_hypertension"] = [False, True, False]
    base["prenatal_visits"] = [8, 0, np.nan]
    base["gestational_weight_gain_lb"] = [25, 10, np.nan]
    base["fetal_presentation"] = ["Cephalic", "Breech", None]
    base["delivery_method"] = ["Vaginal", "Caesarean", None]
    base["weight_gain_capped"] = [False, False, None]
    base["induction_of_labor"] = [False, True, None]
    for feature_set in ("prenatal_baseline", "extended_pregnancy", "retrospective_benchmark"):
        pipeline = build_tree_preprocessor(cfg, feature_set)
        transformed = pipeline.fit_transform(base)
        assert transformed.dtype == np.float32
        assert np.isfinite(transformed).all()


def test_ebm_preprocessor_exposes_missingness_as_named_terms() -> None:
    pipeline = build_ebm_preprocessor(config(), "prenatal_baseline")
    transformed = pipeline.fit_transform(example_frame())
    assert "prepregnancy_bmi_missing" in transformed.columns
    assert transformed["prepregnancy_bmi"].isna().sum() == 0
    assert set(transformed["prepregnancy_bmi_missing"]) == {"missing", "observed"}
    assert transformed["maternal_education"].isna().sum() == 0
    assert "<Missing>" in set(transformed["maternal_education"])
    assert len(pipeline.get_feature_names_out()) == len(pipeline.output_feature_types_)

