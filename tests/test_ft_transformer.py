from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.modeling.ft_transformer import FTTabularPreprocessor, FTTransformer
from src.modeling.preprocessing import FeatureColumns


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "maternal_age": [20, 30, 40, 35],
            "prepregnancy_bmi": [21.0, np.nan, 31.0, 25.0],
            "interpregnancy_interval_months": [np.nan, 24.0, 12.0, np.nan],
            "maternal_education": ["High school", "College", None, "College"],
            "live_birth_order": [1, 2, 3, 1],
            "interpregnancy_interval_status": [
                "No previous pregnancy",
                "Previous pregnancy",
                "Previous pregnancy",
                "Unknown",
            ],
            "prepregnancy_diabetes": [False, False, True, None],
            "prepregnancy_hypertension": [False, True, False, False],
            "previous_preterm_birth": [False, False, True, None],
        }
    )


def columns() -> FeatureColumns:
    return FeatureColumns(
        numeric=(
            "maternal_age",
            "prepregnancy_bmi",
            "interpregnancy_interval_months",
        ),
        categorical=(
            "maternal_education",
            "live_birth_order",
            "interpregnancy_interval_status",
        ),
        binary=(
            "prepregnancy_diabetes",
            "prepregnancy_hypertension",
            "previous_preterm_birth",
        ),
    )


def test_ft_preprocessor_is_finite_and_handles_unknown_categories() -> None:
    preprocessor = FTTabularPreprocessor(columns()).fit(sample_frame())
    transformed = preprocessor.transform(sample_frame())
    assert transformed.numeric.shape == (4, 3)
    assert transformed.categorical.shape[0] == 4
    assert np.isfinite(transformed.numeric).all()
    later = sample_frame().iloc[[0]].copy()
    later.loc[:, "maternal_education"] = "Previously unseen"
    encoded = preprocessor.transform(later)
    assert encoded.categorical[0, 0] == 1


def test_ft_transformer_forward_and_backward() -> None:
    preprocessor = FTTabularPreprocessor(columns()).fit(sample_frame())
    encoded = preprocessor.transform(sample_frame())
    model = FTTransformer(
        n_numeric=encoded.numeric.shape[1],
        categorical_cardinalities=preprocessor.categorical_cardinalities,
        d_token=16,
        n_blocks=2,
        n_heads=4,
        dropout=0.1,
    )
    logits = model(
        torch.from_numpy(encoded.numeric),
        torch.from_numpy(encoded.categorical),
    )
    assert logits.shape == (4,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
    )
    loss.backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
