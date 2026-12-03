"""Small, auditable FT-Transformer components for the exploratory extension."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.modeling.preprocessing import FeatureColumns, NatalityFeatureEngineer


MISSING_TOKEN = "<Missing>"
UNKNOWN_TOKEN = "<Unknown>"


@dataclass(frozen=True)
class EncodedTabularData:
    numeric: np.ndarray
    categorical: np.ndarray


class FTTabularPreprocessor:
    """Fit 2022-only numeric scaling and categorical vocabularies.

    The deterministic feature engineering mirrors the confirmatory pipeline.
    Numeric missingness indicators become categorical tokens so that missingness
    is retained without treating its binary values as continuous measurements.
    """

    def __init__(self, columns: FeatureColumns):
        self.columns = columns

    def fit(self, X: pd.DataFrame) -> "FTTabularPreprocessor":
        self.feature_engineer_ = NatalityFeatureEngineer(
            self.columns.categorical,
            self.columns.binary,
        ).fit(X)
        frame = self.feature_engineer_.transform(X)
        self.numeric_medians_: dict[str, float] = {}
        self.numeric_means_: dict[str, float] = {}
        self.numeric_scales_: dict[str, float] = {}
        self.numeric_missing_columns_: list[str] = []
        for column in self.columns.numeric:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().sum() == 0:
                raise ValueError(f"numeric feature is entirely missing: {column}")
            median = float(values.median())
            imputed = values.fillna(median).astype(np.float64)
            scale = float(imputed.std(ddof=0))
            if not np.isfinite(scale) or scale < 1e-12:
                scale = 1.0
            self.numeric_medians_[column] = median
            self.numeric_means_[column] = float(imputed.mean())
            self.numeric_scales_[column] = scale
            if values.isna().any():
                self.numeric_missing_columns_.append(column)

        self.base_categorical_columns_ = list(self.columns.categorical + self.columns.binary)
        self.categorical_token_names_ = [
            *self.base_categorical_columns_,
            *(f"{column}_missing" for column in self.numeric_missing_columns_),
        ]
        self.category_maps_: dict[str, dict[str, int]] = {}
        for column in self.base_categorical_columns_:
            values = frame[column].where(frame[column].notna(), MISSING_TOKEN).astype(str)
            observed = sorted(set(values.tolist()) - {MISSING_TOKEN, UNKNOWN_TOKEN})
            levels = [MISSING_TOKEN, UNKNOWN_TOKEN, *observed]
            self.category_maps_[column] = {level: index for index, level in enumerate(levels)}
        for column in self.numeric_missing_columns_:
            token_name = f"{column}_missing"
            self.category_maps_[token_name] = {"observed": 0, "missing": 1}

        self.numeric_feature_names_ = list(self.columns.numeric)
        self.feature_names_in_ = list(X.columns)
        return self

    @property
    def categorical_cardinalities(self) -> tuple[int, ...]:
        self._check_fitted()
        return tuple(len(self.category_maps_[name]) for name in self.categorical_token_names_)

    def _check_fitted(self) -> None:
        if not hasattr(self, "feature_engineer_"):
            raise ValueError("FTTabularPreprocessor must be fitted before transform")

    def transform(self, X: pd.DataFrame) -> EncodedTabularData:
        self._check_fitted()
        frame = self.feature_engineer_.transform(X)
        numeric_parts: list[np.ndarray] = []
        missing_masks: dict[str, np.ndarray] = {}
        for column in self.numeric_feature_names_:
            values = pd.to_numeric(frame[column], errors="coerce")
            missing = values.isna().to_numpy()
            missing_masks[column] = missing
            imputed = values.fillna(self.numeric_medians_[column]).to_numpy(dtype=np.float32)
            standardised = (
                imputed - np.float32(self.numeric_means_[column])
            ) / np.float32(self.numeric_scales_[column])
            numeric_parts.append(standardised.astype(np.float32, copy=False))
        numeric = np.column_stack(numeric_parts).astype(np.float32, copy=False)

        categorical_parts: list[np.ndarray] = []
        for column in self.base_categorical_columns_:
            mapping = self.category_maps_[column]
            values = frame[column].where(frame[column].notna(), MISSING_TOKEN).astype(str)
            encoded = values.map(lambda value: mapping.get(value, mapping[UNKNOWN_TOKEN]))
            categorical_parts.append(encoded.to_numpy(dtype=np.int64))
        for column in self.numeric_missing_columns_:
            categorical_parts.append(missing_masks[column].astype(np.int64, copy=False))
        if categorical_parts:
            categorical = np.column_stack(categorical_parts).astype(np.int64, copy=False)
        else:
            categorical = np.empty((len(X), 0), dtype=np.int64)

        if not np.isfinite(numeric).all():
            raise ValueError("non-finite numeric values after FT preprocessing")
        return EncodedTabularData(numeric=numeric, categorical=categorical)

    def fit_transform(self, X: pd.DataFrame) -> EncodedTabularData:
        return self.fit(X).transform(X)

    def manifest(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "numeric_features": self.numeric_feature_names_,
            "categorical_tokens": self.categorical_token_names_,
            "categorical_cardinalities": list(self.categorical_cardinalities),
            "numeric_medians": self.numeric_medians_,
            "numeric_means": self.numeric_means_,
            "numeric_scales": self.numeric_scales_,
            "numeric_missing_columns": self.numeric_missing_columns_,
            "category_levels": {
                name: list(mapping.keys()) for name, mapping in self.category_maps_.items()
            },
        }


class TransformerBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_token)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_token * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 4, d_token),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalised = self.attention_norm(x)
        attended, _ = self.attention(
            normalised,
            normalised,
            normalised,
            need_weights=False,
        )
        x = x + self.attention_dropout(attended)
        x = x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))
        return x


class FTTransformer(nn.Module):
    """Compact feature-token transformer for binary tabular prediction."""

    def __init__(
        self,
        n_numeric: int,
        categorical_cardinalities: tuple[int, ...],
        *,
        d_token: int,
        n_blocks: int,
        n_heads: int,
        dropout: float,
    ):
        super().__init__()
        if n_numeric < 1:
            raise ValueError("at least one numeric feature is required")
        if d_token % n_heads:
            raise ValueError("d_token must be divisible by n_heads")
        self.n_numeric = n_numeric
        self.categorical_cardinalities = tuple(categorical_cardinalities)
        self.numeric_weight = nn.Parameter(torch.empty(n_numeric, d_token))
        self.numeric_bias = nn.Parameter(torch.empty(n_numeric, d_token))
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, d_token) for cardinality in categorical_cardinalities
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        self.blocks = nn.ModuleList(
            TransformerBlock(d_token, n_heads, dropout) for _ in range(n_blocks)
        )
        self.head_norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.numeric_weight, std=0.02)
        nn.init.zeros_(self.numeric_bias)
        nn.init.normal_(self.cls_token, std=0.02)
        for embedding in self.categorical_embeddings:
            nn.init.normal_(embedding.weight, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        if numeric.ndim != 2 or numeric.shape[1] != self.n_numeric:
            raise ValueError("numeric tensor has the wrong shape")
        numeric_tokens = (
            numeric.unsqueeze(-1) * self.numeric_weight.unsqueeze(0)
            + self.numeric_bias.unsqueeze(0)
        )
        categorical_tokens = [
            embedding(categorical[:, index])
            for index, embedding in enumerate(self.categorical_embeddings)
        ]
        tokens = [numeric_tokens]
        if categorical_tokens:
            tokens.append(torch.stack(categorical_tokens, dim=1))
        cls = self.cls_token.expand(numeric.shape[0], -1, -1)
        x = torch.cat([cls, *tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(self.head_norm(x[:, 0])).squeeze(-1)

    def specification(self) -> dict[str, Any]:
        first_block = self.blocks[0]
        return {
            "model": "FTTransformer",
            "n_numeric": self.n_numeric,
            "categorical_cardinalities": list(self.categorical_cardinalities),
            "d_token": self.numeric_weight.shape[1],
            "n_blocks": len(self.blocks),
            "n_heads": first_block.attention.num_heads,
            "dropout": first_block.attention.dropout,
            "parameters": sum(parameter.numel() for parameter in self.parameters()),
        }
