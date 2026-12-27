"""
Leak-free scikit-learn preprocessing Pipeline builders (Phase 2).

All imputers and scalers are encapsulated inside `sklearn.pipeline.Pipeline` /
`ColumnTransformer` objects so they are fit EXCLUSIVELY on training folds.

Approved Phase 2 Decisions:
- Pima:
  - Convert biologically impossible zeros (`Glucose`, `BloodPressure`,
    `SkinThickness`, `Insulin`, `BMI`) to `NaN` inside the pipeline.
  - Preserve valid `0` values in `Pregnancies`.
  - Support `median`, `knn`, and `iterative` imputation strategies for fair CV comparison.
  - Include binary missingness-indicator flags for `SkinThickness` and `Insulin`
    (left unscaled as clean 0/1 flags for interpretability in XAI & Streamlit).
  - Use `RobustScaler` on the 8 clinical features (keep all real extreme patients).
- BRFSS (`diabetes_012`):
  - Apply `RobustScaler` to the 7 ordinal/continuous features (`BMI`, `GenHlth`,
    `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`), retaining high BMI values.
  - Keep the 14 binary features unscaled (`0`/`1`).
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import (
    BRFSS_BINARY_COLS,
    BRFSS_ORDINAL_CONT_COLS,
    PIMA_FEATURE_COLS,
    PIMA_IMPOSSIBLE_ZERO_COLS,
    PIMA_MISSING_FLAG_COLS,
    RANDOM_STATE,
)

PimaImputerStrategy = Literal["median", "knn", "iterative"]


class ZeroToNaNTransformer(BaseEstimator, TransformerMixin):
    """
    Replace biologically impossible zero values with `np.nan` in specified columns.
    Stateless row-wise transformation (zero data leakage).

    Accepts either a `pandas.DataFrame` or a 2D `numpy.ndarray` (in canonical
    column order) so downstream XAI tools (SHAP, LIME, Alibi) remain compatible.
    """

    def __init__(
        self,
        zero_cols: Sequence[str] = tuple(PIMA_IMPOSSIBLE_ZERO_COLS),
        input_cols: Sequence[str] = tuple(PIMA_FEATURE_COLS),
    ) -> None:
        self.zero_cols = zero_cols
        self.input_cols = input_cols

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        else:
            self.feature_names_in_ = np.asarray(list(self.input_cols), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        missing = [c for c in self.zero_cols if c not in self.feature_names_in_]
        if missing:
            raise ValueError(f"ZeroToNaNTransformer missing columns: {missing}")
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            out = X[list(self.feature_names_in_)].copy()
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            out = pd.DataFrame(arr, columns=list(self.feature_names_in_))

        for col in self.zero_cols:
            out[col] = out[col].astype(float)
            out.loc[out[col] == 0, col] = np.nan
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_in_, dtype=object)


class BinaryMissingIndicator(BaseEstimator, TransformerMixin):
    """
    Emit crisp binary `0.0` / `1.0` flags indicating `NaN` entries per column.
    Designed to run AFTER `ZeroToNaNTransformer` and BEFORE imputation.
    """

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        self.feature_names = feature_names

    def fit(self, X, y=None):
        if self.feature_names is not None:
            names = list(self.feature_names)
        elif isinstance(X, pd.DataFrame):
            names = list(X.columns)
        else:
            arr = np.asarray(X)
            names = [f"col_{i}" for i in range(arr.shape[1])]
        self.input_names_ = names
        self.output_names_ = np.asarray([f"{c}_missing" for c in names], dtype=object)
        self.n_features_in_ = len(names)
        return self

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
        return np.isnan(arr).astype(np.float64)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.output_names_


def build_pima_preprocessor(
    imputer_strategy: PimaImputerStrategy = "median",
    add_missing_flags: bool = True,
    knn_neighbors: int = 5,
    iterative_max_iter: int = 15,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """
    Build a leak-free preprocessing `Pipeline` for the Pima dataset.

    Parameters
    ----------
    imputer_strategy : {"median", "knn", "iterative"}
        Imputation method fit strictly on the training fold.
    add_missing_flags : bool, default=True
        Append binary unscaled flags `SkinThickness_missing` and `Insulin_missing`.
    knn_neighbors : int, default=5
        Number of neighbors when `imputer_strategy="knn"`.
    iterative_max_iter : int, default=15
        Max iterations when `imputer_strategy="iterative"`.
    random_state : int, default=42
        Random seed used by `IterativeImputer`.
    """
    if imputer_strategy == "median":
        clinical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )
    elif imputer_strategy == "knn":
        # Scale BEFORE KNNImputer so distance isn't dominated by Insulin (14-846)
        # over DiabetesPedigreeFunction (0.078-2.42). RobustScaler ignores NaNs.
        clinical_pipe = Pipeline(
            steps=[
                ("scaler", RobustScaler()),
                ("imputer", KNNImputer(n_neighbors=knn_neighbors, weights="distance")),
            ]
        )
    elif imputer_strategy == "iterative":
        clinical_pipe = Pipeline(
            steps=[
                (
                    "imputer",
                    IterativeImputer(
                        random_state=random_state,
                        max_iter=iterative_max_iter,
                        min_value=0.0,
                    ),
                ),
                ("scaler", RobustScaler()),
            ]
        )
    else:
        raise ValueError(
            f"Unsupported imputer_strategy={imputer_strategy!r}. "
            "Expected one of {'median', 'knn', 'iterative'}."
        )

    transformers = [("clinical", clinical_pipe, list(PIMA_FEATURE_COLS))]
    if add_missing_flags:
        transformers.append(
            (
                "missing_flags",
                BinaryMissingIndicator(feature_names=tuple(PIMA_MISSING_FLAG_COLS)),
                list(PIMA_MISSING_FLAG_COLS),
            )
        )

    column_block = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "zero_to_nan",
                ZeroToNaNTransformer(
                    zero_cols=tuple(PIMA_IMPOSSIBLE_ZERO_COLS),
                    input_cols=tuple(PIMA_FEATURE_COLS),
                ),
            ),
            ("impute_and_scale", column_block),
        ]
    )


def get_pima_feature_names(add_missing_flags: bool = True) -> list[str]:
    """Return canonical output feature names produced by `build_pima_preprocessor`."""
    names = list(PIMA_FEATURE_COLS)
    if add_missing_flags:
        names.extend([f"{c}_missing" for c in PIMA_MISSING_FLAG_COLS])
    return names


def build_brfss_preprocessor() -> ColumnTransformer:
    """
    Build a leak-free preprocessing `ColumnTransformer` for CDC BRFSS 2015.

    - Applies `SimpleImputer(median)` + `RobustScaler` to the 7 ordinal/continuous
      features (`BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`).
    - Applies `SimpleImputer(most_frequent)` (no scaling) to the 14 binary features.
    (Imputers are no-ops on clean BRFSS data and safeguard production app inputs.)
    """
    ordinal_cont_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("ordinal_cont", ordinal_cont_pipe, list(BRFSS_ORDINAL_CONT_COLS)),
            ("binary", binary_pipe, list(BRFSS_BINARY_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_brfss_feature_names() -> list[str]:
    """Return canonical output feature names produced by `build_brfss_preprocessor`."""
    return list(BRFSS_ORDINAL_CONT_COLS) + list(BRFSS_BINARY_COLS)
