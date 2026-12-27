"""
Standardized, non-destructive dataset loaders for Pima and CDC BRFSS 2015.

Raw CSV files in `data/` are NEVER overwritten.
- Pima loader maps long UCI column headers to canonical short names.
- BRFSS loader removes exact duplicate rows by default (Phase 2 approved decision)
  to prevent duplicate-driven train/validation/test leakage, while retaining
  conflicting-label survey profiles as realistic noise.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import (
    BRFSS_FEATURE_COLS,
    BRFSS_RAW_PATH,
    BRFSS_TARGET_COL,
    PIMA_COLUMN_MAP,
    PIMA_FEATURE_COLS,
    PIMA_RAW_PATH,
    PIMA_TARGET_COL,
)


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 checksum of a file for reproducibility manifests."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pima_dataframe(path: Path | None = None) -> pd.DataFrame:
    """
    Load the Pima Indians Diabetes Database with standardized short column names.
    Leaves impossible zero values intact here so they are converted to NaN strictly
    inside the leak-free preprocessing Pipeline.
    """
    csv_path = Path(path) if path is not None else PIMA_RAW_PATH
    df = pd.read_csv(csv_path)

    # Support both raw long UCI headers and already-standardized short headers.
    rename_map = {k: v for k, v in PIMA_COLUMN_MAP.items() if k in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)

    expected_cols = PIMA_FEATURE_COLS + [PIMA_TARGET_COL]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Pima dataset is missing expected columns: {missing}")

    df = df[expected_cols].copy()
    df[PIMA_TARGET_COL] = df[PIMA_TARGET_COL].astype(int)
    df = df.reset_index(drop=True)
    return df


def load_pima(path: Path | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Return `(X, y)` for Pima with standardized column names."""
    df = load_pima_dataframe(path=path)
    return df[PIMA_FEATURE_COLS].copy(), df[PIMA_TARGET_COL].copy()


def load_brfss_dataframe(
    path: Path | None = None,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """
    Load CDC BRFSS 2015 `diabetes_012` dataset.

    Parameters
    ----------
    path : Path | None
        Optional override path to CSV.
    deduplicate : bool, default=True
        If True, drop exact full-row duplicates (`keep="first"`) BEFORE splitting
        so identical rows cannot appear across Train/Validation/Test splits.
        Conflicting-label feature profiles are preserved.
    """
    csv_path = Path(path) if path is not None else BRFSS_RAW_PATH
    df = pd.read_csv(csv_path)

    expected_cols = [BRFSS_TARGET_COL] + BRFSS_FEATURE_COLS
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"BRFSS dataset is missing expected columns: {missing}")

    df = df[expected_cols].copy()
    df[BRFSS_TARGET_COL] = df[BRFSS_TARGET_COL].astype(int)

    if deduplicate:
        df = df.drop_duplicates(keep="first")

    df = df.reset_index(drop=True)
    return df


def load_brfss(
    path: Path | None = None,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return `(X, y)` for CDC BRFSS 2015 `diabetes_012`."""
    df = load_brfss_dataframe(path=path, deduplicate=deduplicate)
    return df[BRFSS_FEATURE_COLS].copy(), df[BRFSS_TARGET_COL].copy()
