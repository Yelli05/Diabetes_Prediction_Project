"""
Generate and load exact, locked stratified Train / Validation / Test splits (Phase 2).

Approved Phase 2 Split Strategy (`random_state=42`):
- Pima (`768` rows): Stratified 80% Train / 20% Test holdout split, plus
  5-Fold Stratified Cross-Validation indices INSIDE the 80% Train split only.
- BRFSS (`229,781` rows after exact deduplication): Stratified 70% Train /
  15% Validation / 15% Test split.

Saving compact split index manifests under `data/splits/` ensures Google Colab
and local scripts use the EXACT same locked splits bit-for-bit.

Usage:
    python -m src.build_splits
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    BRFSS_RAW_PATH,
    BRFSS_SPLITS_MANIFEST_PATH,
    BRFSS_SPLITS_NPZ_PATH,
    BRFSS_TARGET_COL,
    BRFSS_TEST_SIZE,
    BRFSS_TRAIN_SIZE,
    BRFSS_VAL_SIZE,
    PIMA_N_CV_FOLDS,
    PIMA_RAW_PATH,
    PIMA_SPLITS_PATH,
    PIMA_TARGET_COL,
    PIMA_TEST_SIZE,
    RANDOM_STATE,
    SPLITS_DIR,
)
from src.data_loader import compute_sha256, load_brfss, load_brfss_dataframe, load_pima


def _class_dist(y: pd.Series | np.ndarray) -> dict[str, dict[str, float | int]]:
    s = pd.Series(y)
    counts = s.value_counts().sort_index()
    total = len(s)
    return {
        str(int(k)): {"count": int(v), "pct": round(100.0 * v / total, 4)}
        for k, v in counts.items()
    }


def generate_pima_splits() -> dict[str, Any]:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_pima()
    all_idx = np.arange(len(X))

    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=PIMA_TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    # 5-Fold Stratified CV strictly inside the 80% Train split
    skf = StratifiedKFold(
        n_splits=PIMA_N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    y_train = y.iloc[train_idx].to_numpy()
    cv_folds: list[dict[str, Any]] = []
    for fold_num, (rel_tr, rel_val) in enumerate(skf.split(train_idx, y_train), start=1):
        abs_tr = np.sort(train_idx[rel_tr])
        abs_val = np.sort(train_idx[rel_val])
        cv_folds.append(
            {
                "fold": fold_num,
                "train_size": int(len(abs_tr)),
                "val_size": int(len(abs_val)),
                "val_class_dist": _class_dist(y.iloc[abs_val]),
                "train_idx": abs_tr.tolist(),
                "val_idx": abs_val.tolist(),
            }
        )

    manifest: dict[str, Any] = {
        "dataset": PIMA_RAW_PATH.name,
        "raw_sha256": compute_sha256(PIMA_RAW_PATH),
        "random_state": RANDOM_STATE,
        "n_rows": int(len(X)),
        "n_features_raw": int(X.shape[1]),
        "strategy": "Stratified 80% Train / 20% Locked Test + 5-Fold Stratified CV on Train",
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_class_dist": _class_dist(y.iloc[train_idx]),
        "test_class_dist": _class_dist(y.iloc[test_idx]),
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "cv_folds": cv_folds,
    }
    PIMA_SPLITS_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_brfss_splits() -> dict[str, Any]:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = load_brfss_dataframe(deduplicate=False)
    n_raw = len(df_raw)
    del df_raw

    X, y = load_brfss(deduplicate=True)
    n_dedup = len(X)
    n_removed = n_raw - n_dedup
    all_idx = np.arange(n_dedup, dtype=np.int64)

    # First split off locked 15% Test set; remaining 85% holds Train (70%) + Val (15%)
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=BRFSS_TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    val_rel_size = BRFSS_VAL_SIZE / (BRFSS_TRAIN_SIZE + BRFSS_VAL_SIZE)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_rel_size,
        stratify=y.iloc[train_val_idx],
        random_state=RANDOM_STATE,
    )

    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    np.savez_compressed(
        BRFSS_SPLITS_NPZ_PATH,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    manifest: dict[str, Any] = {
        "dataset": BRFSS_RAW_PATH.name,
        "raw_sha256": compute_sha256(BRFSS_RAW_PATH),
        "random_state": RANDOM_STATE,
        "deduplicated_before_split": True,
        "deduplication_policy": "Exact full-row duplicates dropped (keep='first'); conflicting-label profiles retained.",
        "n_rows_raw": int(n_raw),
        "n_exact_duplicates_removed": int(n_removed),
        "n_rows_dedup": int(n_dedup),
        "n_features": int(X.shape[1]),
        "strategy": "Stratified 70% Train / 15% Validation / 15% Locked Test",
        "splits_npz_file": BRFSS_SPLITS_NPZ_PATH.name,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "train_pct": round(100.0 * len(train_idx) / n_dedup, 4),
        "val_pct": round(100.0 * len(val_idx) / n_dedup, 4),
        "test_pct": round(100.0 * len(test_idx) / n_dedup, 4),
        "overall_class_dist_dedup": _class_dist(y),
        "train_class_dist": _class_dist(y.iloc[train_idx]),
        "val_class_dist": _class_dist(y.iloc[val_idx]),
        "test_class_dist": _class_dist(y.iloc[test_idx]),
    }
    BRFSS_SPLITS_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_pima_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Load locked Pima `(X_train, y_train, X_test, y_test, cv_folds)`.
    `cv_folds` are positional indices RELATIVE to `X_train` / `y_train` so they
    plug straight into `cross_validate(..., cv=cv_folds)` or `GridSearchCV`.
    """
    X, y = load_pima()
    manifest = json.loads(PIMA_SPLITS_PATH.read_text(encoding="utf-8"))
    train_idx = np.asarray(manifest["train_idx"], dtype=int)
    test_idx = np.asarray(manifest["test_idx"], dtype=int)

    pos_lookup = {abs_i: pos for pos, abs_i in enumerate(train_idx)}
    cv_folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in manifest["cv_folds"]:
        rel_tr = np.asarray([pos_lookup[i] for i in f["train_idx"]], dtype=int)
        rel_val = np.asarray([pos_lookup[i] for i in f["val_idx"]], dtype=int)
        cv_folds.append((rel_tr, rel_val))

    return (
        X.iloc[train_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
        cv_folds,
    )


def load_brfss_split() -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:
    """Load locked BRFSS `(X_train, y_train, X_val, y_val, X_test, y_test)`."""
    X, y = load_brfss(deduplicate=True)
    splits = np.load(BRFSS_SPLITS_NPZ_PATH)
    tr = splits["train_idx"]
    va = splits["val_idx"]
    te = splits["test_idx"]
    return (
        X.iloc[tr].reset_index(drop=True),
        y.iloc[tr].reset_index(drop=True),
        X.iloc[va].reset_index(drop=True),
        y.iloc[va].reset_index(drop=True),
        X.iloc[te].reset_index(drop=True),
        y.iloc[te].reset_index(drop=True),
    )


def main() -> None:
    print("Generating locked stratified splits (random_state=42)...")
    pima = generate_pima_splits()
    print(
        f"[PIMA] Train={pima['train_size']} | Test={pima['test_size']} | "
        f"CV folds={len(pima['cv_folds'])} -> {PIMA_SPLITS_PATH}"
    )
    print(f"  Train dist: {pima['train_class_dist']}")
    print(f"  Test  dist: {pima['test_class_dist']}")

    brfss = generate_brfss_splits()
    print(
        f"[BRFSS] Raw={brfss['n_rows_raw']:,} -> Removed exact dups="
        f"{brfss['n_exact_duplicates_removed']:,} -> Dedup={brfss['n_rows_dedup']:,}"
    )
    print(
        f"  Train={brfss['train_size']:,} ({brfss['train_pct']:.2f}%) | "
        f"Val={brfss['val_size']:,} ({brfss['val_pct']:.2f}%) | "
        f"Test={brfss['test_size']:,} ({brfss['test_pct']:.2f}%)"
    )
    print(f"  Train dist: {brfss['train_class_dist']}")
    print(f"  Val   dist: {brfss['val_class_dist']}")
    print(f"  Test  dist: {brfss['test_class_dist']}")
    print(f"  Saved: {BRFSS_SPLITS_NPZ_PATH} and {BRFSS_SPLITS_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
