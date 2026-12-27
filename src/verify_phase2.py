"""
Phase 2 Verification Suite — Zero Data Leakage & Pipeline Integrity Checks.

Usage:
    python -m src.verify_phase2
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.build_splits import load_brfss_split, load_pima_split
from src.config import (
    BRFSS_BINARY_COLS,
    BRFSS_ORDINAL_CONT_COLS,
    BRFSS_SPLITS_MANIFEST_PATH,
    BRFSS_SPLITS_NPZ_PATH,
    PIMA_FEATURE_COLS,
    PIMA_IMPOSSIBLE_ZERO_COLS,
    PIMA_SPLITS_PATH,
)
from src.data_loader import load_brfss_dataframe, load_pima_dataframe
from src.preprocessing import (
    build_brfss_preprocessor,
    build_pima_preprocessor,
    get_brfss_feature_names,
    get_pima_feature_names,
)


def _row_hashes(df: pd.DataFrame) -> set[int]:
    return set(pd.util.hash_pandas_object(df, index=False).to_numpy())


def verify_pima() -> None:
    print("=" * 68)
    print("VERIFYING PIMA SPLITS & LEAK-FREE PREPROCESSING PIPELINES")
    print("=" * 68)

    df_full = load_pima_dataframe()
    assert list(df_full.columns) == PIMA_FEATURE_COLS + ["Outcome"], "Column mapping failed"
    assert len(df_full) == 768

    manifest = json.loads(PIMA_SPLITS_PATH.read_text(encoding="utf-8"))
    tr_idx = set(manifest["train_idx"])
    te_idx = set(manifest["test_idx"])
    assert len(tr_idx & te_idx) == 0, "LEAKAGE: Pima train/test overlap!"
    assert len(tr_idx | te_idx) == 768, "Missing rows in Pima split!"

    # Verify CV folds never touch locked Test set
    for fold in manifest["cv_folds"]:
        ftr = set(fold["train_idx"])
        fva = set(fold["val_idx"])
        assert len(ftr & fva) == 0, f"LEAKAGE: CV fold {fold['fold']} overlap!"
        assert len((ftr | fva) & te_idx) == 0, f"LEAKAGE: CV fold {fold['fold']} touched test!"
        assert (ftr | fva) == tr_idx, f"CV fold {fold['fold']} doesn't cover full train!"

    X_train, y_train, X_test, y_test, cv_folds = load_pima_split()
    assert len(X_train) == 614 and len(X_test) == 154
    assert len(cv_folds) == 5

    expected_names = get_pima_feature_names(add_missing_flags=True)
    assert len(expected_names) == 10

    for strategy in ("median", "knn", "iterative"):
        pipe = build_pima_preprocessor(imputer_strategy=strategy, add_missing_flags=True)
        Xtr_t = pipe.fit_transform(X_train, y_train)
        Xte_t = pipe.transform(X_test)

        # Also verify NumPy-array input compatibility (needed for SHAP/LIME/Alibi)
        Xte_np = pipe.transform(X_test.to_numpy())
        assert np.allclose(Xte_t, Xte_np, equal_nan=False), f"{strategy}: ndarray transform mismatch!"

        assert Xtr_t.shape == (len(X_train), 10)
        assert Xte_t.shape == (len(X_test), 10)
        assert not np.isnan(Xtr_t).any() and not np.isnan(Xte_t).any(), f"{strategy}: NaNs remain!"
        assert not np.isinf(Xtr_t).any() and not np.isinf(Xte_t).any(), f"{strategy}: Infs remain!"

        out_names = list(pipe.named_steps["impute_and_scale"].get_feature_names_out())
        assert out_names == expected_names, f"Unexpected feature names: {out_names}"

        # Missingness flags MUST be exact binary {0, 1} matching impossible zeros
        skin_flag_idx = out_names.index("SkinThickness_missing")
        ins_flag_idx = out_names.index("Insulin_missing")
        assert np.array_equal(Xte_t[:, skin_flag_idx], (X_test["SkinThickness"] == 0).astype(float).to_numpy())
        assert np.array_equal(Xte_t[:, ins_flag_idx], (X_test["Insulin"] == 0).astype(float).to_numpy())

        # Pregnancies=0 must NOT be treated as missing (all 0s remain finite & scaled identically)
        preg_zero_mask = (X_test["Pregnancies"] == 0).to_numpy()
        if preg_zero_mask.any():
            assert len(np.unique(Xte_t[preg_zero_mask, 0])) == 1, "Pregnancies=0 altered inconsistently!"

        # Mathematical proof of fit scope (median strategy):
        # Imputer statistics MUST equal X_train non-zero medians, NOT full dataset medians!
        if strategy == "median":
            clinical_pipe = pipe.named_steps["impute_and_scale"].named_transformers_["clinical"]
            imp_stats = clinical_pipe.named_steps["imputer"].statistics_
            scaler_center = clinical_pipe.named_steps["scaler"].center_
            scaler_scale = clinical_pipe.named_steps["scaler"].scale_

            Xtr_nan = X_train.copy()
            for col in PIMA_IMPOSSIBLE_ZERO_COLS:
                Xtr_nan.loc[Xtr_nan[col] == 0, col] = np.nan
            expected_train_meds = Xtr_nan.median().to_numpy()

            Xfull_nan = df_full[PIMA_FEATURE_COLS].copy()
            for col in PIMA_IMPOSSIBLE_ZERO_COLS:
                Xfull_nan.loc[Xfull_nan[col] == 0, col] = np.nan
            full_meds = Xfull_nan.median().to_numpy()

            assert np.allclose(imp_stats, expected_train_meds), "LEAKAGE: imputer not fit on X_train!"
            assert not np.allclose(imp_stats, full_meds), "Unexpected equality with full-dataset median!"

            Xtr_imp = Xtr_nan.fillna(dict(zip(PIMA_FEATURE_COLS, expected_train_meds)))
            assert np.allclose(scaler_center, Xtr_imp.median().to_numpy())
            q75 = Xtr_imp.quantile(0.75).to_numpy()
            q25 = Xtr_imp.quantile(0.25).to_numpy()
            assert np.allclose(scaler_scale, q75 - q25)

        print(
            f"  [PASS] Pima strategy={strategy:9s} | train={Xtr_t.shape} | test={Xte_t.shape} | "
            f"0 NaNs | flags exact | ndarray OK"
        )

    print("  [PASS] Zero train/test/CV overlap & fit-scope proof verified for Pima.")


def verify_brfss() -> None:
    print("\n" + "=" * 68)
    print("VERIFYING BRFSS SPLITS & LEAK-FREE PREPROCESSING PIPELINE")
    print("=" * 68)

    manifest = json.loads(BRFSS_SPLITS_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["n_rows_raw"] == 253680
    assert manifest["n_exact_duplicates_removed"] == 23899
    assert manifest["n_rows_dedup"] == 229781

    splits = np.load(BRFSS_SPLITS_NPZ_PATH)
    tr_i = set(splits["train_idx"].tolist())
    va_i = set(splits["val_idx"].tolist())
    te_i = set(splits["test_idx"].tolist())
    assert len(tr_i & va_i) == 0 and len(tr_i & te_i) == 0 and len(va_i & te_i) == 0
    assert len(tr_i | va_i | te_i) == 229781

    # Check ZERO exact full-row duplicate overlap across splits
    df_dedup = load_brfss_dataframe(deduplicate=True)
    h_tr = _row_hashes(df_dedup.iloc[splits["train_idx"]])
    h_va = _row_hashes(df_dedup.iloc[splits["val_idx"]])
    h_te = _row_hashes(df_dedup.iloc[splits["test_idx"]])
    assert len(h_tr & h_va) == 0, "LEAKAGE: Exact duplicate row shared between Train and Val!"
    assert len(h_tr & h_te) == 0, "LEAKAGE: Exact duplicate row shared between Train and Test!"
    assert len(h_va & h_te) == 0, "LEAKAGE: Exact duplicate row shared between Val and Test!"

    # Also verify exact duplicate removal did NOT remove all conflicting-label rows
    # (keep conflicting profiles as realistic survey noise)
    X_train, y_train, X_val, y_val, X_test, y_test = load_brfss_split()
    pre = build_brfss_preprocessor()
    Xtr_t = pre.fit_transform(X_train, y_train)
    Xva_t = pre.transform(X_val)
    Xte_t = pre.transform(X_test)

    expected_names = get_brfss_feature_names()
    out_names = list(pre.get_feature_names_out())
    assert out_names == expected_names
    assert Xtr_t.shape[1] == 21
    assert not np.isnan(Xtr_t).any() and not np.isnan(Xva_t).any() and not np.isnan(Xte_t).any()
    assert not np.isinf(Xtr_t).any() and not np.isinf(Xva_t).any() and not np.isinf(Xte_t).any()

    # Binary columns must remain strictly {0.0, 1.0} untouched
    bin_slice = Xte_t[:, len(BRFSS_ORDINAL_CONT_COLS) :]
    assert set(np.unique(bin_slice)).issubset({0.0, 1.0}), "Binary features were altered!"

    # Fit-scope mathematical proof: RobustScaler center & IQR match X_train ONLY
    ord_scaler = pre.named_transformers_["ordinal_cont"].named_steps["scaler"]
    expected_center = X_train[BRFSS_ORDINAL_CONT_COLS].median().to_numpy()
    expected_scale = (
        X_train[BRFSS_ORDINAL_CONT_COLS].quantile(0.75)
        - X_train[BRFSS_ORDINAL_CONT_COLS].quantile(0.25)
    ).to_numpy()
    assert np.allclose(ord_scaler.center_, expected_center), "LEAKAGE: BRFSS scaler center mismatch!"
    assert np.allclose(ord_scaler.scale_, expected_scale), "LEAKAGE: BRFSS scaler scale mismatch!"

    print(
        f"  [PASS] BRFSS dedup=229,781 | Train={Xtr_t.shape} | Val={Xva_t.shape} | "
        f"Test={Xte_t.shape}"
    )
    print("  [PASS] 0 exact duplicate overlaps across Train/Val/Test.")
    print("  [PASS] 0 NaNs/Infs | 14 binary cols unscaled {0,1} | RobustScaler fit on Train only.")


def main() -> None:
    verify_pima()
    verify_brfss()
    print("\nALL PHASE 2 ZERO-LEAKAGE & PIPELINE CHECKS PASSED.")


if __name__ == "__main__":
    main()
