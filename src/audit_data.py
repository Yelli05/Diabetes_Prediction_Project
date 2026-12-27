"""
Lightweight Data Audit Script (Phase 1)
---------------------------------------
Inspects both raw datasets in `data/` WITHOUT modifying them or training any models.
Checks shapes, schemas, missing values, biologically impossible zeros (Pima),
exact and conflicting-label duplicates (both datasets), class distributions
(raw vs. deduplicated), and feature value ranges.

Usage:
    python src/audit_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

PIMA_PATH = DATA_DIR / "Pima Indians Diabetes Database.csv"
BRFSS_PATH = DATA_DIR / "diabetes_012_health_indicators_BRFSS2015.csv"
OUT_JSON = DATA_DIR / "audit_summary.json"

PIMA_TARGET = "Outcome"
PIMA_COLUMN_MAP = {
    "Number of times pregnant": "Pregnancies",
    "Plasma glucose concentration a 2 hours in an oral glucose tolerance test": "Glucose",
    "Diastolic blood pressure (mm Hg)": "BloodPressure",
    "Triceps skin fold thickness (mm)": "SkinThickness",
    "2-Hour serum insulin (mu U/ml)": "Insulin",
    "Body mass index (weight in kg/(height in m)^2)": "BMI",
    "Diabetes pedigree function": "DiabetesPedigreeFunction",
    "Age (years)": "Age",
    "Class variable (0 or 1)": "Outcome",
}
PIMA_IMPOSSIBLE_ZERO_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

BRFSS_TARGET = "Diabetes_012"


def format_class_dist(series: pd.Series) -> dict[str, dict[str, float | int]]:
    counts = series.value_counts(dropna=False).sort_index()
    total = len(series)
    return {
        str(k): {"count": int(v), "pct": round(100.0 * v / total, 4)}
        for k, v in counts.items()
    }


def check_feature_conflicts(df: pd.DataFrame, target_col: str) -> dict[str, int]:
    feature_cols = [c for c in df.columns if c != target_col]
    n_exact_dup_extra = int(df.duplicated(keep="first").sum())
    n_exact_dup_involved = int(df.duplicated(keep=False).sum())

    n_feat_dup_extra = int(df.duplicated(subset=feature_cols, keep="first").sum())
    n_feat_dup_involved = int(df.duplicated(subset=feature_cols, keep=False).sum())

    grouped_nunique = df.groupby(feature_cols, dropna=False)[target_col].nunique()
    conflict_groups = grouped_nunique[grouped_nunique > 1]
    n_conflict_profiles = int(len(conflict_groups))

    # Count total rows belonging to conflicting feature profiles
    if n_conflict_profiles > 0:
        conflict_keys = conflict_groups.index
        idx_df = df.set_index(feature_cols)
        n_conflict_rows = int(idx_df.index.isin(conflict_keys).sum())
    else:
        n_conflict_rows = 0

    return {
        "exact_duplicate_rows_extra": n_exact_dup_extra,
        "exact_duplicate_rows_involved": n_exact_dup_involved,
        "feature_duplicate_rows_extra": n_feat_dup_extra,
        "feature_duplicate_rows_involved": n_feat_dup_involved,
        "conflicting_label_feature_profiles": n_conflict_profiles,
        "conflicting_label_total_rows": n_conflict_rows,
    }


def audit_pima(path: Path) -> dict:
    df_raw = pd.read_csv(path)
    raw_columns = list(df_raw.columns)
    df = df_raw.rename(columns=PIMA_COLUMN_MAP)
    feature_cols = [c for c in df.columns if c != PIMA_TARGET]

    zero_counts = {}
    for col in feature_cols:
        cnt = int((df[col] == 0).sum())
        zero_counts[col] = {
            "count": cnt,
            "pct": round(100.0 * cnt / len(df), 2),
            "impossible_zero": col in PIMA_IMPOSSIBLE_ZERO_COLS,
        }

    imp_mask = (df[PIMA_IMPOSSIBLE_ZERO_COLS] == 0).any(axis=1)
    n_rows_any_imp_zero = int(imp_mask.sum())
    n_rows_complete_if_dropped = int((~imp_mask).sum())

    imp_zero_per_row = (df[PIMA_IMPOSSIBLE_ZERO_COLS] == 0).sum(axis=1).value_counts().sort_index()

    negative_counts = {
        col: int((df[col] < 0).sum())
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and (df[col] < 0).sum() > 0
    }

    summary_stats = {}
    for col in df.columns:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        iqr_outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        summary_stats[col] = {
            "dtype": str(s.dtype),
            "nulls": int(s.isna().sum()),
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "max": round(float(s.max()), 4),
            "iqr_outliers": iqr_outliers,
        }

    # Impossible zero rates broken down by Outcome class
    imp_zero_by_class = {}
    for col in PIMA_IMPOSSIBLE_ZERO_COLS:
        ct = pd.crosstab(df[PIMA_TARGET], df[col] == 0)
        imp_zero_by_class[col] = {
            str(cls): {
                "zeros": int(ct.loc[cls, True]) if True in ct.columns else 0,
                "pct_within_class": round(
                    100.0 * (int(ct.loc[cls, True]) if True in ct.columns else 0)
                    / int((df[PIMA_TARGET] == cls).sum()),
                    2,
                ),
            }
            for cls in sorted(df[PIMA_TARGET].unique())
        }

    return {
        "file": str(path.name),
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "raw_columns": raw_columns,
        "columns": list(df.columns),
        "column_map_used": PIMA_COLUMN_MAP,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024**2), 4),
        "total_explicit_nulls": int(df.isna().sum().sum()),
        "class_distribution": format_class_dist(df[PIMA_TARGET]),
        "duplicates": check_feature_conflicts(df, PIMA_TARGET),
        "zero_counts": zero_counts,
        "impossible_zero_rows_any": n_rows_any_imp_zero,
        "impossible_zero_rows_any_pct": round(100.0 * n_rows_any_imp_zero / len(df), 2),
        "rows_remaining_if_dropped": n_rows_complete_if_dropped,
        "impossible_zeros_per_row_hist": {str(k): int(v) for k, v in imp_zero_per_row.items()},
        "impossible_zero_by_class": imp_zero_by_class,
        "negative_counts": negative_counts,
        "summary_stats": summary_stats,
    }


def audit_brfss(path: Path) -> dict:
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c != BRFSS_TARGET]

    # Exact duplicate breakdown by class
    dup_mask_first = df.duplicated(keep="first")
    dup_by_class = (
        df.loc[dup_mask_first, BRFSS_TARGET].value_counts().sort_index().to_dict()
    )
    dup_by_class_pct_of_class = {}
    raw_counts = df[BRFSS_TARGET].value_counts().sort_index()
    for cls in sorted(raw_counts.index):
        cnt = int(dup_by_class.get(cls, 0))
        dup_by_class_pct_of_class[str(cls)] = {
            "exact_dup_extra": cnt,
            "pct_of_raw_class": round(100.0 * cnt / int(raw_counts[cls]), 2),
        }

    df_dedup = df.drop_duplicates(keep="first")

    # Column schema & value checks
    col_info = {}
    non_integer_cols = []
    for col in df.columns:
        s = df[col]
        is_int_valued = bool(((s.dropna() % 1) == 0).all())
        if not is_int_valued:
            non_integer_cols.append(col)
        col_info[col] = {
            "dtype": str(s.dtype),
            "nulls": int(s.isna().sum()),
            "nunique": int(s.nunique(dropna=True)),
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
            "all_integer_valued": is_int_valued,
        }

    # Sanity checks on continuous/ordinal variables
    range_checks = {
        "BMI_lt_12": int((df["BMI"] < 12).sum()),
        "BMI_gt_60": int((df["BMI"] > 60).sum()),
        "BMI_gt_80": int((df["BMI"] > 80).sum()),
        "MentHlth_outside_0_30": int(((df["MentHlth"] < 0) | (df["MentHlth"] > 30)).sum()),
        "PhysHlth_outside_0_30": int(((df["PhysHlth"] < 0) | (df["PhysHlth"] > 30)).sum()),
        "GenHlth_outside_1_5": int(((df["GenHlth"] < 1) | (df["GenHlth"] > 5)).sum()),
        "Age_outside_1_13": int(((df["Age"] < 1) | (df["Age"] > 13)).sum()),
        "Education_outside_1_6": int(((df["Education"] < 1) | (df["Education"] > 6)).sum()),
        "Income_outside_1_8": int(((df["Income"] < 1) | (df["Income"] > 8)).sum()),
    }

    binary_cols = [c for c in feature_cols if df[c].nunique(dropna=True) == 2]
    non_binary_cols = [c for c in feature_cols if df[c].nunique(dropna=True) > 2]

    # Conflicting labels pair breakdown
    grp = df.groupby(feature_cols, dropna=False)[BRFSS_TARGET].agg(
        lambda s: tuple(sorted(s.unique().astype(int).tolist()))
    )
    conflict_combos = grp[grp.map(len) > 1].value_counts()
    conflict_combo_summary = {str(k): int(v) for k, v in conflict_combos.items()}

    # Extra check: rows involved in conflicts
    conflict_info = check_feature_conflicts(df, BRFSS_TARGET)
    conflict_info["conflict_label_combinations"] = conflict_combo_summary

    return {
        "file": str(path.name),
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "shape_after_exact_dedup": [int(df_dedup.shape[0]), int(df_dedup.shape[1])],
        "columns": list(df.columns),
        "binary_features": binary_cols,
        "ordinal_or_continuous_features": non_binary_cols,
        "non_integer_valued_columns": non_integer_cols,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024**2), 2),
        "total_explicit_nulls": int(df.isna().sum().sum()),
        "class_distribution_raw": format_class_dist(df[BRFSS_TARGET]),
        "class_distribution_dedup": format_class_dist(df_dedup[BRFSS_TARGET]),
        "duplicates": conflict_info,
        "exact_duplicates_by_class": dup_by_class_pct_of_class,
        "range_checks": range_checks,
        "column_info": col_info,
    }


def print_report(report: dict) -> None:
    print("=" * 72)
    print("DIABETES PREDICTION PROJECT — PHASE 1 LIGHTWEIGHT DATA AUDIT")
    print("=" * 72)
    env = report["environment"]
    print(f"Python: {env['python']} | pandas: {env['pandas']} | numpy: {env['numpy']}")

    # PIMA
    p = report["pima"]
    print("\n" + "-" * 72)
    print(f"1. PIMA INDIANS DIABETES DATABASE ({p['file']})")
    print("-" * 72)
    print(f"Shape: {p['shape'][0]} rows x {p['shape'][1]} cols | Memory: {p['memory_mb']} MB")
    print(f"Raw Columns: {p['raw_columns']}")
    print(f"Canonical Mapping: {p['columns']}")
    print(f"Explicit NaN values: {p['total_explicit_nulls']}")
    print(f"Negatives found: {p['negative_counts'] or 'None'}")
    print("\nClass Distribution (Outcome):")
    for k, v in p["class_distribution"].items():
        label = "No Diabetes" if k == "0" else "Diabetes"
        print(f"  Class {k} ({label}): {v['count']} ({v['pct']:.2f}%)")
    print("\nDuplicates:")
    for k, v in p["duplicates"].items():
        print(f"  {k}: {v}")
    print("\nZero-Value Audit:")
    for col, info in p["zero_counts"].items():
        tag = " [IMPOSSIBLE -> NaN]" if info["impossible_zero"] else " [valid 0]"
        print(f"  {col:26s}: {info['count']:4d} ({info['pct']:5.2f}%){tag}")
    print(
        f"\nRows with >=1 impossible 0: {p['impossible_zero_rows_any']} "
        f"({p['impossible_zero_rows_any_pct']:.2f}%) | "
        f"Rows left if dropped: {p['rows_remaining_if_dropped']}"
    )
    print(f"Impossible 0s per row histogram: {p['impossible_zeros_per_row_hist']}")
    print("\nImpossible 0s by Outcome Class:")
    for col, by_cls in p["impossible_zero_by_class"].items():
        c0, c1 = by_cls["0"], by_cls["1"]
        print(
            f"  {col:16s}: Class 0 = {c0['zeros']:3d} ({c0['pct_within_class']:5.2f}%) | "
            f"Class 1 = {c1['zeros']:3d} ({c1['pct_within_class']:5.2f}%)"
        )

    # BRFSS
    b = report["brfss"]
    print("\n" + "-" * 72)
    print(f"2. CDC BRFSS 2015 HEALTH INDICATORS ({b['file']})")
    print("-" * 72)
    print(f"Raw Shape:   {b['shape'][0]:,} rows x {b['shape'][1]} cols | Memory: {b['memory_mb']} MB")
    print(f"Dedup Shape: {b['shape_after_exact_dedup'][0]:,} rows x {b['shape_after_exact_dedup'][1]} cols")
    print(f"Columns ({len(b['columns'])}): {b['columns']}")
    print(f"Explicit NaN values: {b['total_explicit_nulls']}")
    print(f"Non-integer-valued columns: {b['non_integer_valued_columns'] or 'None (all stored as float/int whole numbers)'}")

    print("\nClass Distribution — RAW (Diabetes_012):")
    names = {"0.0": "No Diabetes", "1.0": "Prediabetes", "2.0": "Diabetes", "0": "No Diabetes", "1": "Prediabetes", "2": "Diabetes"}
    for k, v in b["class_distribution_raw"].items():
        print(f"  Class {k} ({names.get(k, '?')}): {v['count']:>7,} ({v['pct']:.2f}%)")

    print("\nClass Distribution — AFTER EXACT DEDUPLICATION:")
    for k, v in b["class_distribution_dedup"].items():
        print(f"  Class {k} ({names.get(k, '?')}): {v['count']:>7,} ({v['pct']:.2f}%)")

    print("\nDuplicate Analysis:")
    for k, v in b["duplicates"].items():
        print(f"  {k}: {v}")
    print("\nExact Duplicates (extra rows) by Class:")
    for k, v in b["exact_duplicates_by_class"].items():
        print(f"  Class {k}: {v['exact_dup_extra']:>6,} ({v['pct_of_raw_class']:.2f}% of raw class)")

    print("\nValue Range Sanity Checks:")
    for k, v in b["range_checks"].items():
        print(f"  {k}: {v:,}")

    print("\nFeature Schema Summary:")
    for col, info in b["column_info"].items():
        print(
            f"  {col:22s} | dtype={info['dtype']:7s} | nunique={info['nunique']:3d} "
            f"| min={info['min']:5.1f} | med={info['median']:5.1f} | max={info['max']:5.1f} "
            f"| nulls={info['nulls']}"
        )


def main() -> None:
    report = {
        "environment": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "pima": audit_pima(PIMA_PATH),
        "brfss": audit_brfss(BRFSS_PATH),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nSaved structured audit summary to: {OUT_JSON}")


if __name__ == "__main__":
    main()
