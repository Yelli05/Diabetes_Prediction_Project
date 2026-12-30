"""
Phase 4 Probability Threshold / Class-Multiplier Optimization,
Statistical Significance Tests (McNemar, Paired Bootstrap, Paired t-test),
and Phase 4 Publication-Ready 300-DPI Plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

from src.config import RANDOM_STATE
from src.metrics import OKABE_ITO, _ensure_matplotlib


# ---------------------------------------------------------------------------
# 1. Binary Threshold Optimization (Pima — Strictly on OOF Probabilities)
# ---------------------------------------------------------------------------
def optimize_binary_threshold(
    y_true: np.ndarray,
    proba_pos: np.ndarray,
    grid_min: float = 0.15,
    grid_max: float = 0.85,
    grid_step: float = 0.01,
) -> dict[str, Any]:
    """
    Scan decision thresholds strictly on OOF validation probabilities.
    Returns both:
    - `best_macro_f1`: primary threshold maximizing Macro-F1
    - `clinical_screening`: secondary threshold maximizing Diabetes Recall
      subject to Precision(C1) >= 0.50 and Specificity(C0) >= 0.60
    """
    y_true = np.asarray(y_true, dtype=int)
    proba_pos = np.asarray(proba_pos, dtype=float)
    thresholds = np.round(np.arange(grid_min, grid_max + 1e-9, grid_step), 4)

    curve_rows = []
    for t in thresholds:
        pred = (proba_pos >= t).astype(int)
        curve_rows.append(
            {
                "threshold": float(t),
                "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
                "precision_class_1": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
                "recall_class_1": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
                "recall_class_0": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
            }
        )

    curve_df = pd.DataFrame(curve_rows)
    best_idx = curve_df["f1_macro"].idxmax()
    best_row = curve_df.loc[best_idx]

    feasible = curve_df[
        (curve_df["precision_class_1"] >= 0.50) & (curve_df["recall_class_0"] >= 0.60)
    ]
    if len(feasible) > 0:
        clin_idx = feasible.sort_values(
            ["recall_class_1", "f1_macro"], ascending=False
        ).index[0]
        clin_row = curve_df.loc[clin_idx]
    else:
        clin_row = best_row

    return {
        "best_macro_f1": {
            "threshold": float(best_row["threshold"]),
            "f1_macro": round(float(best_row["f1_macro"]), 4),
            "recall_class_1": round(float(best_row["recall_class_1"]), 4),
            "precision_class_1": round(float(best_row["precision_class_1"]), 4),
            "recall_class_0": round(float(best_row["recall_class_0"]), 4),
        },
        "clinical_screening": {
            "threshold": float(clin_row["threshold"]),
            "f1_macro": round(float(clin_row["f1_macro"]), 4),
            "recall_class_1": round(float(clin_row["recall_class_1"]), 4),
            "precision_class_1": round(float(clin_row["precision_class_1"]), 4),
            "recall_class_0": round(float(clin_row["recall_class_0"]), 4),
        },
        "curve_df": curve_df,
    }


# ---------------------------------------------------------------------------
# 2. 3-Class Probability Multiplier Optimization (BRFSS — Strictly on X_val)
# ---------------------------------------------------------------------------
def _eval_multipliers(y_true: np.ndarray, proba: np.ndarray, m1: float, m2: float) -> tuple[float, float, float, float]:
    scaled = proba.copy()
    scaled[:, 1] *= m1
    scaled[:, 2] *= m2
    pred = np.argmax(scaled, axis=1)
    f1m = float(f1_score(y_true, pred, average="macro", labels=[0, 1, 2], zero_division=0))
    bal = float(balanced_accuracy_score(y_true, pred))
    rec1 = float(recall_score(y_true, pred, labels=[1], average="macro", zero_division=0))
    rec2 = float(recall_score(y_true, pred, labels=[2], average="macro", zero_division=0))
    return f1m, bal, rec1, rec2


def optimize_multiclass_multipliers(
    y_true: np.ndarray,
    proba: np.ndarray,
    min_prediab_recall: float = 0.15,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """
    Deterministic two-stage coarse-to-fine search over `m = (1.0, m1, m2)` where
    `y_pred = argmax(p * m)`. Fixes the argmax calibration trap under severe skew.

    Returns both:
    - `best_macro_f1`: unconstrained Macro-F1 optimum on `X_val`
    - `screening_aware`: best Macro-F1 with `Recall(Class 1) >= min_prediab_recall`
    """
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)

    # Pre-check default argmax
    def_f1, def_bal, def_r1, def_r2 = _eval_multipliers(y_true, proba, 1.0, 1.0)

    if fast_mode:
        m1_coarse = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0])
        m2_coarse = np.array([0.4, 0.8, 1.0, 1.5, 2.5])
    else:
        m1_coarse = np.unique(
            np.round(
                np.concatenate(
                    [
                        np.geomspace(0.25, 2.0, 9),
                        np.geomspace(2.2, 20.0, 12),
                    ]
                ),
                3,
            )
        )
        m2_coarse = np.unique(
            np.round(np.geomspace(0.25, 4.0, 15), 3)
        )

    records = []
    for m1 in m1_coarse:
        for m2 in m2_coarse:
            f1m, bal, r1, r2 = _eval_multipliers(y_true, proba, float(m1), float(m2))
            records.append((float(m1), float(m2), f1m, bal, r1, r2))

    grid_df = pd.DataFrame(
        records, columns=["m1", "m2", "f1_macro", "balanced_accuracy", "recall_c1", "recall_c2"]
    )

    def _refine(seed_m1: float, seed_m2: float, require_r1: bool) -> dict[str, Any]:
        if fast_mode:
            best = (seed_m1, seed_m2) + _eval_multipliers(y_true, proba, seed_m1, seed_m2)
            return {
                "multipliers": [1.0, round(best[0], 4), round(best[1], 4)],
                "f1_macro": round(best[2], 4),
                "balanced_accuracy": round(best[3], 4),
                "recall_class_1": round(best[4], 4),
                "recall_class_2": round(best[5], 4),
            }
        m1_fine = np.linspace(max(0.1, seed_m1 * 0.7), seed_m1 * 1.35, 9)
        m2_fine = np.linspace(max(0.1, seed_m2 * 0.75), seed_m2 * 1.3, 9)
        best = (seed_m1, seed_m2) + _eval_multipliers(y_true, proba, seed_m1, seed_m2)
        for m1 in m1_fine:
            for m2 in m2_fine:
                f1m, bal, r1, r2 = _eval_multipliers(y_true, proba, float(m1), float(m2))
                if require_r1 and r1 < min_prediab_recall:
                    continue
                if f1m > best[2]:
                    best = (float(m1), float(m2), f1m, bal, r1, r2)
        return {
            "multipliers": [1.0, round(best[0], 4), round(best[1], 4)],
            "f1_macro": round(best[2], 4),
            "balanced_accuracy": round(best[3], 4),
            "recall_class_1": round(best[4], 4),
            "recall_class_2": round(best[5], 4),
        }

    top_uncon = grid_df.sort_values("f1_macro", ascending=False).iloc[0]
    best_macro_f1 = _refine(float(top_uncon["m1"]), float(top_uncon["m2"]), require_r1=False)

    feas = grid_df[grid_df["recall_c1"] >= min_prediab_recall]
    if len(feas) > 0:
        top_scr = feas.sort_values("f1_macro", ascending=False).iloc[0]
        screening_aware = _refine(float(top_scr["m1"]), float(top_scr["m2"]), require_r1=True)
    else:
        top_scr = grid_df.sort_values(["recall_c1", "f1_macro"], ascending=False).iloc[0]
        screening_aware = _refine(float(top_scr["m1"]), float(top_scr["m2"]), require_r1=False)

    return {
        "default": {
            "multipliers": [1.0, 1.0, 1.0],
            "f1_macro": round(def_f1, 4),
            "balanced_accuracy": round(def_bal, 4),
            "recall_class_1": round(def_r1, 4),
            "recall_class_2": round(def_r2, 4),
        },
        "best_macro_f1": best_macro_f1,
        "screening_aware": screening_aware,
    }


# ---------------------------------------------------------------------------
# 3. Statistical Significance Tests
# ---------------------------------------------------------------------------
def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """
    McNemar's test comparing classification correctness of Model A vs Model B
    on the exact same locked test set. Uses exact binomial test when
    discordant pairs `(b + c) < 25`, and Edwards continuity-corrected chi2 otherwise.
    """
    y_true = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == y_true
    b_ok = np.asarray(pred_b, dtype=int) == y_true

    b = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n_disc = b + c

    if n_disc == 0:
        return {"a_right_b_wrong": b, "a_wrong_b_right": c, "test_used": "identical", "statistic": 0.0, "p_value": 1.0}
    if n_disc < 25:
        res = stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
        return {
            "a_right_b_wrong": b,
            "a_wrong_b_right": c,
            "test_used": "exact_binomial",
            "statistic": round(float(min(b, c)), 4),
            "p_value": float(res.pvalue),
        }
    chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc
    pval = float(stats.chi2.sf(chi2, df=1))
    return {
        "a_right_b_wrong": b,
        "a_wrong_b_right": c,
        "test_used": "chi2_continuity_corrected",
        "statistic": round(float(chi2), 4),
        "p_value": pval,
    }


def paired_bootstrap_metric_diff(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_baseline: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Paired bootstrap test for `metric(candidate) - metric(baseline)` on the
    locked test set. Reports 95% percentile CI and two-sided empirical p-value.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    pred_c = np.asarray(pred_candidate, dtype=int)
    pred_b = np.asarray(pred_baseline, dtype=int)
    n = len(y_true)
    labels = list(range(n_classes))

    obs_f1 = float(
        f1_score(y_true, pred_c, average="macro", labels=labels, zero_division=0)
        - f1_score(y_true, pred_b, average="macro", labels=labels, zero_division=0)
    )
    obs_bal = float(
        balanced_accuracy_score(y_true, pred_c) - balanced_accuracy_score(y_true, pred_b)
    )

    diffs_f1 = np.empty(n_boot, dtype=float)
    diffs_bal = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pcb = pred_c[idx]
        pbb = pred_b[idx]
        diffs_f1[i] = (
            f1_score(yb, pcb, average="macro", labels=labels, zero_division=0)
            - f1_score(yb, pbb, average="macro", labels=labels, zero_division=0)
        )
        diffs_bal[i] = balanced_accuracy_score(yb, pcb) - balanced_accuracy_score(yb, pbb)

    # Two-sided bootstrap p-value around 0
    p_f1 = float(2.0 * min(np.mean(diffs_f1 <= 0.0), np.mean(diffs_f1 >= 0.0)))
    p_bal = float(2.0 * min(np.mean(diffs_bal <= 0.0), np.mean(diffs_bal >= 0.0)))
    p_f1 = min(1.0, p_f1)
    p_bal = min(1.0, p_bal)

    return {
        "n_boot": int(n_boot),
        "delta_f1_macro": round(obs_f1, 4),
        "delta_f1_macro_ci95_low": round(float(np.percentile(diffs_f1, 2.5)), 4),
        "delta_f1_macro_ci95_high": round(float(np.percentile(diffs_f1, 97.5)), 4),
        "delta_f1_macro_p_value": round(p_f1, 5),
        "delta_balanced_acc": round(obs_bal, 4),
        "delta_bal_acc_ci95_low": round(float(np.percentile(diffs_bal, 2.5)), 4),
        "delta_bal_acc_ci95_high": round(float(np.percentile(diffs_bal, 97.5)), 4),
        "delta_bal_acc_p_value": round(p_bal, 5),
    }


def paired_ttest_folds(
    scores_candidate: list[float],
    scores_baseline: list[float],
) -> dict[str, Any]:
    """5-fold paired t-test on Pima CV scores."""
    a = np.asarray(scores_candidate, dtype=float)
    b = np.asarray(scores_baseline, dtype=float)
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "mean_diff": round(float(np.mean(a - b)), 4),
        "std_diff": round(float(np.std(a - b, ddof=1)), 4) if len(a) > 1 else 0.0,
        "t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else 0.0,
        "p_value": round(float(p_val), 5) if np.isfinite(p_val) else 1.0,
    }


# ---------------------------------------------------------------------------
# 4. Phase 4 300-DPI Diagnostic Figures
# ---------------------------------------------------------------------------
def plot_binary_threshold_curves(
    curves: dict[str, tuple[pd.DataFrame, float]],
    title: str,
    save_path: Path,
) -> Path:
    """Plot Pima OOF Macro-F1 & Diabetes Recall vs decision threshold."""
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for i, (name, (df, t_star)) in enumerate(curves.items()):
        c = OKABE_ITO[i % len(OKABE_ITO)]
        ax1.plot(df["threshold"], df["f1_macro"], color=c, lw=1.8, label=f"{name} (t*={t_star:.2f})")
        ax1.axvline(t_star, color=c, linestyle=":", lw=1.1, alpha=0.7)
        ax2.plot(df["threshold"], df["recall_class_1"], color=c, lw=1.8, label=f"{name} Recall (C1)")

    ax1.axvline(0.50, color="black", linestyle="--", lw=1.0, alpha=0.5, label="Default (0.50)")
    ax1.set_xlabel("Decision Threshold")
    ax1.set_ylabel("Macro-F1 (OOF)")
    ax1.set_title("OOF Macro-F1 vs Threshold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.axvline(0.50, color="black", linestyle="--", lw=1.0, alpha=0.5, label="Default (0.50)")
    ax2.set_xlabel("Decision Threshold")
    ax2.set_ylabel("Diabetes Recall (Class 1)")
    ax2.set_title("Clinical Sensitivity vs Threshold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_brfss_calibration_fix(
    compare_df: pd.DataFrame,
    title: str,
    save_path: Path,
) -> Path:
    """
    Before vs. After Validation-Tuned Class Multipliers on BRFSS.
    Columns expected: model, f1_macro_default, f1_macro_tuned,
    recall_c1_default, recall_c1_tuned, balanced_acc_default, balanced_acc_tuned.
    """
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    models = compare_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = [
        ("f1_macro_default", "f1_macro_tuned", "Macro-F1"),
        ("recall_c1_default", "recall_c1_tuned", "Prediabetes Recall (Class 1)"),
        ("balanced_acc_default", "balanced_acc_tuned", "Balanced Accuracy"),
    ]
    for ax, (col_d, col_t, ylabel) in zip(axes, panels):
        b1 = ax.bar(x - w / 2, compare_df[col_d], w, label="Default argmax", color="#999999")
        b2 = ax.bar(x + w / 2, compare_df[col_t], w, label="Val-Tuned Multipliers", color="#0072B2")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, max(0.75, float(max(compare_df[col_d].max(), compare_df[col_t].max())) + 0.16))
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path
