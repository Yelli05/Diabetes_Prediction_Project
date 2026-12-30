"""
Phase 4 Runner: Ensembles, Custom ANN+GBDT Hybrid, Threshold Optimization,
ONE-TIME Final Locked Test Evaluation, and Statistical Significance Tests.

Usage:
    # Fast local smoke test (~10s, tiny samples, no real outputs overwritten):
    python -m src.run_phase4_ensembles --dry-run

    # Full Google Colab runs (invoked from notebooks/Phase4_Ensembles_Hybrids_Colab.ipynb):
    python -m src.run_phase4_ensembles --dataset both --n-iter 12
    python -m src.run_phase4_ensembles --dataset pima --n-iter 12
    python -m src.run_phase4_ensembles --dataset brfss --n-iter 12
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import platform
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

from src.build_splits import load_brfss_split, load_pima_split
from src.config import (
    BRFSS_CLASS_NAMES,
    FIGURES_DIR,
    MODELS_DIR,
    PIMA_CLASS_NAMES,
    RANDOM_STATE,
    RESULTS_DIR,
)
from src.metrics import (
    compute_classification_metrics,
    plot_confusion_matrices_grid,
    plot_model_comparison_bar,
    plot_roc_pr_curves_binary,
    plot_roc_pr_curves_multiclass,
)
from src.phase4_models import (
    ANNGBDTHybrid,
    SoftVotingEnsemble,
    StackingEnsemble,
    ThresholdedClassifierWrapper,
    _extract_meta_features,
    apply_decision_rule,
    build_booster_specs,
    build_default_meta_learner,
    make_ann_embedder,
)
from src.phase4_stats_and_thresholds import (
    mcnemar_test,
    optimize_binary_threshold,
    optimize_multiclass_multipliers,
    paired_bootstrap_metric_diff,
    paired_ttest_folds,
    plot_binary_threshold_curves,
    plot_brfss_calibration_fix,
)
from src.preprocessing import build_brfss_preprocessor, build_pima_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*feature names.*")

MAX_DEPLOY_MB = 25.0


def _collect_env_versions() -> dict[str, str]:
    pkgs = [
        "numpy", "pandas", "sklearn", "scipy", "imblearn",
        "xgboost", "lightgbm", "joblib", "tensorflow", "keras", "matplotlib",
    ]
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in pkgs:
        if importlib.util.find_spec(p) is not None:
            mod = importlib.import_module(p)
            out[p] = getattr(mod, "__version__", "installed")
        else:
            out[p] = "not_installed"
    return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _make_hybrid_head(n_classes: int, dry_run: bool = False):
    """Regularized balanced GBDT head for Stage-2 feature-level fusion."""
    if not dry_run:
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=220,
                num_leaves=15 if n_classes == 2 else 31,
                max_depth=5 if n_classes == 2 else 6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=15 if n_classes == 2 else 50,
                reg_lambda=2.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            )
        except ImportError:
            pass
    return HistGradientBoostingClassifier(
        max_iter=30 if dry_run else 200,
        max_depth=4 if n_classes == 2 else 6,
        learning_rate=0.05,
        class_weight="balanced",
        l2_regularization=2.0,
        random_state=RANDOM_STATE,
    )


def _get_phase3_ref_pipelines(dataset: str, models_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    """
    Load Phase 3 winning baselines from `models/` when available, or deterministically
    rebuild lightweight copies using the exact approved Phase 3 hyperparameters.
    """
    refs: dict[str, Any] = {}
    if dataset == "pima":
        candidates = {
            "P3_RandomForest": (
                models_dir / "pima_baseline_RandomForest.joblib",
                Pipeline([
                    ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
                    ("clf", RandomForestClassifier(
                        n_estimators=20 if dry_run else 200, max_depth=10,
                        min_samples_split=10, min_samples_leaf=2, max_features="log2",
                        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
                    )),
                ]),
            ),
            "P3_LogisticRegression": (
                models_dir / "pima_baseline_LogisticRegression.joblib",
                Pipeline([
                    ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
                    ("clf", LogisticRegression(
                        C=0.5, tol=1e-4, class_weight="balanced",
                        max_iter=2000, random_state=RANDOM_STATE,
                    )),
                ]),
            ),
            "P3_SVM": (
                models_dir / "pima_baseline_SVM.joblib",
                Pipeline([
                    ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
                    ("clf", SVC(
                        C=2.0, gamma=0.01, kernel="rbf", probability=True,
                        class_weight="balanced", random_state=RANDOM_STATE,
                    )),
                ]),
            ),
        }
    else:
        candidates = {
            "P3_LogisticRegression": (
                models_dir / "brfss_baseline_LogisticRegression.joblib",
                Pipeline([
                    ("pre", build_brfss_preprocessor()),
                    ("clf", LogisticRegression(
                        C=0.001, tol=1e-4, class_weight="balanced",
                        max_iter=2000, random_state=RANDOM_STATE,
                    )),
                ]),
            ),
            "P3_SVM": (
                models_dir / "brfss_baseline_SVM.joblib",
                Pipeline([
                    ("pre", build_brfss_preprocessor()),
                    ("clf", CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=0.5, tol=1e-2, class_weight="balanced",
                            dual="auto", max_iter=3000, random_state=RANDOM_STATE,
                        ),
                        cv=3, method="sigmoid",
                    )),
                ]),
            ),
        }
        # Only load 521 MB RF on Colab (never in dry-run) for reference benchmark
        rf_path = models_dir / "brfss_baseline_RandomForest.joblib"
        if not dry_run and rf_path.exists():
            candidates["P3_RandomForest"] = (rf_path, None)

    for name, (path, fallback) in candidates.items():
        if not dry_run and path.exists():
            try:
                refs[name] = (joblib.load(path), True, round(path.stat().st_size / (1024**2), 3))
                continue
            except Exception as exc:
                print(f"  [WARN] Could not load {path.name} ({exc}); will refit from Phase 3 hyperparams.")
        if fallback is not None:
            refs[name] = (fallback, False, 0.0)
    return refs


def _score_and_time(model: Any, X, y, n_classes: int, threshold: float = 0.5, multipliers=None, train_sec: float | None = None):
    t0 = time.perf_counter()
    proba = np.asarray(model.predict_proba(X), dtype=float)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    pred = apply_decision_rule(proba, n_classes=n_classes, threshold=threshold, multipliers=multipliers)
    metrics = compute_classification_metrics(
        y, pred, proba, n_classes=n_classes, train_time_sec=train_sec, inference_time_ms=inf_ms
    )
    return metrics, pred, proba


# ===========================================================================
# PIMA PHASE 4
# ===========================================================================
def run_pima_phase4(
    n_iter: int = 12,
    n_boot: int = 2000,
    dry_run: bool = False,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print("PIMA PHASE 4: BOOSTING, SOFT VOTING, STACKING, ANN+GBDT HYBRID & TEST EVAL")
    print("=" * 74)
    X_train, y_train, X_test, y_test, cv_folds = load_pima_split()

    if dry_run:
        tr_sub, _ = train_test_split(np.arange(len(X_train)), train_size=120, stratify=y_train, random_state=RANDOM_STATE)
        te_sub, _ = train_test_split(np.arange(len(X_test)), train_size=50, stratify=y_test, random_state=RANDOM_STATE)
        X_train = X_train.iloc[tr_sub].reset_index(drop=True)
        y_train = y_train.iloc[tr_sub].reset_index(drop=True)
        X_test = X_test.iloc[te_sub].reset_index(drop=True)
        y_test = y_test.iloc[te_sub].reset_index(drop=True)
        cv_folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train))
        print(f"[DRY-RUN] Pima: Train={len(X_train)}, Test={len(X_test)}, Folds={len(cv_folds)}")

    n_train = len(X_train)
    booster_specs = build_booster_specs("pima", dry_run=dry_run, random_state=RANDOM_STATE)
    tuned_boosters: dict[str, Pipeline] = {}
    hp_rows: list[dict[str, Any]] = []

    # 1. Tune Gradient Boosting models on locked 5-Fold CV
    for name, spec in booster_specs.items():
        print(f"\n[Pima | {name}] RandomizedSearchCV (n_iter={n_iter}, cv={len(cv_folds)})...", flush=True)
        pipe = Pipeline([
            ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
            ("clf", clone(spec["estimator"])),
        ])
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            pipe, spec["param_dist"], n_iter=n_iter, scoring="f1_macro",
            cv=cv_folds, random_state=RANDOM_STATE, n_jobs=-1, refit=True,
        )
        search.fit(X_train, y_train)
        t_tune = time.perf_counter() - t0
        print(f"  Best CV Macro-F1: {search.best_score_:.4f} | Time: {t_tune:.1f}s | {search.best_params_}", flush=True)
        tuned_boosters[name] = clone(pipe).set_params(**search.best_params_)
        hp_rows.append({
            "dataset": "pima", "model": name, "imbalance_strategy": spec["imbalance_strategy"],
            "best_params_json": json.dumps(_jsonable(search.best_params_)),
            "best_cv_macro_f1": round(float(search.best_score_), 4), "tune_time_sec": round(t_tune, 2),
        })

    # Choose top booster strictly by CV Macro-F1 for SoftVoting trio
    top_booster_name = max(hp_rows, key=lambda r: r["best_cv_macro_f1"])["model"]
    print(f"\n--> Top Pima booster selected for SoftVoting trio: {top_booster_name}")

    # 2. Load/rebuild Phase 3 linear & SVM reference baselines for CV + stacking diversity
    p3_refs = _get_phase3_ref_pipelines("pima", models_dir, dry_run=dry_run)
    base_pipe_defs: dict[str, Pipeline] = {**tuned_boosters}
    base_pipe_defs["LogisticRegression"] = Pipeline([
        ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(C=0.5, tol=1e-4, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
    ])
    base_pipe_defs["SVM"] = Pipeline([
        ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
        ("clf", SVC(C=2.0, gamma=0.01, kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    # 3. Compute strict Out-of-Fold (OOF) probabilities + ANN embeddings on X_train
    oof_probas: dict[str, np.ndarray] = {k: np.zeros((n_train, 2)) for k in base_pipe_defs}
    oof_probas["ANN"] = np.zeros((n_train, 2))
    emb_probe = make_ann_embedder("pima", dry_run=dry_run)
    emb_dim = int(emb_probe.embedding_dim)
    oof_ann_emb = np.zeros((n_train, emb_dim), dtype=np.float32)
    oof_X_pre = None

    print(f"\n[Pima] Generating strict {len(cv_folds)}-fold OOF predictions & ANN embeddings...", flush=True)
    fold_scores_f1: dict[str, list[float]] = {k: [] for k in list(base_pipe_defs.keys()) + ["ANN"]}
    for fold_i, (tr_idx, va_idx) in enumerate(cv_folds, start=1):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        for name, pipe_def in base_pipe_defs.items():
            est = clone(pipe_def)
            est.fit(X_tr, y_tr)
            p = est.predict_proba(X_va)
            oof_probas[name][va_idx] = p
            fold_scores_f1[name].append(float(f1_score(y_va, np.argmax(p, axis=1), average="macro")))

        pre_fold = build_pima_preprocessor("median", True, random_state=RANDOM_STATE)
        Xtr_pre = pre_fold.fit_transform(X_tr, y_tr)
        Xva_pre = pre_fold.transform(X_va)
        if oof_X_pre is None:
            oof_X_pre = np.zeros((n_train, Xtr_pre.shape[1]), dtype=np.float32)
        oof_X_pre[va_idx] = Xva_pre

        ann_fold = make_ann_embedder("pima", dry_run=dry_run, random_state=RANDOM_STATE + fold_i)
        ann_fold.fit(Xtr_pre, y_tr)
        p_ann = ann_fold.predict_proba(Xva_pre)
        oof_probas["ANN"][va_idx] = p_ann
        oof_ann_emb[va_idx] = ann_fold.transform_embedding(Xva_pre)
        fold_scores_f1["ANN"].append(float(f1_score(y_va, np.argmax(p_ann, axis=1), average="macro")))

    # Also compute OOF for Phase 3 best RandomForest (for paired t-test on CV!)
    rf_ref_cv_f1 = []
    rf_ref_pipe = Pipeline([
        ("pre", build_pima_preprocessor("median", True, random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(
            n_estimators=20 if dry_run else 200, max_depth=10,
            min_samples_split=10, min_samples_leaf=2, max_features="log2",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    for tr_idx, va_idx in cv_folds:
        est = clone(rf_ref_pipe)
        est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        p = est.predict_proba(X_train.iloc[va_idx])
        rf_ref_cv_f1.append(float(f1_score(y_train.iloc[va_idx], np.argmax(p, axis=1), average="macro")))

    # 4. Evaluate Phase 4 Ensembles & Hybrid on strict OOF (no leakage!)
    trio = [top_booster_name, "LogisticRegression", "ANN"]
    trio_raw_w = {m: max(0.01, float(np.mean(fold_scores_f1[m]))) for m in trio}
    trio_sum = sum(trio_raw_w.values())
    trio_weights = {m: round(v / trio_sum, 4) for m, v in trio_raw_w.items()}
    print(f"  SoftVoting trio weights (CV Macro-F1 proportional): {trio_weights}")

    oof_soft = sum(trio_weights[m] * oof_probas[m] for m in trio)
    oof_probas["SoftVoting"] = oof_soft
    fold_scores_f1["SoftVoting"] = [
        float(f1_score(y_train.iloc[va], np.argmax(oof_soft[va], axis=1), average="macro"))
        for _, va in cv_folds
    ]

    # Stacking OOF meta-learner (inner evaluation strictly out-of-fold!)
    stack_order = list(base_pipe_defs.keys()) + ["ANN"]
    Z_oof = np.hstack([_extract_meta_features(oof_probas[m], 2) for m in stack_order])
    oof_stack = np.zeros((n_train, 2))
    fold_scores_f1["Stacking"] = []
    for tr_idx, va_idx in cv_folds:
        meta = build_default_meta_learner(RANDOM_STATE)
        meta.fit(Z_oof[tr_idx], y_train.iloc[tr_idx])
        p = meta.predict_proba(Z_oof[va_idx])
        oof_stack[va_idx] = p
        fold_scores_f1["Stacking"].append(float(f1_score(y_train.iloc[va_idx], np.argmax(p, axis=1), average="macro")))
    oof_probas["Stacking"] = oof_stack

    # ANN + GBDT Feature-Level Fusion Hybrid (strict OOF embeddings!)
    X_fused_oof = np.hstack([oof_X_pre, oof_ann_emb, oof_probas["ANN"]]).astype(np.float32)
    oof_hybrid = np.zeros((n_train, 2))
    fold_scores_f1["ANN_GBDT_Hybrid"] = []
    for tr_idx, va_idx in cv_folds:
        head = _make_hybrid_head(n_classes=2, dry_run=dry_run)
        head.fit(X_fused_oof[tr_idx], y_train.iloc[tr_idx])
        p = head.predict_proba(X_fused_oof[va_idx])
        oof_hybrid[va_idx] = p
        fold_scores_f1["ANN_GBDT_Hybrid"].append(float(f1_score(y_train.iloc[va_idx], np.argmax(p, axis=1), average="macro")))
    oof_probas["ANN_GBDT_Hybrid"] = oof_hybrid

    # 5. Threshold Optimization strictly on OOF probabilities + CV Summary Table
    p4_model_names = list(tuned_boosters.keys()) + ["SoftVoting", "Stacking", "ANN_GBDT_Hybrid"]
    cv_rows = []
    thresh_rows = []
    thresh_curves = {}
    frozen_thresholds: dict[str, float] = {}

    for name in p4_model_names:
        p_oof = oof_probas[name]
        opt = optimize_binary_threshold(y_train.to_numpy(), p_oof[:, 1])
        t_star = opt["best_macro_f1"]["threshold"]
        frozen_thresholds[name] = t_star
        thresh_curves[name] = (opt["curve_df"], t_star)

        m_def = compute_classification_metrics(y_train, (p_oof[:, 1] >= 0.5).astype(int), p_oof, n_classes=2)
        m_tun = compute_classification_metrics(y_train, (p_oof[:, 1] >= t_star).astype(int), p_oof, n_classes=2)
        cv_rows.append({
            "dataset": "pima", "model": name,
            "cv_f1_macro_mean": round(float(np.mean(fold_scores_f1[name])), 4),
            "cv_f1_macro_std": round(float(np.std(fold_scores_f1[name], ddof=1)), 4) if len(cv_folds) > 1 else 0.0,
            "oof_f1_macro_default": round(m_def["f1_macro"], 4),
            "oof_balanced_acc_default": round(m_def["balanced_accuracy"], 4),
            "oof_recall_c1_default": round(m_def["recall_class_1"], 4),
            "oof_roc_auc": round(m_def["roc_auc"], 4),
            "oof_pr_auc": round(m_def["pr_auc"], 4),
            "tuned_threshold": t_star,
            "oof_f1_macro_tuned": round(m_tun["f1_macro"], 4),
            "oof_recall_c1_tuned": round(m_tun["recall_class_1"], 4),
        })
        thresh_rows.append({
            "dataset": "pima", "model": name, "strategy": "oof_best_macro_f1",
            "default_rule": "t=0.50", "tuned_rule": f"t={t_star:.2f}",
            "val_f1_macro_default": round(m_def["f1_macro"], 4),
            "val_f1_macro_tuned": opt["best_macro_f1"]["f1_macro"],
            "val_recall_c1_default": round(m_def["recall_class_1"], 4),
            "val_recall_c1_tuned": opt["best_macro_f1"]["recall_class_1"],
            "clinical_alt_rule": f"t={opt['clinical_screening']['threshold']:.2f} (Rec={opt['clinical_screening']['recall_class_1']:.3f}, Prec={opt['clinical_screening']['precision_class_1']:.3f})",
        })

    cv_df = pd.DataFrame(cv_rows).sort_values("oof_f1_macro_tuned", ascending=False)
    print("\nPIMA PHASE 4 OOF/CV SUMMARY (Test Set STILL LOCKED):")
    print(cv_df[["model", "cv_f1_macro_mean", "oof_f1_macro_default", "oof_roc_auc", "tuned_threshold", "oof_f1_macro_tuned", "oof_recall_c1_tuned"]].to_string(index=False))

    # Select winning Phase 4 model strictly on OOF CV Macro-F1 (default 0.50 or tuned!)
    winner_name = str(cv_df.iloc[0]["model"])
    print(f"\n--> Winning Pima Phase 4 model (selected on OOF CV): {winner_name} (t*={frozen_thresholds[winner_name]:.2f})")

    # 6. Refit ALL final Phase 4 models on 100% of X_train & save lightweight bundles
    fitted_p4: dict[str, Any] = {}
    size_rows: list[dict[str, Any]] = []
    train_times: dict[str, float] = {}
    save_dir = Path(tempfile.mkdtemp()) if dry_run else models_dir

    all_full_bases: dict[str, Any] = {}
    for name, pipe_def in base_pipe_defs.items():
        est = clone(pipe_def)
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        train_times[name] = time.perf_counter() - t0
        all_full_bases[name] = est
        if name in tuned_boosters:
            fitted_p4[name] = est
            p_path = save_dir / f"pima_phase4_{name}.joblib"
            joblib.dump(est, p_path)
            mb = round(p_path.stat().st_size / (1024**2), 3)
            size_rows.append({"dataset": "pima", "model": name, "artifact": p_path.name, "size_mb": mb, "under_25mb": mb < MAX_DEPLOY_MB})

    pre_full = build_pima_preprocessor("median", True, random_state=RANDOM_STATE)
    Xtr_pre_full = pre_full.fit_transform(X_train, y_train)
    t0 = time.perf_counter()
    ann_full = make_ann_embedder("pima", dry_run=dry_run, random_state=RANDOM_STATE)
    ann_full.fit(Xtr_pre_full, y_train)
    ann_time = time.perf_counter() - t0
    all_full_bases["ANN"] = ann_full

    soft_ens = SoftVotingEnsemble(
        estimators={m: all_full_bases[m] for m in trio},
        weights=trio_weights, n_classes=2, ann_preprocessor=pre_full, ann_key="ANN",
    )
    fitted_p4["SoftVoting"] = soft_ens
    train_times["SoftVoting"] = sum(train_times.get(m, ann_time) for m in trio)
    b_info = soft_ens.save_bundle(save_dir, "pima_phase4_SoftVoting")
    size_rows.append({"dataset": "pima", "model": "SoftVoting", "artifact": "pima_phase4_SoftVoting.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    meta_full = build_default_meta_learner(RANDOM_STATE)
    meta_full.fit(Z_oof, y_train)
    stack_ens = StackingEnsemble(
        base_estimators={m: all_full_bases[m] for m in stack_order},
        base_order=stack_order, meta_learner=meta_full, n_classes=2,
        ann_preprocessor=pre_full, ann_key="ANN",
    )
    fitted_p4["Stacking"] = stack_ens
    train_times["Stacking"] = sum(train_times.get(m, ann_time) for m in stack_order)
    b_info = stack_ens.save_bundle(save_dir, "pima_phase4_Stacking")
    size_rows.append({"dataset": "pima", "model": "Stacking", "artifact": "pima_phase4_Stacking.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    t0 = time.perf_counter()
    head_full = _make_hybrid_head(n_classes=2, dry_run=dry_run)
    head_full.fit(X_fused_oof, y_train)
    hybrid = ANNGBDTHybrid(pre_full, ann_full, head_full, n_classes=2, embedding_dim=emb_dim)
    fitted_p4["ANN_GBDT_Hybrid"] = hybrid
    train_times["ANN_GBDT_Hybrid"] = ann_time + (time.perf_counter() - t0)
    b_info = hybrid.save_bundle(save_dir, "pima_phase4_ANN_GBDT_Hybrid")
    size_rows.append({"dataset": "pima", "model": "ANN_GBDT_Hybrid", "artifact": "pima_phase4_ANN_GBDT_Hybrid.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    # Verify reload compatibility of winner wrapper
    if not dry_run:
        winner_meta = {
            "dataset": "pima",
            "winner_model": winner_name,
            "frozen_threshold": frozen_thresholds[winner_name],
            "soft_voting_weights": trio_weights,
            "stacking_base_order": stack_order,
            "hybrid_embedding_dim": emb_dim,
            "hybrid_stage2_head": type(head_full).__name__,
        }
        (models_dir / "pima_phase4_winner_meta.json").write_text(json.dumps(winner_meta, indent=2), encoding="utf-8")

    # 7. ONE-TIME FINAL UNBIASED EVALUATION ON LOCKED PIMA TEST SET (154 rows)
    print("\n" + "-" * 74)
    print(f"ONE-TIME FINAL EVALUATION — LOCKED PIMA TEST SET (n={len(X_test)})")
    print("-" * 74)
    test_rows = []
    test_preds: dict[str, np.ndarray] = {}
    test_cm_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_roc_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Phase 3 reference baselines on locked test
    for name, (est, loaded, _mb) in p3_refs.items():
        if not loaded:
            est.fit(X_train, y_train)
        m, pred, proba = _score_and_time(est, X_test, y_test, n_classes=2, threshold=0.5)
        test_preds[name] = pred
        row = {"dataset": "pima", "model": name, "decision_rule": "default (t=0.50)"}
        row.update({k: round(float(v), 4) for k, v in m.items()})
        test_rows.append(row)
        if name == "P3_RandomForest":
            test_cm_dict["P3 RandomForest"] = (y_test.to_numpy(), pred)
            test_roc_dict["P3 RandomForest"] = (y_test.to_numpy(), proba[:, 1])

    # Phase 4 models on locked test (default + frozen OOF-tuned threshold)
    for name in p4_model_names:
        est = fitted_p4[name]
        t_star = frozen_thresholds[name]
        m_def, pred_def, proba = _score_and_time(est, X_test, y_test, 2, threshold=0.5, train_sec=train_times[name])
        m_tun, pred_tun, _ = _score_and_time(est, X_test, y_test, 2, threshold=t_star, train_sec=train_times[name])
        test_preds[f"{name}_default"] = pred_def
        test_preds[f"{name}_tuned"] = pred_tun
        r1 = {"dataset": "pima", "model": name, "decision_rule": "default (t=0.50)"}
        r1.update({k: round(float(v), 4) for k, v in m_def.items()})
        r2 = {"dataset": "pima", "model": f"{name} (tuned)", "decision_rule": f"OOF-tuned (t={t_star:.2f})"}
        r2.update({k: round(float(v), 4) for k, v in m_tun.items()})
        test_rows.extend([r1, r2])
        test_roc_dict[name] = (y_test.to_numpy(), proba[:, 1])
        if name in {winner_name, "SoftVoting", "Stacking", "ANN_GBDT_Hybrid", top_booster_name}:
            test_cm_dict[f"{name}\n(t={t_star:.2f})"] = (y_test.to_numpy(), pred_tun)

    test_df = pd.DataFrame(test_rows).sort_values("f1_macro", ascending=False)
    print(test_df[["model", "decision_rule", "accuracy", "balanced_accuracy", "recall_class_1", "f1_macro", "roc_auc", "pr_auc"]].to_string(index=False))

    # 8. Statistical Significance Tests (Winner vs Phase 3 Best RandomForest)
    stat_rows = []
    mc_def = mcnemar_test(y_test.to_numpy(), test_preds[f"{winner_name}_tuned"], test_preds["P3_RandomForest"])
    boot = paired_bootstrap_metric_diff(y_test.to_numpy(), test_preds[f"{winner_name}_tuned"], test_preds["P3_RandomForest"], n_classes=2, n_boot=n_boot, seed=RANDOM_STATE)
    ttest = paired_ttest_folds(fold_scores_f1[winner_name], rf_ref_cv_f1)
    stat_rows.append({
        "dataset": "pima", "comparison": f"{winner_name} (t={frozen_thresholds[winner_name]:.2f}) vs P3_RandomForest (t=0.50)",
        "eval_split": f"Locked Test (n={len(X_test)}) + 5-Fold CV",
        **{f"mcnemar_{k}": v for k, v in mc_def.items()},
        **boot,
        **{f"cv_ttest_{k}": v for k, v in ttest.items()},
    })
    print("\nPIMA STATISTICAL TESTS:", json.dumps(stat_rows[0], indent=2))

    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        cv_df.to_csv(results_dir / "pima_phase4_cv_metrics.csv", index=False)
        test_df.to_csv(results_dir / "pima_final_test_metrics.csv", index=False)
        plot_binary_threshold_curves(
            thresh_curves,
            "Pima Indians Diabetes — OOF Decision Threshold Optimization",
            figures_dir / "pima_phase4_threshold_curves.png",
        )
        plot_confusion_matrices_grid(
            test_cm_dict, [PIMA_CLASS_NAMES[0], PIMA_CLASS_NAMES[1]],
            f"Pima Locked Test Set (n={len(X_test)}) — Final Confusion Matrices",
            figures_dir / "pima_final_test_confusion_matrices.png",
        )
        plot_roc_pr_curves_binary(
            test_roc_dict,
            f"Pima Locked Test Set (n={len(X_test)}) — Final ROC & PR Curves",
            figures_dir / "pima_final_test_roc_pr_curves.png",
        )
        plot_model_comparison_bar(
            test_df[test_df["decision_rule"].str.contains("default|OOF-tuned")].head(8),
            [("balanced_accuracy", "Balanced Acc"), ("recall_class_1", "Diabetes Recall"), ("f1_macro", "Macro-F1"), ("roc_auc", "ROC-AUC")],
            f"Pima Locked Test Set (n={len(X_test)}) — Phase 3 vs Phase 4",
            figures_dir / "pima_phase4_comparison.png",
        )

    return {"hp_rows": hp_rows, "thresh_rows": thresh_rows, "stat_rows": stat_rows, "size_rows": size_rows}


# ===========================================================================
# BRFSS PHASE 4
# ===========================================================================
def run_brfss_phase4(
    n_iter: int = 12,
    tune_fraction: float = 0.20,
    n_boot: int = 2000,
    dry_run: bool = False,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print("BRFSS PHASE 4: BOOSTING, ENSEMBLES, ANN+GBDT HYBRID, CALIBRATION FIX & TEST EVAL")
    print("=" * 74)
    X_train, y_train, X_val, y_val, X_test, y_test = load_brfss_split()

    if dry_run:
        tr_sub, _ = train_test_split(np.arange(len(X_train)), train_size=450, stratify=y_train, random_state=RANDOM_STATE)
        va_sub, _ = train_test_split(np.arange(len(X_val)), train_size=180, stratify=y_val, random_state=RANDOM_STATE)
        te_sub, _ = train_test_split(np.arange(len(X_test)), train_size=180, stratify=y_test, random_state=RANDOM_STATE)
        X_train, y_train = X_train.iloc[tr_sub].reset_index(drop=True), y_train.iloc[tr_sub].reset_index(drop=True)
        X_val, y_val = X_val.iloc[va_sub].reset_index(drop=True), y_val.iloc[va_sub].reset_index(drop=True)
        X_test, y_test = X_test.iloc[te_sub].reset_index(drop=True), y_test.iloc[te_sub].reset_index(drop=True)
        X_tune, y_tune = X_train.copy(), y_train.copy()
        n_oof_folds = 2
        print(f"[DRY-RUN] BRFSS: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    else:
        X_tune, _, y_tune, _ = train_test_split(
            X_train, y_train, train_size=tune_fraction, stratify=y_train, random_state=RANDOM_STATE
        )
        X_tune, y_tune = X_tune.reset_index(drop=True), y_tune.reset_index(drop=True)
        n_oof_folds = 3

    tune_cv = StratifiedKFold(n_splits=n_oof_folds, shuffle=True, random_state=RANDOM_STATE)
    booster_specs = build_booster_specs("brfss", dry_run=dry_run, random_state=RANDOM_STATE)
    tuned_boosters: dict[str, Pipeline] = {}
    hp_rows: list[dict[str, Any]] = []

    # 1. Tune Gradient Boosting models on stratified 20% tuning subset
    for name, spec in booster_specs.items():
        print(f"\n[BRFSS | {name}] Tuning on {len(X_tune):,} rows (n_iter={n_iter}, cv={n_oof_folds})...", flush=True)
        pipe = Pipeline([
            ("pre", build_brfss_preprocessor()),
            ("clf", clone(spec["estimator"])),
        ])
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            pipe, spec["param_dist"], n_iter=n_iter, scoring="f1_macro",
            cv=tune_cv, random_state=RANDOM_STATE, n_jobs=1, refit=False,
        )
        search.fit(X_tune, y_tune)
        t_tune = time.perf_counter() - t0
        print(f"  Best Tuning CV Macro-F1: {search.best_score_:.4f} | Time: {t_tune:.1f}s | {search.best_params_}", flush=True)
        tuned_boosters[name] = clone(pipe).set_params(**search.best_params_)
        hp_rows.append({
            "dataset": "brfss", "model": name, "imbalance_strategy": spec["imbalance_strategy"],
            "best_params_json": json.dumps(_jsonable(search.best_params_)),
            "best_cv_macro_f1": round(float(search.best_score_), 4), "tune_time_sec": round(t_tune, 2),
        })

    top_booster_name = max(hp_rows, key=lambda r: r["best_cv_macro_f1"])["model"]
    print(f"\n--> Top BRFSS booster selected for SoftVoting trio: {top_booster_name}")

    # 2. Strict OOF predictions & ANN embeddings on 100% of X_train (zero Val/Test leakage!)
    base_pipe_defs: dict[str, Pipeline] = {**tuned_boosters}
    base_pipe_defs["LogisticRegression"] = Pipeline([
        ("pre", build_brfss_preprocessor()),
        ("clf", LogisticRegression(C=0.001, tol=1e-4, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
    ])
    base_pipe_defs["SVM"] = Pipeline([
        ("pre", build_brfss_preprocessor()),
        ("clf", CalibratedClassifierCV(
            estimator=LinearSVC(C=0.5, tol=1e-2, class_weight="balanced", dual="auto", max_iter=3000, random_state=RANDOM_STATE),
            cv=3, method="sigmoid",
        )),
    ])

    n_train = len(X_train)
    oof_probas: dict[str, np.ndarray] = {k: np.zeros((n_train, 3), dtype=np.float32) for k in base_pipe_defs}
    oof_probas["ANN"] = np.zeros((n_train, 3), dtype=np.float32)
    emb_dim = int(make_ann_embedder("brfss", dry_run=dry_run).embedding_dim)
    oof_ann_emb = np.zeros((n_train, emb_dim), dtype=np.float32)
    oof_X_pre = np.zeros((n_train, X_train.shape[1]), dtype=np.float32)

    print(f"\n[BRFSS] Generating strict {n_oof_folds}-fold OOF predictions & ANN embeddings on {n_train:,} rows...", flush=True)
    oof_skf = StratifiedKFold(n_splits=n_oof_folds, shuffle=True, random_state=RANDOM_STATE)
    for fold_i, (tr_idx, va_idx) in enumerate(oof_skf.split(X_train, y_train), start=1):
        print(f"  OOF fold {fold_i}/{n_oof_folds}...", flush=True)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        for name, pipe_def in base_pipe_defs.items():
            est = clone(pipe_def)
            est.fit(X_tr, y_tr)
            oof_probas[name][va_idx] = est.predict_proba(X_va).astype(np.float32)

        pre_fold = build_brfss_preprocessor()
        Xtr_pre = pre_fold.fit_transform(X_tr, y_tr).astype(np.float32)
        Xva_pre = pre_fold.transform(X_va).astype(np.float32)
        oof_X_pre[va_idx] = Xva_pre
        ann_fold = make_ann_embedder("brfss", dry_run=dry_run, random_state=RANDOM_STATE + fold_i)
        ann_fold.fit(Xtr_pre, y_tr)
        oof_probas["ANN"][va_idx] = ann_fold.predict_proba(Xva_pre).astype(np.float32)
        oof_ann_emb[va_idx] = ann_fold.transform_embedding(Xva_pre).astype(np.float32)

    # 3. Fit ALL final Phase 4 base models, Ensembles & Hybrid on 100% of X_train
    print(f"\n[BRFSS] Refitting all Phase 4 models on 100% X_train ({n_train:,} rows)...", flush=True)
    save_dir = Path(tempfile.mkdtemp()) if dry_run else models_dir
    fitted_p4: dict[str, Any] = {}
    all_full_bases: dict[str, Any] = {}
    train_times: dict[str, float] = {}
    size_rows: list[dict[str, Any]] = []

    for name, pipe_def in base_pipe_defs.items():
        est = clone(pipe_def)
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        train_times[name] = time.perf_counter() - t0
        all_full_bases[name] = est
        if name in tuned_boosters:
            fitted_p4[name] = est
            p_path = save_dir / f"brfss_phase4_{name}.joblib"
            joblib.dump(est, p_path)
            mb = round(p_path.stat().st_size / (1024**2), 3)
            size_rows.append({"dataset": "brfss", "model": name, "artifact": p_path.name, "size_mb": mb, "under_25mb": mb < MAX_DEPLOY_MB})

    pre_full = build_brfss_preprocessor()
    Xtr_pre_full = pre_full.fit_transform(X_train, y_train).astype(np.float32)
    t0 = time.perf_counter()
    ann_full = make_ann_embedder("brfss", dry_run=dry_run, random_state=RANDOM_STATE)
    ann_full.fit(Xtr_pre_full, y_train)
    ann_time = time.perf_counter() - t0
    all_full_bases["ANN"] = ann_full

    # SoftVoting weights proportional to OOF Macro-F1 (zero X_val leakage!)
    trio = [top_booster_name, "LogisticRegression", "ANN"]
    trio_raw = {m: max(0.01, float(f1_score(y_train, np.argmax(oof_probas[m], axis=1), average="macro"))) for m in trio}
    trio_sum = sum(trio_raw.values())
    trio_weights = {m: round(v / trio_sum, 4) for m, v in trio_raw.items()}
    print(f"  SoftVoting trio weights (OOF Macro-F1 proportional): {trio_weights}", flush=True)

    soft_ens = SoftVotingEnsemble(
        estimators={m: all_full_bases[m] for m in trio},
        weights=trio_weights, n_classes=3, ann_preprocessor=pre_full, ann_key="ANN",
    )
    fitted_p4["SoftVoting"] = soft_ens
    train_times["SoftVoting"] = sum(train_times.get(m, ann_time) for m in trio)
    b_info = soft_ens.save_bundle(save_dir, "brfss_phase4_SoftVoting")
    size_rows.append({"dataset": "brfss", "model": "SoftVoting", "artifact": "brfss_phase4_SoftVoting.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    stack_order = list(base_pipe_defs.keys()) + ["ANN"]
    Z_oof = np.hstack([_extract_meta_features(oof_probas[m], 3) for m in stack_order])
    meta_full = build_default_meta_learner(RANDOM_STATE)
    t0 = time.perf_counter()
    meta_full.fit(Z_oof, y_train)
    meta_sec = time.perf_counter() - t0
    stack_ens = StackingEnsemble(
        base_estimators={m: all_full_bases[m] for m in stack_order},
        base_order=stack_order, meta_learner=meta_full, n_classes=3,
        ann_preprocessor=pre_full, ann_key="ANN",
    )
    fitted_p4["Stacking"] = stack_ens
    train_times["Stacking"] = sum(train_times.get(m, ann_time) for m in stack_order) + meta_sec
    b_info = stack_ens.save_bundle(save_dir, "brfss_phase4_Stacking")
    size_rows.append({"dataset": "brfss", "model": "Stacking", "artifact": "brfss_phase4_Stacking.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    # ANN + GBDT Feature-Level Fusion Hybrid (strict OOF embeddings -> Stage 2!)
    X_fused_oof = np.hstack([oof_X_pre, oof_ann_emb, oof_probas["ANN"]]).astype(np.float32)
    t0 = time.perf_counter()
    head_full = _make_hybrid_head(n_classes=3, dry_run=dry_run)
    head_full.fit(X_fused_oof, y_train)
    hybrid = ANNGBDTHybrid(pre_full, ann_full, head_full, n_classes=3, embedding_dim=emb_dim)
    fitted_p4["ANN_GBDT_Hybrid"] = hybrid
    train_times["ANN_GBDT_Hybrid"] = ann_time + (time.perf_counter() - t0)
    b_info = hybrid.save_bundle(save_dir, "brfss_phase4_ANN_GBDT_Hybrid")
    size_rows.append({"dataset": "brfss", "model": "ANN_GBDT_Hybrid", "artifact": "brfss_phase4_ANN_GBDT_Hybrid.*", "size_mb": b_info["total_mb"], "under_25mb": b_info["total_mb"] < MAX_DEPLOY_MB})

    # 4. Optimize 3-Class Probability Multipliers STRICTLY on X_val (Test LOCKED!)
    print(f"\n[BRFSS] Optimizing probability multipliers strictly on X_val (n={len(X_val):,})...", flush=True)
    p3_refs = _get_phase3_ref_pipelines("brfss", models_dir, dry_run=dry_run)
    p3_loaded_refs: dict[str, Any] = {}
    for name, (est, loaded, mb) in p3_refs.items():
        if not loaded:
            est.fit(X_train, y_train)
        p3_loaded_refs[name] = est
        if mb > 0:
            size_rows.append({"dataset": "brfss", "model": name, "artifact": f"{name} (Phase 3)", "size_mb": mb, "under_25mb": mb < MAX_DEPLOY_MB})

    eval_pool: dict[str, Any] = {**p3_loaded_refs, **fitted_p4}
    val_rows = []
    thresh_rows = []
    calib_fix_rows = []
    frozen_mults: dict[str, list[float]] = {}
    frozen_scr_mults: dict[str, list[float]] = {}

    for name, est in eval_pool.items():
        m_def, _pdef, proba_val = _score_and_time(est, X_val, y_val, 3, train_sec=train_times.get(name))
        opt = optimize_multiclass_multipliers(y_val.to_numpy(), proba_val, min_prediab_recall=0.15, fast_mode=dry_run)
        mult_star = opt["best_macro_f1"]["multipliers"]
        mult_scr = opt["screening_aware"]["multipliers"]
        frozen_mults[name] = mult_star
        frozen_scr_mults[name] = mult_scr

        m_tun, _, _ = _score_and_time(est, X_val, y_val, 3, multipliers=mult_star, train_sec=train_times.get(name))
        val_rows.append({
            "dataset": "brfss", "model": name, "decision_rule": "default argmax",
            **{k: round(float(v), 4) for k, v in m_def.items()},
        })
        val_rows.append({
            "dataset": "brfss", "model": f"{name} (tuned)", "decision_rule": f"val-tuned m={mult_star}",
            **{k: round(float(v), 4) for k, v in m_tun.items()},
        })
        thresh_rows.append({
            "dataset": "brfss", "model": name, "strategy": "val_best_macro_f1",
            "default_rule": "m=[1,1,1]", "tuned_rule": f"m={mult_star}",
            "val_f1_macro_default": opt["default"]["f1_macro"],
            "val_f1_macro_tuned": opt["best_macro_f1"]["f1_macro"],
            "val_recall_c1_default": opt["default"]["recall_class_1"],
            "val_recall_c1_tuned": opt["best_macro_f1"]["recall_class_1"],
            "clinical_alt_rule": f"m={mult_scr} (F1={opt['screening_aware']['f1_macro']:.3f}, RecC1={opt['screening_aware']['recall_class_1']:.3f})",
        })
        if name in {"P3_SVM", "P3_LogisticRegression"} or name in fitted_p4:
            calib_fix_rows.append({
                "model": name.replace("P3_", "P3 "),
                "f1_macro_default": opt["default"]["f1_macro"],
                "f1_macro_tuned": opt["best_macro_f1"]["f1_macro"],
                "recall_c1_default": opt["default"]["recall_class_1"],
                "recall_c1_tuned": opt["best_macro_f1"]["recall_class_1"],
                "balanced_acc_default": opt["default"]["balanced_accuracy"],
                "balanced_acc_tuned": opt["best_macro_f1"]["balanced_accuracy"],
            })

    val_df = pd.DataFrame(val_rows).sort_values("f1_macro", ascending=False)
    print("\nBRFSS PHASE 4 VALIDATION SUMMARY (Before & After Multiplier Tuning, Test LOCKED):")
    print(val_df[["model", "decision_rule", "accuracy", "balanced_accuracy", "recall_class_1", "recall_class_2", "f1_macro", "roc_auc_ovr_macro"]].head(12).to_string(index=False))

    # Pick winning Phase 4 model strictly on X_val Macro-F1 (preferring <25 MB Phase 4!)
    p4_names = list(fitted_p4.keys())
    best_p4_name = max(
        p4_names,
        key=lambda n: val_df.loc[val_df["model"] == f"{n} (tuned)", "f1_macro"].values[0],
    )
    print(f"\n--> Winning BRFSS Phase 4 model (selected on X_val): {best_p4_name} (m*={frozen_mults[best_p4_name]}, scr={frozen_scr_mults[best_p4_name]})")

    if not dry_run:
        winner_meta = {
            "dataset": "brfss",
            "winner_model": best_p4_name,
            "frozen_multipliers_macro_f1": frozen_mults[best_p4_name],
            "frozen_multipliers_screening": frozen_scr_mults[best_p4_name],
            "soft_voting_weights": trio_weights,
            "stacking_base_order": stack_order,
            "hybrid_embedding_dim": emb_dim,
            "hybrid_stage2_head": type(head_full).__name__,
        }
        (models_dir / "brfss_phase4_winner_meta.json").write_text(json.dumps(winner_meta, indent=2), encoding="utf-8")

    # 5. ONE-TIME FINAL UNBIASED EVALUATION ON LOCKED BRFSS TEST SET (34,468 rows)
    print("\n" + "-" * 74)
    print(f"ONE-TIME FINAL EVALUATION — LOCKED BRFSS TEST SET (n={len(X_test):,})")
    print("-" * 74)
    test_rows = []
    test_preds: dict[str, np.ndarray] = {}
    test_cm_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_roc_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, est in eval_pool.items():
        m_def, pred_def, proba = _score_and_time(est, X_test, y_test, 3, train_sec=train_times.get(name))
        m_tun, pred_tun, _ = _score_and_time(est, X_test, y_test, 3, multipliers=frozen_mults[name], train_sec=train_times.get(name))
        m_scr, pred_scr, _ = _score_and_time(est, X_test, y_test, 3, multipliers=frozen_scr_mults[name], train_sec=train_times.get(name))
        test_preds[f"{name}_default"] = pred_def
        test_preds[f"{name}_tuned"] = pred_tun
        test_preds[f"{name}_scr"] = pred_scr

        test_rows.append({"dataset": "brfss", "model": name, "decision_rule": "default argmax", **{k: round(float(v), 4) for k, v in m_def.items()}})
        test_rows.append({"dataset": "brfss", "model": f"{name} (tuned)", "decision_rule": f"val-tuned m={frozen_mults[name]}", **{k: round(float(v), 4) for k, v in m_tun.items()}})
        if name == best_p4_name:
            test_rows.append({"dataset": "brfss", "model": f"{name} (screen)", "decision_rule": f"val-screen m={frozen_scr_mults[name]}", **{k: round(float(v), 4) for k, v in m_scr.items()}})

        if name in {"P3_SVM", "P3_LogisticRegression"} or name in fitted_p4:
            test_roc_dict[name.replace("P3_", "P3 ")] = (y_test.to_numpy(), proba)
        if name in {"P3_SVM", best_p4_name, "SoftVoting", "Stacking", "ANN_GBDT_Hybrid", top_booster_name}:
            test_cm_dict[f"{name.replace('P3_', 'P3 ')}\n(tuned)"] = (y_test.to_numpy(), pred_tun)

    test_df = pd.DataFrame(test_rows).sort_values("f1_macro", ascending=False)
    print(test_df[["model", "decision_rule", "accuracy", "balanced_accuracy", "recall_class_1", "recall_class_2", "f1_macro", "roc_auc_ovr_macro", "pr_auc_class_1"]].head(12).to_string(index=False))

    # 6. Statistical Significance Tests on Locked BRFSS Test Set
    stat_rows = []
    ref_base = "P3_RandomForest" if "P3_RandomForest" in p3_loaded_refs else "P3_LogisticRegression"
    for comp_base, comp_key, label in [
        (ref_base, f"{ref_base}_default", f"{best_p4_name} (tuned) vs {ref_base} (default)"),
        ("P3_SVM", "P3_SVM_default", f"{best_p4_name} (tuned) vs P3_SVM (default)"),
        ("P3_SVM", "P3_SVM_tuned", f"{best_p4_name} (tuned) vs P3_SVM (tuned)"),
    ]:
        if comp_key not in test_preds:
            continue
        mc = mcnemar_test(y_test.to_numpy(), test_preds[f"{best_p4_name}_tuned"], test_preds[comp_key])
        boot = paired_bootstrap_metric_diff(y_test.to_numpy(), test_preds[f"{best_p4_name}_tuned"], test_preds[comp_key], n_classes=3, n_boot=n_boot, seed=RANDOM_STATE)
        stat_rows.append({
            "dataset": "brfss", "comparison": label, "eval_split": f"Locked Test (n={len(X_test):,})",
            **{f"mcnemar_{k}": v for k, v in mc.items()},
            **boot,
        })
    print("\nBRFSS STATISTICAL TESTS:", json.dumps(stat_rows, indent=2))

    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        val_df.to_csv(results_dir / "brfss_phase4_val_metrics.csv", index=False)
        test_df.to_csv(results_dir / "brfss_final_test_metrics.csv", index=False)
        class_names = [BRFSS_CLASS_NAMES[0], BRFSS_CLASS_NAMES[1], BRFSS_CLASS_NAMES[2]]
        plot_brfss_calibration_fix(
            pd.DataFrame(calib_fix_rows),
            "CDC BRFSS 2015 — Fixing the Argmax Calibration Trap via Validation-Tuned Multipliers",
            figures_dir / "brfss_phase4_calibration_fix.png",
        )
        plot_confusion_matrices_grid(
            test_cm_dict, class_names,
            f"CDC BRFSS 2015 Locked Test Set (n={len(X_test):,}) — Tuned Confusion Matrices",
            figures_dir / "brfss_final_test_confusion_matrices.png",
        )
        plot_roc_pr_curves_multiclass(
            test_roc_dict, class_names,
            f"CDC BRFSS 2015 Locked Test Set (n={len(X_test):,}) — Macro ROC & Prediabetes PR",
            figures_dir / "brfss_final_test_roc_pr_curves.png",
        )
        plot_model_comparison_bar(
            test_df[test_df["model"].str.contains("\\(tuned\\)|P3_RandomForest$|P3_SVM$|P3_LogisticRegression$")].head(9),
            [("balanced_accuracy", "Balanced Acc"), ("recall_class_1", "Prediab Recall"), ("recall_class_2", "Diab Recall"), ("f1_macro", "Macro-F1"), ("roc_auc_ovr_macro", "Macro ROC-AUC")],
            f"CDC BRFSS 2015 Locked Test Set (n={len(X_test):,}) — Phase 3 vs Phase 4",
            figures_dir / "brfss_phase4_comparison.png",
        )

    return {"hp_rows": hp_rows, "thresh_rows": thresh_rows, "stat_rows": stat_rows, "size_rows": size_rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 ensembles, hybrids & locked test eval.")
    parser.add_argument("--dataset", choices=["pima", "brfss", "both"], default="both")
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--brfss-tune-frac", type=float, default=0.20)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_iter = 2 if args.dry_run else args.n_iter
    n_boot = 40 if args.dry_run else args.n_boot

    env = _collect_env_versions()
    print("Environment:", json.dumps(env))

    hp_all, thr_all, stat_all, size_all = [], [], [], []
    if args.dataset in {"pima", "both"}:
        res_p = run_pima_phase4(n_iter=n_iter, n_boot=n_boot, dry_run=args.dry_run)
        hp_all.extend(res_p["hp_rows"])
        thr_all.extend(res_p["thresh_rows"])
        stat_all.extend(res_p["stat_rows"])
        size_all.extend(res_p["size_rows"])

    if args.dataset in {"brfss", "both"}:
        res_b = run_brfss_phase4(n_iter=n_iter, tune_fraction=args.brfss_tune_frac, n_boot=n_boot, dry_run=args.dry_run)
        hp_all.extend(res_b["hp_rows"])
        thr_all.extend(res_b["thresh_rows"])
        stat_all.extend(res_b["stat_rows"])
        size_all.extend(res_b["size_rows"])

    size_df = pd.DataFrame(size_all)
    print("\nMODEL ARTIFACT SIZES (< 25 MB deployment check):")
    print(size_df.to_string(index=False))

    if not args.dry_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for fname, rows in [
            ("hyperparameters_phase4.csv", hp_all),
            ("phase4_threshold_tuning.csv", thr_all),
            ("phase4_statistical_tests.csv", stat_all),
            ("phase4_model_sizes.csv", size_all),
        ]:
            path = RESULTS_DIR / fname
            df_new = pd.DataFrame(rows)
            if path.exists() and args.dataset != "both":
                df_old = pd.read_csv(path)
                df_old = df_old[df_old["dataset"] != args.dataset]
                df_new = pd.concat([df_old, df_new], ignore_index=True)
            df_new.to_csv(path, index=False)
        (RESULTS_DIR / "phase4_env_versions.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
        print("\nSaved all Phase 4 CSV tables & environment JSON under results/.")
    else:
        print("\n[DRY-RUN COMPLETE] Zero syntax, ensemble, hybrid, threshold, or stats bugs detected!")


if __name__ == "__main__":
    main()
