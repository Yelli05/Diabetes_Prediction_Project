"""
Phase 3 Runner: 6 Supervised Baseline Models + Standardized Hyperparameter Tuning.

Executes (for Pima and/or BRFSS):
1. Pima imputation comparison (`median` vs. `knn` vs. `iterative`) inside locked
   5-Fold Stratified CV on `X_train` (`614` rows). Locks winning imputer.
2. Pima 6 tuned baselines via `RandomizedSearchCV(n_iter=12, random_state=42)`
   inside the locked 5-Fold Stratified CV. Saves CV `mean ± std` metrics and
   out-of-fold 300-DPI figures. Keeps 154-row Test set strictly LOCKED.
3. BRFSS 6 tuned baselines via `RandomizedSearchCV(n_iter=12, random_state=42)`
   with 3-Fold Stratified CV on a stratified 20% tuning subset of `X_train`
   (~32,169 rows), then refits each winning model on 100% of `X_train`
   (`160,846` rows) and evaluates on `X_val` (`34,467` rows). Keeps the 15%
   Test set (`34,468` rows) strictly LOCKED.
4. Saves unified `results/hyperparameters_phase3.csv` + library versions JSON.

Usage:
    # Fast local smoke test (~5 seconds, tiny sample rows, zero heavy training):
    python -m src.run_phase3_baselines --dry-run

    # Full Colab runs (usually invoked from notebooks/Phase3_Baselines_Colab.ipynb):
    python -m src.run_phase3_baselines --dataset both
    python -m src.run_phase3_baselines --dataset pima
    python -m src.run_phase3_baselines --dataset brfss
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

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
from src.phase3_models import (
    MODEL_ORDER,
    get_standardized_model_specs,
    make_capped_undersampler,
)
from src.preprocessing import (
    build_brfss_preprocessor,
    build_pima_preprocessor,
    get_brfss_feature_names,
    get_pima_feature_names,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _collect_env_versions() -> dict[str, str]:
    import importlib
    import importlib.util

    pkgs = [
        "numpy",
        "pandas",
        "sklearn",
        "scipy",
        "imblearn",
        "joblib",
        "tensorflow",
        "keras",
        "matplotlib",
    ]
    out = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in pkgs:
        if importlib.util.find_spec(pkg) is not None:
            mod = importlib.import_module(pkg)
            out[pkg] = getattr(mod, "__version__", "installed")
        else:
            out[pkg] = "not_installed"
    return out


def _build_full_pipeline(
    dataset: str,
    model_name: str,
    spec: dict[str, Any],
    pima_imputer: str = "median",
    dry_run: bool = False,
) -> Pipeline:
    """Wrap preprocessing (+ optional BRFSS KNN undersampler) + classifier."""
    if dataset == "pima":
        pre = build_pima_preprocessor(
            imputer_strategy=pima_imputer, add_missing_flags=True, random_state=RANDOM_STATE
        )
        return Pipeline(steps=[("pre", pre), ("clf", clone(spec["estimator"]))])

    pre = build_brfss_preprocessor()
    if spec.get("use_brfss_knn_undersample", False) and not dry_run:
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline(
            steps=[
                ("pre", pre),
                ("resample", make_capped_undersampler(random_state=RANDOM_STATE)),
                ("clf", clone(spec["estimator"])),
            ]
        )
    return Pipeline(steps=[("pre", pre), ("clf", clone(spec["estimator"]))])


def _save_fitted_model(
    fitted_pipe: Pipeline,
    dataset: str,
    model_name: str,
    models_dir: Path,
    best_params: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> str:
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset}_baseline_{model_name}"
    if model_name == "ANN" and hasattr(fitted_pipe.named_steps["clf"], "save_keras_model"):
        keras_path = models_dir / f"{stem}.keras"
        pre_path = models_dir / f"{stem}_preprocessor.joblib"
        meta_path = models_dir / f"{stem}_meta.json"
        fitted_pipe.named_steps["clf"].save_keras_model(str(keras_path))
        joblib.dump(fitted_pipe.named_steps["pre"], pre_path)
        meta = {
            "dataset": dataset,
            "model": model_name,
            "feature_names": (
                get_pima_feature_names(True)
                if dataset == "pima"
                else get_brfss_feature_names()
            ),
            "class_names": (
                PIMA_CLASS_NAMES if dataset == "pima" else BRFSS_CLASS_NAMES
            ),
            "best_params": _jsonable(best_params),
            "class_weight_dict": _jsonable(
                getattr(fitted_pipe.named_steps["clf"], "class_weight_dict_", None)
            ),
            "epochs_trained": int(
                getattr(fitted_pipe.named_steps["clf"], "epochs_trained_", -1)
            ),
            "keras_file": keras_path.name,
            "preprocessor_file": pre_path.name,
        }
        if extra_meta:
            meta.update(_jsonable(extra_meta))
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return str(keras_path)

    model_path = models_dir / f"{stem}.joblib"
    joblib.dump(fitted_pipe, model_path)
    return str(model_path)


def _strip_clf_params(best_params: dict[str, Any]) -> dict[str, Any]:
    return {k: _jsonable(v) for k, v in best_params.items()}


def run_pima_imputation_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    results_dir: Path,
    save_outputs: bool = True,
) -> tuple[str, pd.DataFrame]:
    """
    Compare `median`, `knn`, and `iterative` imputation inside locked 5-Fold
    Stratified CV on `X_train` using 3 complementary reference models (LR, DT, RF).
    Selects the winning imputation strategy strictly by mean Macro-F1
    (tie-break: Balanced Accuracy, then PR-AUC).
    """
    print("\n" + "=" * 72)
    print("PIMA STEP 1: IMPUTATION STRATEGY COMPARISON (5-Fold CV on X_train)")
    print("=" * 72)

    ref_models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=5, random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=150,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows: list[dict[str, Any]] = []
    for strategy in ("median", "knn", "iterative"):
        for model_name, clf in ref_models.items():
            fold_metrics = []
            for tr_idx, va_idx in cv_folds:
                pipe = Pipeline(
                    steps=[
                        (
                            "pre",
                            build_pima_preprocessor(
                                imputer_strategy=strategy,
                                add_missing_flags=True,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        ("clf", clone(clf)),
                    ]
                )
                X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
                X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
                t0 = time.perf_counter()
                pipe.fit(X_tr, y_tr)
                tr_time = time.perf_counter() - t0
                t1 = time.perf_counter()
                y_proba = pipe.predict_proba(X_va)
                inf_ms = (time.perf_counter() - t1) * 1000.0
                y_pred = np.argmax(y_proba, axis=1)
                fold_metrics.append(
                    compute_classification_metrics(
                        y_va,
                        y_pred,
                        y_proba,
                        n_classes=2,
                        train_time_sec=tr_time,
                        inference_time_ms=inf_ms,
                    )
                )

            f_df = pd.DataFrame(fold_metrics)
            rows.append(
                {
                    "imputer_strategy": strategy,
                    "ref_model": model_name,
                    "f1_macro_mean": float(f_df["f1_macro"].mean()),
                    "f1_macro_std": float(f_df["f1_macro"].std(ddof=1)) if len(f_df) > 1 else 0.0,
                    "balanced_accuracy_mean": float(f_df["balanced_accuracy"].mean()),
                    "roc_auc_mean": float(f_df["roc_auc"].mean()),
                    "pr_auc_mean": float(f_df["pr_auc"].mean()),
                    "recall_class_1_mean": float(f_df["recall_class_1"].mean()),
                }
            )

    comp_df = pd.DataFrame(rows)
    agg = (
        comp_df.groupby("imputer_strategy", as_index=False)[
            ["f1_macro_mean", "balanced_accuracy_mean", "roc_auc_mean", "pr_auc_mean"]
        ]
        .mean()
        .sort_values(
            ["f1_macro_mean", "balanced_accuracy_mean", "pr_auc_mean"],
            ascending=False,
        )
    )
    winner = str(agg.iloc[0]["imputer_strategy"])
    print("\nAverage across reference models (LR, DT, RF):")
    print(agg.to_string(index=False))
    print(f"--> Selected Pima imputation strategy: '{winner}'")

    if save_outputs:
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / "pima_imputation_comparison.csv"
        comp_df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    return winner, comp_df


def run_pima_baselines(
    n_iter: int = 12,
    dry_run: bool = False,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    X_train, y_train, _X_test, _y_test, cv_folds = load_pima_split()

    if dry_run:
        # Tiny subset & 2 folds for rapid smoke test
        sub_idx, _ = train_test_split(
            np.arange(len(X_train)), train_size=90, stratify=y_train, random_state=RANDOM_STATE
        )
        X_train = X_train.iloc[sub_idx].reset_index(drop=True)
        y_train = y_train.iloc[sub_idx].reset_index(drop=True)
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)
        cv_folds = list(skf.split(X_train, y_train))
        winning_imputer = "median"
        print("\n[DRY-RUN] Pima: 90 train rows, 2 CV folds, imputer='median'")
    else:
        winning_imputer, _ = run_pima_imputation_comparison(
            X_train, y_train, cv_folds, results_dir=results_dir, save_outputs=True
        )

    print("\n" + "=" * 72)
    print(f"PIMA STEP 2: 6 TUNED SUPERVISED BASELINES (imputer={winning_imputer}, n_iter={n_iter})")
    print("=" * 72)

    specs = get_standardized_model_specs("pima", dry_run=dry_run, random_state=RANDOM_STATE)
    metric_rows: list[dict[str, Any]] = []
    hp_rows: list[dict[str, Any]] = []
    oof_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    oof_probas: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for model_name in MODEL_ORDER:
        spec = specs[model_name]
        print(f"\n[Pima | {model_name}] Running RandomizedSearchCV (n_iter={n_iter}, cv={len(cv_folds)})...", flush=True)
        base_pipe = _build_full_pipeline("pima", model_name, spec, pima_imputer=winning_imputer, dry_run=dry_run)

        t_tune = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec["param_dist"],
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv_folds,
            random_state=RANDOM_STATE,
            n_jobs=1 if model_name == "ANN" else -1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        tune_sec = time.perf_counter() - t_tune
        best_params = _strip_clf_params(search.best_params_)
        print(f"  Best CV Macro-F1: {search.best_score_:.4f} | Tune time: {tune_sec:.1f}s | Params: {best_params}", flush=True)

        # Collect locked 5-fold CV mean ± std and OOF predictions for the winning config
        fold_metrics = []
        oof_true_list, oof_pred_list, oof_prob_list = [], [], []
        for tr_idx, va_idx in cv_folds:
            est = clone(base_pipe).set_params(**search.best_params_)
            X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            tr_sec = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_proba = est.predict_proba(X_va)
            inf_ms = (time.perf_counter() - t1) * 1000.0
            y_pred = np.argmax(y_proba, axis=1)
            fold_metrics.append(
                compute_classification_metrics(
                    y_va,
                    y_pred,
                    y_proba,
                    n_classes=2,
                    train_time_sec=tr_sec,
                    inference_time_ms=inf_ms,
                )
            )
            oof_true_list.append(y_va.to_numpy())
            oof_pred_list.append(y_pred)
            oof_prob_list.append(y_proba[:, 1])

        f_df = pd.DataFrame(fold_metrics)
        summary_row: dict[str, Any] = {
            "dataset": "pima",
            "model": model_name,
            "imputer_strategy": winning_imputer,
            "evaluation_split": f"{len(cv_folds)}-fold Stratified CV on Train (test locked)",
        }
        for col in f_df.columns:
            summary_row[f"{col}_mean"] = round(float(f_df[col].mean()), 4)
            summary_row[f"{col}_std"] = round(
                float(f_df[col].std(ddof=1)) if len(f_df) > 1 else 0.0, 4
            )
        summary_row["tune_time_sec"] = round(tune_sec, 4)
        metric_rows.append(summary_row)

        oof_y = np.concatenate(oof_true_list)
        oof_preds[model_name] = (oof_y, np.concatenate(oof_pred_list))
        oof_probas[model_name] = (oof_y, np.concatenate(oof_prob_list))

        hp_rows.append(
            {
                "dataset": "pima",
                "model": model_name,
                "imbalance_strategy": spec["imbalance_strategy"],
                "imputer_strategy": winning_imputer,
                "cv_scheme": f"{len(cv_folds)}-Fold Stratified CV on Train (n={len(X_train)})",
                "tuning_subset_size": int(len(X_train)),
                "n_iter": int(n_iter),
                "search_space_json": json.dumps(_jsonable(spec["param_dist"])),
                "best_params_json": json.dumps(best_params),
                "best_cv_macro_f1": round(float(search.best_score_), 4),
                "tune_time_sec": round(tune_sec, 2),
                "notes": spec["notes"],
            }
        )

        if not dry_run:
            saved_path = _save_fitted_model(
                search.best_estimator_,
                "pima",
                model_name,
                models_dir,
                best_params,
                extra_meta={"imputer_strategy": winning_imputer},
            )
            print(f"  Saved artifact: {saved_path}", flush=True)

    metrics_df = pd.DataFrame(metric_rows).sort_values("f1_macro_mean", ascending=False)
    print("\nPIMA PHASE 3 SUMMARY (5-Fold CV Mean ± Std, Test Set LOCKED):")
    show_cols = [
        "model",
        "accuracy_mean",
        "balanced_accuracy_mean",
        "recall_class_1_mean",
        "f1_macro_mean",
        "f1_macro_std",
        "roc_auc_mean",
        "pr_auc_mean",
    ]
    print(metrics_df[show_cols].to_string(index=False))

    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(results_dir / "pima_phase3_cv_metrics.csv", index=False)
        class_names = [PIMA_CLASS_NAMES[0], PIMA_CLASS_NAMES[1]]
        plot_confusion_matrices_grid(
            oof_preds,
            class_names,
            f"Pima Indians Diabetes — Phase 3 Out-of-Fold Confusion Matrices ({winning_imputer} imputer)",
            figures_dir / "pima_phase3_oof_confusion_matrices.png",
        )
        plot_roc_pr_curves_binary(
            oof_probas,
            "Pima Indians Diabetes — Phase 3 Out-of-Fold ROC & PR Curves",
            figures_dir / "pima_phase3_roc_pr_curves.png",
        )
        plot_model_comparison_bar(
            metrics_df,
            [
                ("balanced_accuracy_mean", "Balanced Acc"),
                ("recall_class_1_mean", "Diabetes Recall"),
                ("f1_macro_mean", "Macro-F1"),
                ("roc_auc_mean", "ROC-AUC"),
                ("pr_auc_mean", "PR-AUC"),
            ],
            "Pima Indians Diabetes — Phase 3 Baseline Comparison (5-Fold CV)",
            figures_dir / "pima_phase3_comparison.png",
        )

    return metrics_df, hp_rows, winning_imputer


def run_brfss_baselines(
    n_iter: int = 12,
    tune_fraction: float = 0.20,
    dry_run: bool = False,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    X_train, y_train, X_val, y_val, _X_test, _y_test = load_brfss_split()

    if dry_run:
        tr_idx, _ = train_test_split(
            np.arange(len(X_train)), train_size=360, stratify=y_train, random_state=RANDOM_STATE
        )
        va_idx, _ = train_test_split(
            np.arange(len(X_val)), train_size=120, stratify=y_val, random_state=RANDOM_STATE
        )
        X_train = X_train.iloc[tr_idx].reset_index(drop=True)
        y_train = y_train.iloc[tr_idx].reset_index(drop=True)
        X_val = X_val.iloc[va_idx].reset_index(drop=True)
        y_val = y_val.iloc[va_idx].reset_index(drop=True)
        X_tune, y_tune = X_train.copy(), y_train.copy()
        n_cv_folds = 2
        print("\n[DRY-RUN] BRFSS: 360 train rows, 120 val rows, 2 CV folds")
    else:
        X_tune, _X_rest, y_tune, _y_rest = train_test_split(
            X_train,
            y_train,
            train_size=tune_fraction,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )
        X_tune = X_tune.reset_index(drop=True)
        y_tune = y_tune.reset_index(drop=True)
        n_cv_folds = 3

    print("\n" + "=" * 72)
    print(
        f"BRFSS STEP: 6 TUNED SUPERVISED BASELINES "
        f"(Tune subset={len(X_tune):,}, cv={n_cv_folds}, n_iter={n_iter}, "
        f"Refit={len(X_train):,}, Eval=Val {len(X_val):,}, Test LOCKED)"
    )
    print("=" * 72)

    tune_cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=RANDOM_STATE)
    specs = get_standardized_model_specs("brfss", dry_run=dry_run, random_state=RANDOM_STATE)

    metric_rows: list[dict[str, Any]] = []
    hp_rows: list[dict[str, Any]] = []
    val_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    val_probas: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for model_name in MODEL_ORDER:
        spec = specs[model_name]
        print(
            f"\n[BRFSS | {model_name}] Tuning on {len(X_tune):,} rows "
            f"(n_iter={n_iter}, cv={n_cv_folds})...",
            flush=True,
        )
        base_pipe = _build_full_pipeline("brfss", model_name, spec, dry_run=dry_run)

        t_tune = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec["param_dist"],
            n_iter=n_iter,
            scoring="f1_macro",
            cv=tune_cv,
            random_state=RANDOM_STATE,
            n_jobs=1 if model_name in {"ANN", "KNN"} else -1,
            refit=False,  # Refit manually on 100% of X_train below
            error_score="raise",
        )
        search.fit(X_tune, y_tune)
        tune_sec = time.perf_counter() - t_tune
        best_params = _strip_clf_params(search.best_params_)
        print(
            f"  Best Tuning CV Macro-F1: {search.best_score_:.4f} | "
            f"Tune time: {tune_sec:.1f}s | Params: {best_params}",
            flush=True,
        )

        # Refit winning hyperparameters on 100% of X_train
        final_pipe = clone(base_pipe).set_params(**search.best_params_)
        print(f"  Refitting on 100% X_train ({len(X_train):,} rows)...", flush=True)
        t0 = time.perf_counter()
        final_pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_val_proba = final_pipe.predict_proba(X_val)
        inf_ms = (time.perf_counter() - t1) * 1000.0
        y_val_pred = np.argmax(y_val_proba, axis=1)

        m = compute_classification_metrics(
            y_val,
            y_val_pred,
            y_val_proba,
            n_classes=3,
            train_time_sec=train_sec,
            inference_time_ms=inf_ms,
        )
        row = {
            "dataset": "brfss",
            "model": model_name,
            "imbalance_strategy": spec["imbalance_strategy"],
            "evaluation_split": f"Validation (n={len(X_val):,}, Test LOCKED)",
            "tuning_cv_macro_f1": round(float(search.best_score_), 4),
            "tune_time_sec": round(tune_sec, 4),
        }
        row.update({k: round(float(v), 4) for k, v in m.items()})
        metric_rows.append(row)

        val_preds[model_name] = (y_val.to_numpy(), y_val_pred)
        val_probas[model_name] = (y_val.to_numpy(), y_val_proba)

        hp_rows.append(
            {
                "dataset": "brfss",
                "model": model_name,
                "imbalance_strategy": spec["imbalance_strategy"],
                "imputer_strategy": "median/most_frequent (no-op safety)",
                "cv_scheme": f"{n_cv_folds}-Fold Stratified CV on {int(tune_fraction*100)}% Train subset (n={len(X_tune):,})",
                "tuning_subset_size": int(len(X_tune)),
                "n_iter": int(n_iter),
                "search_space_json": json.dumps(_jsonable(spec["param_dist"])),
                "best_params_json": json.dumps(best_params),
                "best_cv_macro_f1": round(float(search.best_score_), 4),
                "tune_time_sec": round(tune_sec, 2),
                "notes": spec["notes"],
            }
        )

        print(
            f"  Val -> Acc={m['accuracy']:.4f} | BalAcc={m['balanced_accuracy']:.4f} | "
            f"Macro-F1={m['f1_macro']:.4f} | Rec_C1(Prediab)={m['recall_class_1']:.4f} | "
            f"Rec_C2(Diab)={m['recall_class_2']:.4f} | ROC-AUC={m['roc_auc_ovr_macro']:.4f}",
            flush=True,
        )

        if not dry_run:
            saved_path = _save_fitted_model(
                final_pipe,
                "brfss",
                model_name,
                models_dir,
                best_params,
                extra_meta={"imbalance_strategy": spec["imbalance_strategy"]},
            )
            print(f"  Saved artifact: {saved_path}", flush=True)

    metrics_df = pd.DataFrame(metric_rows).sort_values("f1_macro", ascending=False)
    print("\nBRFSS PHASE 3 SUMMARY (Validation Set, Test Set LOCKED):")
    show_cols = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "recall_class_1",
        "recall_class_2",
        "f1_macro",
        "f1_weighted",
        "roc_auc_ovr_macro",
        "pr_auc_macro",
        "train_time_sec",
    ]
    print(metrics_df[show_cols].to_string(index=False))

    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(results_dir / "brfss_phase3_val_metrics.csv", index=False)
        class_names = [BRFSS_CLASS_NAMES[0], BRFSS_CLASS_NAMES[1], BRFSS_CLASS_NAMES[2]]
        plot_confusion_matrices_grid(
            val_preds,
            class_names,
            "CDC BRFSS 2015 — Phase 3 Validation Confusion Matrices (3-Class)",
            figures_dir / "brfss_phase3_confusion_matrices.png",
        )
        plot_roc_pr_curves_multiclass(
            val_probas,
            class_names,
            "CDC BRFSS 2015 — Phase 3 Macro-OVR ROC & Prediabetes PR Curves",
            figures_dir / "brfss_phase3_roc_pr_curves.png",
        )
        plot_model_comparison_bar(
            metrics_df,
            [
                ("balanced_accuracy", "Balanced Acc"),
                ("recall_class_1", "Prediabetes Recall"),
                ("recall_class_2", "Diabetes Recall"),
                ("f1_macro", "Macro-F1"),
                ("roc_auc_ovr_macro", "Macro ROC-AUC"),
            ],
            "CDC BRFSS 2015 — Phase 3 Baseline Comparison (Validation Set)",
            figures_dir / "brfss_phase3_comparison.png",
        )

    return metrics_df, hp_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 supervised baselines.")
    parser.add_argument(
        "--dataset",
        choices=["pima", "brfss", "both"],
        default="both",
        help="Which dataset(s) to train.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=12,
        help="Number of RandomizedSearchCV parameter samples (default: 12).",
    )
    parser.add_argument(
        "--brfss-tune-frac",
        type=float,
        default=0.20,
        help="Stratified fraction of BRFSS X_train used for RandomizedSearchCV (default: 0.20).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast local smoke test on tiny sample rows (no heavy training, no overwriting outputs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_iter = 2 if args.dry_run else args.n_iter

    env_versions = _collect_env_versions()
    print("Environment:", json.dumps(env_versions))

    all_hp_rows: list[dict[str, Any]] = []

    if args.dataset in {"pima", "both"}:
        _pima_df, pima_hp, _win_imp = run_pima_baselines(
            n_iter=n_iter, dry_run=args.dry_run
        )
        all_hp_rows.extend(pima_hp)

    if args.dataset in {"brfss", "both"}:
        _brfss_df, brfss_hp = run_brfss_baselines(
            n_iter=n_iter,
            tune_fraction=args.brfss_tune_frac,
            dry_run=args.dry_run,
        )
        all_hp_rows.extend(brfss_hp)

    if not args.dry_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        hp_path = RESULTS_DIR / "hyperparameters_phase3.csv"
        hp_df_new = pd.DataFrame(all_hp_rows)
        # Preserve rows from the other dataset if running one dataset at a time
        if hp_path.exists() and args.dataset != "both":
            hp_prev = pd.read_csv(hp_path)
            hp_prev = hp_prev[hp_prev["dataset"] != args.dataset]
            hp_df_new = pd.concat([hp_prev, hp_df_new], ignore_index=True)
        hp_df_new.to_csv(hp_path, index=False)
        env_path = RESULTS_DIR / "phase3_env_versions.json"
        env_path.write_text(json.dumps(env_versions, indent=2), encoding="utf-8")
        print(f"\nSaved unified hyperparameters table: {hp_path}")
        print(f"Saved environment versions: {env_path}")
    else:
        print("\n[DRY-RUN COMPLETE] Zero syntax, pipeline, metric, or shape bugs detected!")


if __name__ == "__main__":
    main()
