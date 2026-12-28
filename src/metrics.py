"""
Mandatory publication-grade evaluation metrics and 300-DPI plotting helpers.

Supports both:
- Binary classification (Pima: 0 = No Diabetes, 1 = Diabetes)
- 3-class classification (BRFSS: 0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes)
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

# Colorblind-friendly Okabe-Ito palette for publication figures
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#000000",  # black
]


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    y_proba: np.ndarray | None,
    n_classes: int,
    class_labels: Mapping[int, str] | None = None,
    train_time_sec: float | None = None,
    inference_time_ms: float | None = None,
) -> dict[str, float]:
    """
    Compute all mandatory research-paper metrics for binary or multiclass tasks.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(n_classes))

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
    }

    prec_cls = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    rec_cls = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    f1_cls = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    for c in labels:
        metrics[f"precision_class_{c}"] = float(prec_cls[c])
        metrics[f"recall_class_{c}"] = float(rec_cls[c])
        metrics[f"f1_class_{c}"] = float(f1_cls[c])

    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=float)
        if n_classes == 2:
            pos_proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, pos_proba))
            except ValueError:
                metrics["roc_auc"] = float("nan")
            try:
                metrics["pr_auc"] = float(average_precision_score(y_true, pos_proba))
            except ValueError:
                metrics["pr_auc"] = float("nan")
        else:
            y_bin = label_binarize(y_true, classes=labels)
            try:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
                )
                metrics["roc_auc_ovr_weighted"] = float(
                    roc_auc_score(y_bin, y_proba, average="weighted", multi_class="ovr")
                )
            except ValueError:
                metrics["roc_auc_ovr_macro"] = float("nan")
                metrics["roc_auc_ovr_weighted"] = float("nan")

            per_class_ap = []
            for c in labels:
                try:
                    ap_c = float(average_precision_score(y_bin[:, c], y_proba[:, c]))
                except ValueError:
                    ap_c = float("nan")
                metrics[f"pr_auc_class_{c}"] = ap_c
                per_class_ap.append(ap_c)
            metrics["pr_auc_macro"] = float(np.nanmean(per_class_ap))
            class_weights = np.bincount(y_true, minlength=n_classes) / max(len(y_true), 1)
            metrics["pr_auc_weighted"] = float(
                np.nansum(np.asarray(per_class_ap) * class_weights)
            )

    if train_time_sec is not None:
        metrics["train_time_sec"] = round(float(train_time_sec), 4)
    if inference_time_ms is not None:
        metrics["inference_time_ms"] = round(float(inference_time_ms), 4)
        metrics["inference_ms_per_1k"] = round(
            float(inference_time_ms) * 1000.0 / max(len(y_true), 1), 4
        )

    return metrics


def _ensure_matplotlib():
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )
    return plt


def plot_confusion_matrices_grid(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    class_names: list[str],
    title: str,
    save_path: Path,
) -> Path:
    """
    Save a 300-DPI grid of confusion matrices showing raw counts and row-normalized %.
    `results`: `{model_name: (y_true, y_pred)}`.
    """
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_models = len(results)
    ncols = min(3, n_models)
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    labels = list(range(len(class_names)))

    for ax, (model_name, (y_true, y_pred)) in zip(axes, results.items()):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(model_name, fontweight="bold")
        ax.set_xticks(labels)
        ax.set_yticks(labels)
        ax.set_xticklabels(class_names, rotation=20, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val_pct = 100.0 * cm_pct[i, j]
                color = "white" if cm_pct[i, j] > 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({val_pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8.5,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[n_models:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_roc_pr_curves_binary(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    save_path: Path,
) -> Path:
    """
    Save side-by-side 300-DPI ROC and Precision-Recall curves for binary tasks (Pima).
    `results`: `{model_name: (y_true, y_proba_pos)}`.
    """
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for idx, (model_name, (y_true, y_score)) in enumerate(results.items()):
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax_roc.plot(fpr, tpr, color=color, lw=1.8, label=f"{model_name} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap_val = average_precision_score(y_true, y_score)
        ax_pr.plot(rec, prec, color=color, lw=1.8, label=f"{model_name} (AP={ap_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve")
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right")

    pos_rate = float(np.mean(next(iter(results.values()))[0]))
    ax_pr.axhline(pos_rate, color="k", linestyle="--", lw=1.0, alpha=0.6, label=f"Baseline ({pos_rate:.2f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="lower left")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_roc_pr_curves_multiclass(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    class_names: list[str],
    title: str,
    save_path: Path,
) -> Path:
    """
    Save 300-DPI Macro-OVR ROC curves and Class-1 (Prediabetes) PR curves for BRFSS.
    `results`: `{model_name: (y_true, y_proba_matrix)}`.
    """
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fpr_grid = np.linspace(0.0, 1.0, 200)

    for idx, (model_name, (y_true, y_proba)) in enumerate(results.items()):
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        y_bin = label_binarize(y_true, classes=labels)

        # Macro-averaged One-vs-Rest ROC curve
        tprs = []
        for c in labels:
            fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_proba[:, c])
            tprs.append(np.interp(fpr_grid, fpr_c, tpr_c))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        macro_auc = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
        ax_roc.plot(fpr_grid, mean_tpr, color=color, lw=1.8, label=f"{model_name} (Macro={macro_auc:.3f})")

        # Class 1 (Prediabetes) Precision-Recall curve — critical minority class
        prec1, rec1, _ = precision_recall_curve(y_bin[:, 1], y_proba[:, 1])
        ap1 = average_precision_score(y_bin[:, 1], y_proba[:, 1])
        ax_pr.plot(rec1, prec1, color=color, lw=1.8, label=f"{model_name} (AP={ap1:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("Macro True Positive Rate")
    ax_roc.set_title("Macro One-vs-Rest ROC Curve")
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right")

    y0 = next(iter(results.values()))[0]
    prevalence_c1 = float(np.mean(y0 == 1))
    ax_pr.axhline(prevalence_c1, color="k", linestyle="--", lw=1.0, alpha=0.6, label=f"Class 1 prev ({prevalence_c1:.3f})")
    ax_pr.set_xlabel("Recall (Prediabetes — Class 1)")
    ax_pr.set_ylabel("Precision (Prediabetes — Class 1)")
    ax_pr.set_title("Precision-Recall Curve: Prediabetes (Class 1)")
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="upper right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_model_comparison_bar(
    metrics_df: pd.DataFrame,
    metric_cols: list[tuple[str, str]],
    title: str,
    save_path: Path,
) -> Path:
    """
    Save grouped 300-DPI bar chart comparing baseline models across key metrics.
    `metric_cols`: list of `(column_name, display_label)`.
    """
    plt = _ensure_matplotlib()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    models = metrics_df["model"].tolist()
    x = np.arange(len(models))
    n_metrics = len(metric_cols)
    width = 0.8 / max(n_metrics, 1)

    fig, ax = plt.subplots(figsize=(max(8.5, 1.5 * len(models)), 4.9))
    for i, (col, label) in enumerate(metric_cols):
        vals = metrics_df[col].to_numpy(dtype=float)
        offset = (i - (n_metrics - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, color=OKABE_ITO[i % len(OKABE_ITO)], label=label)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=min(4, n_metrics), loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path
