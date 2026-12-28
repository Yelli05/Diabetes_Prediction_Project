"""
Phase 3 Supervised Baseline Models & Standardized Hyperparameter Search Spaces.

Models (6 total on BOTH datasets):
1. Logistic Regression
2. SVM (`SVC(kernel='rbf', probability=True)` on Pima; scalable
   `CalibratedClassifierCV(LinearSVC)` on 160k-row BRFSS)
3. K-Nearest Neighbors (`KNeighborsClassifier`; BRFSS wraps inside-fold
   `RandomUnderSampler` via `imblearn.pipeline.Pipeline` to avoid 41:1 Class-1
   washout and keep inference fast)
4. Decision Tree
5. Random Forest
6. Artificial Neural Network (self-contained sklearn-compatible Keras MLP with
   Dropout, Adam, EarlyStopping, and explicit `compute_class_weight` dict)

Every hyperparameter search uses `RandomizedSearchCV(n_iter=12, random_state=42)`
with standardized search spaces across both datasets for uniform methodology.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

from src.config import RANDOM_STATE

MODEL_ORDER: list[str] = [
    "LogisticRegression",
    "SVM",
    "KNN",
    "DecisionTree",
    "RandomForest",
    "ANN",
]


def _set_tf_seed(seed: int) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


class KerasMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Lightweight sklearn-compatible Keras/TensorFlow MLP wrapper.
    Avoids fragile `scikeras` version conflicts on Google Colab while supporting
    `RandomizedSearchCV`, explicit `compute_class_weight` dict, Dropout, Adam,
    and EarlyStopping with a stratified internal validation split.
    """

    def __init__(
        self,
        hidden_units: int = 64,
        n_layers: int = 2,
        dropout_rate: float = 0.25,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        epochs: int = 60,
        patience: int = 8,
        val_fraction: float = 0.15,
        class_weight_mode: str | None = "balanced",
        random_state: int = RANDOM_STATE,
        verbose: int = 0,
    ) -> None:
        self.hidden_units = hidden_units
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.class_weight_mode = class_weight_mode
        self.random_state = random_state
        self.verbose = verbose

    def _build_network(self, n_features: int, n_classes: int):
        import tensorflow as tf

        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(n_features,)))
        for layer_idx in range(self.n_layers):
            units = max(16, int(self.hidden_units // (2**layer_idx)))
            model.add(tf.keras.layers.Dense(units, activation="relu"))
            if self.dropout_rate > 0:
                model.add(tf.keras.layers.Dropout(self.dropout_rate))

        if n_classes == 2:
            model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
            loss = "binary_crossentropy"
        else:
            model.add(tf.keras.layers.Dense(n_classes, activation="softmax"))
            loss = "sparse_categorical_crossentropy"

        optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
        return model

    def fit(self, X, y):
        import tensorflow as tf

        _set_tf_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)

        self.classes_ = np.unique(y_arr)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X_arr.shape[1]

        # Explicit class weight dictionary passed straight to model.fit()
        self.class_weight_dict_: dict[int, float] | None = None
        if self.class_weight_mode == "balanced":
            weights = compute_class_weight(
                class_weight="balanced", classes=self.classes_, y=y_arr
            )
            self.class_weight_dict_ = {
                int(cls): float(w) for cls, w in zip(self.classes_, weights)
            }

        # Stratified internal validation split so rare Class 1 stays represented
        # during EarlyStopping monitoring.
        stratify_arr = y_arr
        try:
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_arr,
                y_arr,
                test_size=self.val_fraction,
                stratify=stratify_arr,
                random_state=self.random_state,
            )
            val_data = (X_es, y_es)
        except ValueError:
            X_tr, y_tr = X_arr, y_arr
            val_data = None

        tf.keras.backend.clear_session()
        self.model_ = self._build_network(self.n_features_in_, self.n_classes_)

        callbacks = []
        if val_data is not None:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )

        fit_kwargs: dict[str, Any] = {
            "x": X_tr,
            "y": y_tr,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "callbacks": callbacks,
            "verbose": self.verbose,
        }
        if val_data is not None:
            fit_kwargs["validation_data"] = val_data
        if self.class_weight_dict_ is not None:
            fit_kwargs["class_weight"] = self.class_weight_dict_

        self.history_ = self.model_.fit(**fit_kwargs)
        self.epochs_trained_ = len(self.history_.history.get("loss", []))
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        raw = self.model_.predict(X_arr, verbose=0)
        if self.n_classes_ == 2:
            p1 = raw.reshape(-1)
            return np.column_stack([1.0 - p1, p1])
        return raw

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def save_keras_model(self, path: str) -> None:
        self.model_.save(path)


class NumpyFallbackMLP(BaseEstimator, ClassifierMixin):
    """
    ONLY used for fast `--dry-run` local smoke tests when TensorFlow is not
    installed on the user's basic laptop. Never used for actual Colab runs.
    """

    def __init__(
        self,
        hidden_units: int = 64,
        n_layers: int = 2,
        dropout_rate: float = 0.25,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        epochs: int = 5,
        patience: int = 3,
        class_weight_mode: str | None = "balanced",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_units = hidden_units
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.class_weight_mode = class_weight_mode
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier

        hidden = tuple(max(8, self.hidden_units // (2**i)) for i in range(self.n_layers))
        self._mlp = MLPClassifier(
            hidden_layer_sizes=hidden,
            learning_rate_init=self.learning_rate,
            max_iter=max(20, self.epochs * 5),
            random_state=self.random_state,
        )
        self._mlp.fit(X, y)
        self.classes_ = self._mlp.classes_
        self.n_classes_ = len(self.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self._mlp.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self._mlp.predict(X)


def get_ann_estimator(
    dataset: str,
    dry_run: bool = False,
    random_state: int = RANDOM_STATE,
):
    """Return `KerasMLPClassifier` (falls back to `NumpyFallbackMLP` only in dry-run)."""
    batch_size = 32 if dataset == "pima" else 512
    epochs = 2 if dry_run else (80 if dataset == "pima" else 40)
    patience = 2 if dry_run else (10 if dataset == "pima" else 6)

    if dry_run:
        try:
            import tensorflow as tf  # noqa: F401
        except ImportError:
            warnings.warn(
                "TensorFlow not installed locally; using NumpyFallbackMLP for --dry-run ONLY."
            )
            return NumpyFallbackMLP(
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                class_weight_mode="balanced",
                random_state=random_state,
            )

    return KerasMLPClassifier(
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        class_weight_mode="balanced",
        random_state=random_state,
        verbose=0,
    )


def get_standardized_model_specs(
    dataset: str,
    dry_run: bool = False,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, Any]]:
    """
    Return the 6 supervised baseline specs with standardized hyperparameter
    search spaces across BOTH datasets (`dataset` in `{"pima", "brfss"}`).

    All keys in `param_dist` are prefixed with `clf__` so every estimator sits
    cleanly inside a leak-free `Pipeline([("pre", preprocessor), ..., ("clf", clf)])`.
    """
    if dataset not in {"pima", "brfss"}:
        raise ValueError(f"Unknown dataset={dataset!r}; expected 'pima' or 'brfss'.")

    is_brfss = dataset == "brfss"

    # SVM: exact RBF SVC on small Pima; scalable calibrated LinearSVC on 160k BRFSS
    if is_brfss:
        svm_est = CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                random_state=random_state,
                dual="auto",
                max_iter=3000,
            ),
            cv=3,
            method="sigmoid",
        )
        svm_params = {
            "clf__estimator__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
            "clf__estimator__tol": [1e-4, 1e-3, 1e-2],
        }
        svm_imbalance = "class_weight='balanced' (calibrated LinearSVC)"
        svm_note = "Scalable LinearSVC + sigmoid CalibratedClassifierCV (cv=3)"
    else:
        svm_est = SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        )
        svm_params = {
            "clf__C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            "clf__gamma": ["scale", "auto", 0.01, 0.05, 0.1],
        }
        svm_imbalance = "class_weight='balanced'"
        svm_note = "Exact RBF SVC(probability=True)"

    # KNN: BRFSS adds inside-fold RandomUnderSampler to prevent 41:1 Class-1 washout
    # and keep 34k-row inference fast. Pima uses standard KNN directly.
    knn_est = KNeighborsClassifier(n_jobs=-1)
    knn_params = {
        "clf__n_neighbors": [5, 7, 11, 15, 21, 31],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],  # Manhattan vs. Euclidean
    }
    knn_imbalance = (
        "Inside-fold RandomUnderSampler (cap Class 0 & 2 at 3x Class 1) + distance weights"
        if is_brfss
        else "None (Pima 65/35 ratio mild; distance weighting tested)"
    )

    ann_batch_choices = [16, 32, 64] if not is_brfss else [256, 512, 1024]

    return {
        "LogisticRegression": {
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=random_state,
                solver="lbfgs",
            ),
            "param_dist": {
                "clf__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "clf__tol": [1e-4, 1e-3],
            },
            "imbalance_strategy": "class_weight='balanced'",
            "use_brfss_knn_undersample": False,
            "notes": "L2-regularized multinomial/binary LR",
        },
        "SVM": {
            "estimator": svm_est,
            "param_dist": svm_params,
            "imbalance_strategy": svm_imbalance,
            "use_brfss_knn_undersample": False,
            "notes": svm_note,
        },
        "KNN": {
            "estimator": knn_est,
            "param_dist": knn_params,
            "imbalance_strategy": knn_imbalance,
            "use_brfss_knn_undersample": is_brfss,
            "notes": "Standard KNN" if not is_brfss else "Imblearn Pipeline w/ RandomUnderSampler",
        },
        "DecisionTree": {
            "estimator": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=random_state,
            ),
            "param_dist": {
                "clf__max_depth": [3, 5, 7, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 5, 10, 20],
                "clf__criterion": ["gini", "entropy"],
            },
            "imbalance_strategy": "class_weight='balanced'",
            "use_brfss_knn_undersample": False,
            "notes": "CART decision tree",
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "param_dist": {
                "clf__n_estimators": [100, 200, 300] if not dry_run else [20, 40],
                "clf__max_depth": [6, 10, 15, 20, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 5, 10],
                "clf__max_features": ["sqrt", "log2"],
            },
            "imbalance_strategy": "class_weight='balanced'",
            "use_brfss_knn_undersample": False,
            "notes": "Bagged random forest ensemble",
        },
        "ANN": {
            "estimator": get_ann_estimator(
                dataset=dataset, dry_run=dry_run, random_state=random_state
            ),
            "param_dist": {
                "clf__hidden_units": [32, 64, 128],
                "clf__n_layers": [1, 2, 3],
                "clf__dropout_rate": [0.1, 0.25, 0.4],
                "clf__learning_rate": [5e-4, 1e-3, 3e-3],
                "clf__batch_size": ann_batch_choices,
            },
            "imbalance_strategy": "compute_class_weight('balanced') dict passed to Keras .fit()",
            "use_brfss_knn_undersample": False,
            "notes": "Keras MLP + Dropout + Adam + EarlyStopping (stratified val split)",
        },
    }


def capped_ratio_sampling_strategy(y: np.ndarray, ratio_to_minority: int = 3) -> dict[int, int]:
    """
    Top-level picklable callable for `imblearn.under_sampling.RandomUnderSampler`.
    Caps majority classes dynamically on EACH training fold at
    `ratio_to_minority * count(minority_class)` while preserving 100% of rare
    Class 1 (Prediabetes). Works identically on CV subsets and full X_train.
    """
    counts = {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
    minority_n = min(counts.values())
    cap = ratio_to_minority * minority_n
    return {c: min(n, cap) for c, n in counts.items()}


def make_capped_undersampler(random_state: int = RANDOM_STATE):
    """Create a leak-free fold-aware `RandomUnderSampler` for BRFSS KNN."""
    from imblearn.under_sampling import RandomUnderSampler

    return RandomUnderSampler(
        sampling_strategy=capped_ratio_sampling_strategy,
        random_state=random_state,
    )
