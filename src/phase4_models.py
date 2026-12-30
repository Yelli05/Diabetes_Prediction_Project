"""
Phase 4 Ensembles, Custom ANN+GBDT Hybrid, and Lightweight Deployment Wrappers.

All wrappers are top-level, picklable classes accepting raw DataFrames OR
2D NumPy arrays and exposing clean `.predict_proba(X)` and `.predict(X)` methods
for seamless Phase 5 XAI (SHAP, LIME, Anchors, CEM) and Phase 6 Streamlit use.

Models built in Phase 4 (both datasets):
1. XGBoost (`XGBClassifier`, balanced `sample_weight`)
2. LightGBM (`LGBMClassifier`, `class_weight='balanced'`)
3. HistGradientBoosting (`HistGradientBoostingClassifier`, `class_weight='balanced'`)
4. SoftVotingEnsemble (weighted blend: GBDT + Linear + Keras ANN)
5. StackingEnsemble (OOF meta-learner LR combining GBDT + Linear/SVM + ANN)
6. ANNGBDTHybrid (feature-level fusion: Stage-1 OOF Keras MLP penultimate
   embeddings + probabilities concatenated with preprocessed features -> Stage-2 LightGBM)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from src.config import RANDOM_STATE


def _set_tf_seed(seed: int) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _select_device(n_rows: int) -> str:
    """Route tiny datasets (<5k rows like Pima) to CPU to avoid GPU launch slowdown."""
    import tensorflow as tf

    if n_rows < 5000 or not tf.config.list_physical_devices("GPU"):
        return "/CPU:0"
    return "/GPU:0"


class FastKerasEmbedder(BaseEstimator, ClassifierMixin):
    """
    Fast, self-contained Keras MLP supporting both `.predict_proba(X)` AND
    penultimate hidden-layer embedding extraction `.transform_embedding(X)`.
    Used by Phase 4 SoftVoting, Stacking, and the ANN+GBDT feature-fusion hybrid.
    """

    def __init__(
        self,
        hidden_units: int = 128,
        embedding_dim: int = 32,
        n_layers: int = 2,
        dropout_rate: float = 0.25,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 50,
        patience: int = 8,
        val_fraction: float = 0.15,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_units = hidden_units
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _build_functional(self, n_features: int, n_classes: int):
        import tensorflow as tf

        inputs = tf.keras.Input(shape=(n_features,), name="input_features")
        x = inputs
        for idx in range(max(1, self.n_layers - 1)):
            units = max(self.embedding_dim, int(self.hidden_units // (2**idx)))
            x = tf.keras.layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
            if self.dropout_rate > 0:
                x = tf.keras.layers.Dropout(self.dropout_rate, name=f"drop_{idx}")(x)

        embedding = tf.keras.layers.Dense(
            self.embedding_dim, activation="relu", name="embedding_layer"
        )(x)
        x_head = (
            tf.keras.layers.Dropout(self.dropout_rate, name="drop_emb")(embedding)
            if self.dropout_rate > 0
            else embedding
        )
        if n_classes == 2:
            outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x_head)
            loss = "binary_crossentropy"
        else:
            outputs = tf.keras.layers.Dense(
                n_classes, activation="softmax", name="output"
            )(x_head)
            loss = "sparse_categorical_crossentropy"

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ann_embedder")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=loss,
            metrics=["accuracy"],
        )
        emb_model = tf.keras.Model(inputs=inputs, outputs=embedding, name="emb_extractor")
        return model, emb_model

    def fit(self, X, y):
        import tensorflow as tf

        _set_tf_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X_arr.shape[1]
        self.device_ = _select_device(X_arr.shape[0])

        weights = compute_class_weight("balanced", classes=self.classes_, y=y_arr)
        self.class_weight_dict_ = {int(c): float(w) for c, w in zip(self.classes_, weights)}

        try:
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_arr,
                y_arr,
                test_size=self.val_fraction,
                stratify=y_arr,
                random_state=self.random_state,
            )
            val_data = (X_es, y_es)
        except ValueError:
            X_tr, y_tr = X_arr, y_arr
            val_data = None

        tf.keras.backend.clear_session()
        with tf.device(self.device_):
            self.model_, self.emb_model_ = self._build_functional(
                self.n_features_in_, self.n_classes_
            )
            callbacks = []
            if val_data is not None:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=self.patience,
                        restore_best_weights=True,
                    )
                )
            kwargs: dict[str, Any] = {
                "x": X_tr,
                "y": y_tr,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "callbacks": callbacks,
                "class_weight": self.class_weight_dict_,
                "verbose": 0,
            }
            if val_data is not None:
                kwargs["validation_data"] = val_data
            hist = self.model_.fit(**kwargs)
        self.epochs_trained_ = len(hist.history.get("loss", []))
        return self

    def _forward_chunked(self, keras_model, X) -> np.ndarray:
        import tensorflow as tf

        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        device = getattr(self, "device_", "/CPU:0")
        chunks = []
        with tf.device(device):
            for start in range(0, len(X_arr), 8192):
                batch = X_arr[start : start + 8192]
                chunks.append(keras_model(batch, training=False).numpy())
        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

    def predict_proba(self, X) -> np.ndarray:
        raw = self._forward_chunked(self.model_, X)
        if self.n_classes_ == 2:
            p1 = raw.reshape(-1)
            return np.column_stack([1.0 - p1, p1])
        return raw

    def transform_embedding(self, X) -> np.ndarray:
        return self._forward_chunked(self.emb_model_, X)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def save_keras(self, path: str | Path) -> None:
        self.model_.save(str(path))

    @classmethod
    def load_keras(cls, path: str | Path, n_classes: int, embedding_dim: int) -> "FastKerasEmbedder":
        import tensorflow as tf

        obj = cls(embedding_dim=embedding_dim)
        obj.model_ = tf.keras.models.load_model(str(path))
        emb_layer = obj.model_.get_layer("embedding_layer")
        obj.emb_model_ = tf.keras.Model(
            inputs=obj.model_.input, outputs=emb_layer.output, name="emb_extractor"
        )
        obj.classes_ = np.arange(n_classes, dtype=int)
        obj.n_classes_ = n_classes
        obj.device_ = "/CPU:0"
        return obj


class NumpyFallbackEmbedder(BaseEstimator, ClassifierMixin):
    """
    Lightweight sklearn MLP fallback used ONLY when TensorFlow is absent during
    local `--dry-run` smoke testing. Never used on Google Colab.
    """

    def __init__(
        self,
        hidden_units: int = 32,
        embedding_dim: int = 16,
        n_layers: int = 2,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_units = hidden_units
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        self.n_classes_ = len(self.classes_)
        self._mlp = MLPClassifier(
            hidden_layer_sizes=(self.embedding_dim,),
            max_iter=40,
            random_state=self.random_state,
        )
        self._mlp.fit(X_arr, y_arr)
        return self

    def transform_embedding(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        hidden = X_arr @ self._mlp.coefs_[0] + self._mlp.intercepts_[0]
        return np.maximum(hidden, 0.0).astype(np.float32)

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        return self._mlp.predict_proba(X_arr)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def make_ann_embedder(
    dataset: str,
    dry_run: bool = False,
    random_state: int = RANDOM_STATE,
    use_phase3_best: bool = True,
):
    """Instantiate `FastKerasEmbedder` (falls back only in local dry-run without TF)."""
    if dry_run:
        try:
            import tensorflow as tf  # noqa: F401
        except ImportError:
            return NumpyFallbackEmbedder(
                hidden_units=32, embedding_dim=16, n_layers=2, random_state=random_state
            )

    if dataset == "pima":
        return FastKerasEmbedder(
            hidden_units=128 if use_phase3_best else 64,
            embedding_dim=16,
            n_layers=2,
            dropout_rate=0.25,
            learning_rate=5e-4,
            batch_size=32,
            epochs=4 if dry_run else 60,
            patience=2 if dry_run else 8,
            random_state=random_state,
        )
    return FastKerasEmbedder(
        hidden_units=128 if use_phase3_best else 64,
        embedding_dim=32,
        n_layers=3,
        dropout_rate=0.25,
        learning_rate=3e-3,
        batch_size=1024,
        epochs=3 if dry_run else 28,
        patience=2 if dry_run else 5,
        random_state=random_state,
    )


class BalancedXGBWrapper(BaseEstimator, ClassifierMixin):
    """XGBoost wrapper applying balanced `sample_weight` automatically inside `.fit()`."""

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: float = 3.0,
        reg_lambda: float = 2.0,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(self, X, y):
        from xgboost import XGBClassifier

        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        self.n_classes_ = len(self.classes_)
        sw = compute_sample_weight(class_weight="balanced", y=y_arr)

        objective = "binary:logistic" if self.n_classes_ == 2 else "multi:softprob"
        eval_metric = "logloss" if self.n_classes_ == 2 else "mlogloss"
        extra = {} if self.n_classes_ == 2 else {"num_class": self.n_classes_}

        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            objective=objective,
            eval_metric=eval_metric,
            tree_method="hist",
            random_state=self.random_state,
            n_jobs=-1,
            **extra,
        )
        self.model_.fit(X, y_arr, sample_weight=sw)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_booster_specs(
    dataset: str,
    dry_run: bool = False,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, Any]]:
    """
    Build the 3 lightweight gradient-boosting model specs + search spaces.
    Falls back cleanly if xgboost/lightgbm are absent during local `--dry-run`.
    """
    specs: dict[str, dict[str, Any]] = {}
    n_est_choices = [20, 40] if dry_run else ([100, 150, 250] if dataset == "pima" else [150, 250, 350])

    # 1. HistGradientBoostingClassifier (always available in scikit-learn, <2 MB)
    specs["HistGradientBoosting"] = {
        "estimator": HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=15,
            random_state=random_state,
        ),
        "param_dist": {
            "clf__max_iter": n_est_choices,
            "clf__max_depth": [3, 4, 6, 8],
            "clf__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "clf__min_samples_leaf": [10, 20, 40] if dataset == "pima" else [20, 50, 100],
            "clf__l2_regularization": [0.1, 1.0, 5.0],
        },
        "imbalance_strategy": "class_weight='balanced'",
    }

    # 2. XGBoost
    try:
        import xgboost  # noqa: F401

        specs["XGBoost"] = {
            "estimator": BalancedXGBWrapper(random_state=random_state),
            "param_dist": {
                "clf__n_estimators": n_est_choices,
                "clf__max_depth": [2, 3, 4, 5, 6],
                "clf__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__min_child_weight": [1.0, 3.0, 5.0, 10.0],
                "clf__reg_lambda": [1.0, 2.0, 5.0],
            },
            "imbalance_strategy": "compute_sample_weight('balanced')",
        }
    except ImportError:
        if not dry_run:
            raise

    # 3. LightGBM
    try:
        from lightgbm import LGBMClassifier

        specs["LightGBM"] = {
            "estimator": LGBMClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            "param_dist": {
                "clf__n_estimators": n_est_choices,
                "clf__num_leaves": [7, 15, 31, 50] if dataset == "brfss" else [7, 15, 25],
                "clf__max_depth": [-1, 4, 6, 8],
                "clf__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "clf__min_child_samples": [10, 20, 40] if dataset == "pima" else [25, 50, 100],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.75, 0.85, 1.0],
                "clf__reg_lambda": [0.5, 2.0, 5.0],
            },
            "imbalance_strategy": "class_weight='balanced'",
        }
    except ImportError:
        if not dry_run:
            raise

    return specs


# ---------------------------------------------------------------------------
# Clean Ensemble & Hybrid Deployment Wrappers (Uniform `.predict_proba(X)`)
# ---------------------------------------------------------------------------
def apply_decision_rule(
    proba: np.ndarray,
    n_classes: int,
    threshold: float = 0.5,
    multipliers: Sequence[float] | None = None,
) -> np.ndarray:
    """Apply binary threshold or multiclass probability multipliers cleanly."""
    proba = np.asarray(proba, dtype=float)
    if n_classes == 2:
        return (proba[:, 1] >= float(threshold)).astype(int)
    if multipliers is not None:
        m = np.asarray(multipliers, dtype=float).reshape(1, -1)
        return np.argmax(proba * m, axis=1).astype(int)
    return np.argmax(proba, axis=1).astype(int)


class ThresholdedClassifierWrapper:
    """
    Wraps any fitted model (sklearn Pipeline, ensemble, or hybrid) with a
    frozen validation-tuned binary threshold OR 3-class probability multipliers.
    """

    def __init__(
        self,
        model: Any,
        n_classes: int,
        threshold: float = 0.5,
        multipliers: Sequence[float] | None = None,
        model_name: str = "model",
    ) -> None:
        self.model = model
        self.n_classes = int(n_classes)
        self.threshold = float(threshold)
        self.multipliers = list(map(float, multipliers)) if multipliers is not None else None
        self.model_name = model_name

    def predict_proba(self, X) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X), dtype=float)

    def predict(self, X) -> np.ndarray:
        return apply_decision_rule(
            self.predict_proba(X),
            n_classes=self.n_classes,
            threshold=self.threshold,
            multipliers=self.multipliers,
        )


class SoftVotingEnsemble:
    """
    Weighted probability average over diverse fitted base pipelines + optional
    preprocessed ANN embedder. Accepts raw DataFrame/ndarray directly.
    """

    def __init__(
        self,
        estimators: dict[str, Any],
        weights: dict[str, float],
        n_classes: int,
        ann_preprocessor: Any | None = None,
        ann_key: str = "ANN",
    ) -> None:
        self.estimators = estimators
        total_w = sum(weights.values())
        self.weights = {k: float(v) / total_w for k, v in weights.items()}
        self.n_classes = int(n_classes)
        self.ann_preprocessor = ann_preprocessor
        self.ann_key = ann_key

    def predict_proba(self, X) -> np.ndarray:
        blended = None
        for name, est in self.estimators.items():
            w = self.weights[name]
            if name == self.ann_key and self.ann_preprocessor is not None:
                p = np.asarray(est.predict_proba(self.ann_preprocessor.transform(X)), dtype=float)
            else:
                p = np.asarray(est.predict_proba(X), dtype=float)
            blended = w * p if blended is None else blended + w * p
        # Normalize rows to sum to 1 for numerical cleanliness
        row_sums = blended.sum(axis=1, keepdims=True)
        return np.divide(blended, row_sums, out=blended, where=row_sums > 0)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)

    def save_bundle(self, directory: Path, stem: str) -> dict[str, Any]:
        """Save sklearn members via joblib and Keras ANN via native `.keras`."""
        directory.mkdir(parents=True, exist_ok=True)
        sk_estimators = {}
        has_keras = False
        for name, est in self.estimators.items():
            if name == self.ann_key and hasattr(est, "save_keras"):
                est.save_keras(directory / f"{stem}_ann.keras")
                has_keras = True
            else:
                sk_estimators[name] = est
        bundle_path = directory / f"{stem}.joblib"
        joblib.dump(
            {
                "sk_estimators": sk_estimators,
                "weights": self.weights,
                "n_classes": self.n_classes,
                "ann_preprocessor": self.ann_preprocessor,
                "ann_key": self.ann_key,
                "has_keras": has_keras,
                "ann_embedding_dim": getattr(self.estimators.get(self.ann_key), "embedding_dim", 32),
            },
            bundle_path,
        )
        total_bytes = bundle_path.stat().st_size
        if has_keras:
            total_bytes += (directory / f"{stem}_ann.keras").stat().st_size
        return {"bundle_path": str(bundle_path), "total_mb": round(total_bytes / (1024**2), 3)}

    @classmethod
    def load_bundle(cls, directory: Path, stem: str) -> "SoftVotingEnsemble":
        data = joblib.load(directory / f"{stem}.joblib")
        estimators = dict(data["sk_estimators"])
        if data["has_keras"]:
            estimators[data["ann_key"]] = FastKerasEmbedder.load_keras(
                directory / f"{stem}_ann.keras",
                n_classes=data["n_classes"],
                embedding_dim=data["ann_embedding_dim"],
            )
        return cls(
            estimators=estimators,
            weights=data["weights"],
            n_classes=data["n_classes"],
            ann_preprocessor=data["ann_preprocessor"],
            ann_key=data["ann_key"],
        )


def _extract_meta_features(proba: np.ndarray, n_classes: int) -> np.ndarray:
    """Compact meta-features: P(class 1) for binary; all class probs for multiclass."""
    if n_classes == 2:
        return proba[:, 1:2]
    return proba


class StackingEnsemble:
    """
    Out-of-fold Stacking ensemble combining diverse fitted base learners via a
    regularized LogisticRegression meta-learner. Accepts raw inputs directly.
    """

    def __init__(
        self,
        base_estimators: dict[str, Any],
        base_order: list[str],
        meta_learner: LogisticRegression,
        n_classes: int,
        ann_preprocessor: Any | None = None,
        ann_key: str = "ANN",
    ) -> None:
        self.base_estimators = base_estimators
        self.base_order = list(base_order)
        self.meta_learner = meta_learner
        self.n_classes = int(n_classes)
        self.ann_preprocessor = ann_preprocessor
        self.ann_key = ann_key

    def build_meta_matrix(self, X) -> np.ndarray:
        cols = []
        for name in self.base_order:
            est = self.base_estimators[name]
            if name == self.ann_key and self.ann_preprocessor is not None:
                p = np.asarray(est.predict_proba(self.ann_preprocessor.transform(X)), dtype=float)
            else:
                p = np.asarray(est.predict_proba(X), dtype=float)
            cols.append(_extract_meta_features(p, self.n_classes))
        return np.hstack(cols)

    def predict_proba(self, X) -> np.ndarray:
        Z = self.build_meta_matrix(X)
        return np.asarray(self.meta_learner.predict_proba(Z), dtype=float)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)

    def save_bundle(self, directory: Path, stem: str) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        sk_estimators = {}
        has_keras = False
        for name in self.base_order:
            est = self.base_estimators[name]
            if name == self.ann_key and hasattr(est, "save_keras"):
                est.save_keras(directory / f"{stem}_ann.keras")
                has_keras = True
            else:
                sk_estimators[name] = est
        bundle_path = directory / f"{stem}.joblib"
        joblib.dump(
            {
                "sk_estimators": sk_estimators,
                "base_order": self.base_order,
                "meta_learner": self.meta_learner,
                "n_classes": self.n_classes,
                "ann_preprocessor": self.ann_preprocessor,
                "ann_key": self.ann_key,
                "has_keras": has_keras,
                "ann_embedding_dim": getattr(self.base_estimators.get(self.ann_key), "embedding_dim", 32),
            },
            bundle_path,
        )
        total_bytes = bundle_path.stat().st_size
        if has_keras:
            total_bytes += (directory / f"{stem}_ann.keras").stat().st_size
        return {"bundle_path": str(bundle_path), "total_mb": round(total_bytes / (1024**2), 3)}

    @classmethod
    def load_bundle(cls, directory: Path, stem: str) -> "StackingEnsemble":
        data = joblib.load(directory / f"{stem}.joblib")
        estimators = dict(data["sk_estimators"])
        if data["has_keras"]:
            estimators[data["ann_key"]] = FastKerasEmbedder.load_keras(
                directory / f"{stem}_ann.keras",
                n_classes=data["n_classes"],
                embedding_dim=data["ann_embedding_dim"],
            )
        return cls(
            base_estimators=estimators,
            base_order=data["base_order"],
            meta_learner=data["meta_learner"],
            n_classes=data["n_classes"],
            ann_preprocessor=data["ann_preprocessor"],
            ann_key=data["ann_key"],
        )


class ANNGBDTHybrid:
    """
    Custom Feature-Level Fusion Architecture (Paper Contribution):
    Stage 1: Preprocessed tabular features -> Keras MLP penultimate hidden
             embedding `h(x)` + ANN class probabilities `p_ann(x)`.
    Stage 2: Concatenated `[X_preprocessed, h(x), p_ann(x)]` -> regularized
             balanced Gradient Boosting head (LightGBM / HistGBDT).
    """

    def __init__(
        self,
        preprocessor: Any,
        ann_embedder: Any,
        gbdt_head: Any,
        n_classes: int,
        embedding_dim: int,
    ) -> None:
        self.preprocessor = preprocessor
        self.ann_embedder = ann_embedder
        self.gbdt_head = gbdt_head
        self.n_classes = int(n_classes)
        self.embedding_dim = int(embedding_dim)

    def _fuse(self, X_pre: np.ndarray, emb: np.ndarray, proba: np.ndarray) -> np.ndarray:
        return np.hstack([np.asarray(X_pre, dtype=np.float32), emb, proba]).astype(np.float32)

    def predict_proba(self, X) -> np.ndarray:
        X_pre = self.preprocessor.transform(X)
        emb = self.ann_embedder.transform_embedding(X_pre)
        p_ann = self.ann_embedder.predict_proba(X_pre)
        X_fused = self._fuse(X_pre, emb, p_ann)
        return np.asarray(self.gbdt_head.predict_proba(X_fused), dtype=float)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)

    def save_bundle(self, directory: Path, stem: str) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        has_keras = hasattr(self.ann_embedder, "save_keras")
        if has_keras:
            self.ann_embedder.save_keras(directory / f"{stem}_ann.keras")
        bundle_path = directory / f"{stem}.joblib"
        joblib.dump(
            {
                "preprocessor": self.preprocessor,
                "ann_embedder": None if has_keras else self.ann_embedder,
                "gbdt_head": self.gbdt_head,
                "n_classes": self.n_classes,
                "embedding_dim": self.embedding_dim,
                "has_keras": has_keras,
            },
            bundle_path,
        )
        total_bytes = bundle_path.stat().st_size
        if has_keras:
            total_bytes += (directory / f"{stem}_ann.keras").stat().st_size
        return {"bundle_path": str(bundle_path), "total_mb": round(total_bytes / (1024**2), 3)}

    @classmethod
    def load_bundle(cls, directory: Path, stem: str) -> "ANNGBDTHybrid":
        data = joblib.load(directory / f"{stem}.joblib")
        if data["has_keras"]:
            ann = FastKerasEmbedder.load_keras(
                directory / f"{stem}_ann.keras",
                n_classes=data["n_classes"],
                embedding_dim=data["embedding_dim"],
            )
        else:
            ann = data["ann_embedder"]
        return cls(
            preprocessor=data["preprocessor"],
            ann_embedder=ann,
            gbdt_head=data["gbdt_head"],
            n_classes=data["n_classes"],
            embedding_dim=data["embedding_dim"],
        )


def build_default_meta_learner(random_state: int = RANDOM_STATE) -> LogisticRegression:
    return LogisticRegression(
        class_weight="balanced",
        C=0.5,
        max_iter=2000,
        random_state=random_state,
        solver="lbfgs",
    )


def clone_sklearn_estimator(est: Any) -> Any:
    return clone(est)
