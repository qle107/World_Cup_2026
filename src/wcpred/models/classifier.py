"""W/D/L gradient-boosting classifier.

Uses XGBoost when available and falls back to scikit-learn's
HistGradientBoostingClassifier otherwise, so the project runs without the
optional dependency. Probabilities are returned in a fixed column order
``["H", "D", "A"]`` (home win / draw / away win). The uncalibrated, full-data
model is kept on ``base_`` for SHAP; predictions can optionally come from an
isotonic-calibrated wrapper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

try:  # optional dependency
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:  # pragma: no cover - depends on environment
    _HAS_XGB = False

LABELS = ["H", "D", "A"]
_LABEL_TO_INT = {"H": 0, "D": 1, "A": 2}


def encode_labels(y) -> np.ndarray:
    """Map outcome labels to integers H=0, D=1, A=2 (pass through if already int)."""
    y = np.asarray(y)
    if y.dtype.kind in "iu":
        return y.astype(int)
    return np.array([_LABEL_TO_INT[v] for v in y], dtype=int)


class WDLClassifier:
    def __init__(
        self,
        backend: str = "xgboost",
        n_estimators: int = 400,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        calibrate: bool = True,
        random_state: int = 42,
    ) -> None:
        self.backend = backend if (backend == "xgboost" and _HAS_XGB) else "histgb"
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.calibrate = calibrate
        self.random_state = random_state
        self.classes_ = LABELS
        self.feature_names_: list[str] = []
        self.base_ = None
        self._proba_model = None

    def _make_estimator(self):
        if self.backend == "xgboost":
            return XGBClassifier(
                objective="multi:softprob",
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                tree_method="hist",
                eval_metric="mlogloss",
                random_state=self.random_state,
            )
        return HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "WDLClassifier":
        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        X_arr = np.asarray(X, dtype=float)
        y_enc = encode_labels(y)

        self.base_ = self._make_estimator()
        self.base_.fit(X_arr, y_enc, sample_weight=sample_weight)

        if self.calibrate:
            calibrated = CalibratedClassifierCV(
                self._make_estimator(), method="isotonic", cv=3
            )
            calibrated.fit(X_arr, y_enc, sample_weight=sample_weight)
            self._proba_model = calibrated
        else:
            self._proba_model = self.base_
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities as columns [P(H), P(D), P(A)]."""
        X_arr = np.asarray(X, dtype=float)
        proba = self._proba_model.predict_proba(X_arr)
        # Reorder defensively in case the estimator's class order differs.
        classes = list(getattr(self._proba_model, "classes_", [0, 1, 2]))
        order = [classes.index(i) for i in (0, 1, 2)]
        return proba[:, order]

    @property
    def feature_importances_(self) -> np.ndarray:
        # HistGradientBoostingClassifier does not expose feature_importances_;
        # return zeros so callers degrade gracefully.
        importances = getattr(self.base_, "feature_importances_", None)
        if importances is None:
            return np.zeros(len(self.feature_names_), dtype=float)
        return np.asarray(importances)
