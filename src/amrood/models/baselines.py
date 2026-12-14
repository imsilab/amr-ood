"""Classical ML baselines (logistic regression, XGBoost)."""

import logging
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class BaselineModel:
    """Wrapper for classical ML baselines.

    Parameters
    ----------
    model_type : str
        ``"logistic_regression"`` or ``"xgboost"`` (graceful fallback).
    feature_mode : str
        ``"bacteria_only"``, ``"drug_only"``, or ``"concat"``
    """

    def __init__(
        self,
        model_type: str = "logistic_regression",
        feature_mode: str = "concat",
        **kwargs,
    ):
        self.model_type = model_type
        self.feature_mode = feature_mode
        self._model = self._build_model(**kwargs)

    # ------------------------------------------------------------------
    def _build_model(self, **kwargs):
        if self.model_type == "xgboost":
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(
                    n_estimators=kwargs.get("n_estimators", 200),
                    max_depth=kwargs.get("max_depth", 6),
                    learning_rate=kwargs.get("learning_rate", 0.1),
                    use_label_encoder=False,
                    eval_metric="logloss",
                    verbosity=0,
                )
            except ImportError:
                logger.warning("xgboost not installed – falling back to LogisticRegression")
        return LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")

    # ------------------------------------------------------------------
    def _prepare_features(
        self,
        X_bacteria: Optional[np.ndarray],
        X_drug: Optional[np.ndarray],
    ) -> np.ndarray:
        if self.feature_mode == "bacteria_only":
            if X_bacteria is None:
                raise ValueError("bacteria_only mode requires X_bacteria")
            return X_bacteria
        if self.feature_mode == "drug_only":
            if X_drug is None:
                raise ValueError("drug_only mode requires X_drug")
            return X_drug
        # concat
        parts = []
        if X_bacteria is not None:
            parts.append(X_bacteria)
        if X_drug is not None:
            parts.append(X_drug)
        if not parts:
            raise ValueError("At least one of X_bacteria, X_drug must be provided")
        return np.hstack(parts)

    # ------------------------------------------------------------------
    def fit(
        self,
        X_bacteria: Optional[np.ndarray],
        X_drug: Optional[np.ndarray],
        y: np.ndarray,
    ) -> "BaselineModel":
        X = self._prepare_features(X_bacteria, X_drug)
        self._model.fit(X, y)
        logger.info("BaselineModel fitted (%s, %s): n=%d, features=%d",
                     self.model_type, self.feature_mode, len(y), X.shape[1])
        return self

    def predict_proba(
        self,
        X_bacteria: Optional[np.ndarray],
        X_drug: Optional[np.ndarray],
    ) -> np.ndarray:
        """Return P(class=1) for each sample."""
        X = self._prepare_features(X_bacteria, X_drug)
        proba = self._model.predict_proba(X)
        # Column index 1 = probability of class 1
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()
