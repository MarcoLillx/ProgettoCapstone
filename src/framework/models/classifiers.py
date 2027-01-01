"""Classical ML IDS estimators matching itasec.pdf (DT, RF, XGB) + SANDI reference baselines."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb


PRIMARY_MODELS: tuple[str, ...] = ("dt", "rf", "xgb")
REFERENCE_MODELS: tuple[str, ...] = ("dummy", "lda", "et", "dt", "rf", "xgb")


def build_classifier(model_name: str, seed: int = 42, n_jobs: int = -1) -> Any:
    """Instantiate a classifier with fixed itasec.pdf / reference hyperparameters."""
    name = model_name.lower()
    if name == "dt":
        return DecisionTreeClassifier(criterion="entropy", random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "xgb":
        return xgb.XGBClassifier(
            n_estimators=100,
            objective="binary:logistic",
            booster="gbtree",
            tree_method="hist",
            random_state=seed,
            n_jobs=n_jobs,
            eval_metric="logloss",
        )
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if name == "lda":
        return LinearDiscriminantAnalysis()
    if name == "et":
        return ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs)
    if name == "lgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs, verbose=-1)
    raise ValueError(f"Unsupported model_name='{model_name}'.")


def fit_timed(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    n_jobs: int = -1,
    n_repeats: int = 1,
) -> tuple[Any, float, list[float]]:
    """Fit model and measure pure wall-clock fitting time via perf_counter() (itasec.pdf Sec 3.4)."""
    times: list[float] = []
    fitted = None
    for _ in range(max(1, int(n_repeats))):
        clf = build_classifier(model_name, seed=seed, n_jobs=n_jobs)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        fitted = clf
    return fitted, float(np.mean(times)), times


def predict_with_scores(model: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Return (y_pred, positive_class_score, inference_time_s)."""
    t0 = time.perf_counter()
    y_pred = np.asarray(model.predict(X), dtype=np.int8)
    elapsed = time.perf_counter() - t0

    y_score: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            y_score = np.asarray(proba[:, 1], dtype=np.float64)
        elif proba.ndim == 2 and proba.shape[1] == 1:
            # Handle degenerate single-class dummy case
            cls = getattr(model, "classes_", [0])
            y_score = np.full(len(X), 1.0 if int(cls[0]) == 1 else 0.0, dtype=np.float64)
    elif hasattr(model, "decision_function"):
        y_score = np.asarray(model.decision_function(X), dtype=np.float64)

    return y_pred, y_score, float(elapsed)
