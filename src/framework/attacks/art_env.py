"""Safe ART environment setup and estimator wrappers for DT, RF, and XGB."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from framework.utils.config import get_project_root


def ensure_writable_art_home() -> None:
    """Ensure ART can read/create its .art/config.json even inside restricted sandboxes."""
    default_home = Path.home()
    art_cfg = default_home / ".art" / "config.json"
    writable = True
    try:
        if art_cfg.exists():
            with art_cfg.open("r", encoding="utf-8"):
                pass
        else:
            (default_home / ".art").mkdir(parents=True, exist_ok=True)
    except PermissionError:
        writable = False

    if not writable:
        fallback_home = get_project_root() / "results_sandi2024" / ".art_home"
        fallback_home.mkdir(parents=True, exist_ok=True)
        os.environ["USERPROFILE"] = str(fallback_home)
        os.environ["HOME"] = str(fallback_home)


def wrap_art_estimator(
    model: Any,
    model_name: str,
    nb_features: int,
    attack_name: str,
    clip_values: tuple[float, float] = (0.0, 1.0),
) -> Any:
    """Wrap a fitted DT/RF/XGB classifier into the corresponding ART estimator."""
    ensure_writable_art_home()
    from art.estimators.classification import (
        BlackBoxClassifier,
        SklearnClassifier,
        XGBoostClassifier,
    )
    from art.utils import to_categorical

    atk = attack_name.lower()
    m_name = model_name.lower()

    if atk in ("sign", "sign_opt", "signopt"):
        # Sign-OPT in ART expects >= 3 classes for untargeted binary probability vectors
        # (replicates ProgettoCapstone/src/utils.py 3-class dummy-column wrapper).
        def _predict_sign(x: np.ndarray) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if hasattr(model, "predict_proba"):
                probs = np.asarray(model.predict_proba(arr), dtype=np.float32)
            else:
                probs = to_categorical(model.predict(arr), nb_classes=2).astype(np.float32)
            if probs.ndim == 1:
                probs = probs.reshape(-1, 1)
            if probs.shape[1] == 1:
                probs = np.column_stack((1.0 - probs, probs)).astype(np.float32)
            dummy = np.zeros((probs.shape[0], 1), dtype=np.float32)
            return np.hstack((probs, dummy)).astype(np.float32)

        return BlackBoxClassifier(
            predict_fn=_predict_sign,
            input_shape=(nb_features,),
            nb_classes=3,
            clip_values=clip_values,
        )

    if m_name == "xgb":
        return XGBoostClassifier(
            model=model,
            nb_features=nb_features,
            nb_classes=2,
            clip_values=clip_values,
        )

    return SklearnClassifier(model=model, clip_values=clip_values)
