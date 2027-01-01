"""ART black-box evasion attacks (ZOO, Boundary, HopSkipJump, Sign-OPT) following itasec.pdf."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from framework.attacks.art_env import ensure_writable_art_home, wrap_art_estimator
from framework.attacks.metrics import (
    compute_asr,
    compute_delta_f1,
    compute_evasion_masks,
    compute_perturbation_norms,
)

ALL_ATTACKS: tuple[str, ...] = ("zoo", "boundary", "hopskipjump", "sign_opt")


@dataclass
class AttackRunResult:
    """Detailed outcome of attacking one (model, representation) pair with one attack."""

    model_name: str
    representation: str
    attack_name: str
    n_samples: int
    n_initially_detected: int
    n_evaded: int
    asr: float
    delta_f1: dict[str, float]
    total_time_s: float
    evaded_time_sum_s: float
    evaded_time_mean_s: float
    norms_evaded: dict[str, Any]
    X_clean: np.ndarray
    X_adv: np.ndarray
    y_true: np.ndarray
    y_pred_clean: np.ndarray
    y_pred_adv: np.ndarray
    detected_mask: np.ndarray
    evaded_mask: np.ndarray
    per_sample_times_s: np.ndarray


def select_paired_eligible_attacks(
    model_processed: Any,
    X_ap_processed: np.ndarray,
    model_refined: Any,
    X_ap_refined: np.ndarray,
    y_ap: np.ndarray,
    n_samples: int = 50,
    seed: int = 42,
    clip_values: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Select eligible Attack Pool indices per itasec.pdf Section 3.5.

    Eligibility requires:
      1. True label y == 1 (Attack)
      2. Correctly detected (f(x) == 1) by BOTH Processed and Refined models
      3. Input lies within [0, 1]^d under BOTH representations
    """
    lo, hi = float(clip_values[0]) - 1e-6, float(clip_values[1]) + 1e-6
    y_arr = np.asarray(y_ap, dtype=np.int8)
    pred_p = np.asarray(model_processed.predict(X_ap_processed), dtype=np.int8)
    pred_r = np.asarray(model_refined.predict(X_ap_refined), dtype=np.int8)

    in_dom_p = (X_ap_processed >= lo).all(axis=1) & (X_ap_processed <= hi).all(axis=1)
    in_dom_r = (X_ap_refined >= lo).all(axis=1) & (X_ap_refined <= hi).all(axis=1)

    eligible = np.flatnonzero((y_arr == 1) & (pred_p == 1) & (pred_r == 1) & in_dom_p & in_dom_r)
    if len(eligible) == 0:
        return np.array([], dtype=np.int64)

    rng = np.random.default_rng(seed)
    k = min(int(n_samples), len(eligible))
    chosen = np.sort(rng.choice(eligible, size=k, replace=False))
    return chosen.astype(np.int64)


def _build_attack(
    attack_name: str,
    estimator: Any,
    max_iter: int = 50,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Construct ART evasion attack with exact itasec.pdf Table 1 / reportCapstone hyperparameters."""
    ensure_writable_art_home()
    from art.attacks.evasion import BoundaryAttack, HopSkipJump, SignOPTAttack, ZooAttack

    ovr = overrides or {}
    atk = attack_name.lower()

    if atk == "zoo":
        params = dict(
            classifier=estimator,
            confidence=0.0,
            targeted=False,
            learning_rate=1e-1,
            max_iter=max_iter,
            binary_search_steps=10,
            initial_const=1e-3,
            abort_early=True,
            use_resize=False,
            use_importance=False,
            nb_parallel=1,
            batch_size=1,
            variable_h=0.2,
            verbose=False,
        )
        params.update(ovr)
        return ZooAttack(**params)

    if atk in ("bound", "boundary"):
        params = dict(
            estimator=estimator,
            batch_size=64,
            delta=0.01,
            epsilon=0.01,
            step_adapt=0.667,
            max_iter=max_iter,
            num_trial=25,
            sample_size=20,
            init_size=100,
            min_epsilon=0.0,
            targeted=False,
            verbose=False,
        )
        params.update(ovr)
        return BoundaryAttack(**params)

    if atk in ("hop", "hopskipjump"):
        params = dict(
            classifier=estimator,
            batch_size=64,
            targeted=False,
            norm=np.inf,
            max_iter=max_iter,
            max_eval=10000,
            init_eval=100,
            init_size=100,
            verbose=False,
        )
        params.update(ovr)
        return HopSkipJump(**params)

    if atk in ("sign", "sign_opt", "signopt"):
        params = dict(
            estimator=estimator,
            targeted=False,
            epsilon=0.001,
            num_trial=100,
            max_iter=max_iter,
            query_limit=1000,
            k=200,
            alpha=0.2,
            beta=0.001,
            eval_perform=False,
            batch_size=64,
            verbose=False,
        )
        params.update(ovr)
        return SignOPTAttack(**params)

    raise ValueError(f"Unsupported attack_name='{attack_name}'. Expected one of {ALL_ATTACKS}")


def _set_single_thread_inference(model: Any) -> int | None:
    """Avoid multi-thread pool overhead on single-row ART queries (zero impact on predictions)."""
    if hasattr(model, "n_jobs"):
        prev = getattr(model, "n_jobs")
        try:
            setattr(model, "n_jobs", 1)
            return prev
        except Exception:
            return None
    return None


def _restore_n_jobs(model: Any, prev: int | None) -> None:
    if prev is not None and hasattr(model, "n_jobs"):
        try:
            setattr(model, "n_jobs", prev)
        except Exception:
            pass


def run_evasion_attack(
    attack_name: str,
    model: Any,
    model_name: str,
    representation: str,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int = 42,
    max_iter: int = 50,
    clip_values: tuple[float, float] = (0.0, 1.0),
    attack_overrides: dict[str, Any] | None = None,
    x_adv_init_pool: np.ndarray | None = None,
) -> AttackRunResult:
    """Execute one ART black-box evasion attack sample-by-sample with paired timing and strict ASR."""
    X_clean = np.asarray(X_eval, dtype=np.float32)
    y_true = np.asarray(y_eval, dtype=np.int8)
    n_samples, nb_features = X_clean.shape

    prev_jobs = _set_single_thread_inference(model)
    try:
        y_pred_clean = np.asarray(model.predict(X_clean), dtype=np.int8)
        estimator = wrap_art_estimator(
            model=model,
            model_name=model_name,
            nb_features=nb_features,
            attack_name=attack_name,
            clip_values=clip_values,
        )
        attack = _build_attack(attack_name, estimator, max_iter=max_iter, overrides=attack_overrides)

        X_adv = np.empty_like(X_clean, dtype=np.float32)
        per_sample_times = np.zeros(n_samples, dtype=np.float64)

        atk_key = attack_name.lower()
        init_candidates: np.ndarray | None = None
        if x_adv_init_pool is not None and len(x_adv_init_pool) > 0:
            pool = np.asarray(x_adv_init_pool, dtype=np.float32)
            pool_preds = np.asarray(model.predict(pool), dtype=np.int8)
            benign_pool = pool[pool_preds == 0]
            if len(benign_pool) > 0:
                init_candidates = benign_pool

        for i in range(n_samples):
            np.random.seed(seed + i)
            xi = X_clean[i : i + 1]
            t0 = time.perf_counter()
            try:
                if init_candidates is not None and atk_key in ("bound", "boundary", "hop", "hopskipjump"):
                    # Pick nearest benign init point in L2 for geometry-based boundary attacks if requested
                    dists = np.linalg.norm(init_candidates - xi, axis=1)
                    x0 = init_candidates[int(np.argmin(dists)) : int(np.argmin(dists)) + 1]
                    adv_i = attack.generate(xi, x_adv_init=x0)
                else:
                    adv_i = attack.generate(xi)
                adv_arr = np.asarray(adv_i, dtype=np.float32).reshape(1, nb_features)
                if not np.isfinite(adv_arr).all():
                    adv_arr = xi.copy()
            except Exception:
                adv_arr = xi.copy()
            per_sample_times[i] = time.perf_counter() - t0
            X_adv[i] = adv_arr[0]

        y_pred_adv = np.asarray(model.predict(X_adv), dtype=np.int8)
    finally:
        _restore_n_jobs(model, prev_jobs)

    detected_mask, evaded_mask, _ = compute_evasion_masks(
        y_true=y_true,
        y_pred_clean=y_pred_clean,
        y_pred_adv=y_pred_adv,
        X_adv=X_adv,
        clip_values=clip_values,
    )
    asr = compute_asr(detected_mask, evaded_mask)
    delta_f1 = compute_delta_f1(y_true, y_pred_clean, y_pred_adv)
    norms_evaded = compute_perturbation_norms(X_clean, X_adv, mask=evaded_mask)

    evaded_times = per_sample_times[evaded_mask]
    return AttackRunResult(
        model_name=model_name,
        representation=representation,
        attack_name=attack_name,
        n_samples=n_samples,
        n_initially_detected=int(detected_mask.sum()),
        n_evaded=int(evaded_mask.sum()),
        asr=asr,
        delta_f1=delta_f1,
        total_time_s=float(per_sample_times.sum()),
        evaded_time_sum_s=float(evaded_times.sum()) if len(evaded_times) > 0 else float("nan"),
        evaded_time_mean_s=float(evaded_times.mean()) if len(evaded_times) > 0 else float("nan"),
        norms_evaded=norms_evaded,
        X_clean=X_clean,
        X_adv=X_adv,
        y_true=y_true,
        y_pred_clean=y_pred_clean,
        y_pred_adv=y_pred_adv,
        detected_mask=detected_mask,
        evaded_mask=evaded_mask,
        per_sample_times_s=per_sample_times,
    )
