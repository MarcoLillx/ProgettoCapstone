"""ART 1.20.1 black-box evasion attack runners for Milestone 4 (ZOO, HopSkipJump, Boundary, Sign-OPT).

Notes on faithful ART 1.20.1 execution:
- Redirects ART's `~/.art` config lookup to a writable temp/local directory before
  importing `art` so execution works identically inside and outside sandboxes.
- Every attack targets the frozen deployment threshold (`p_attack >= tau_deploy`)
  via `FrozenSWaTVictimWrapper` with hard per-attempt oracle query accounting,
  counted separately from clean-source and final-result verification predictions.
- `SignOPTAttack.generate()` in ART 1.20.1 raises a `ValueError` unconditionally
  when `nb_classes == 2` due to `check_and_transform_label_format(..., return_one_hot=False)`
  returning shape `(N, 1)` even for 2-column binary classifiers (`art/attacks/evasion/sign_opt.py:174-179`).
  We invoke ART's unmodified `SignOPTAttack._attack(x_0=val, y_0=1)` directly on our
  2-column binary `BlackBoxClassifier` and record this compatibility detail explicitly.
- Initialization failure is detected explicitly via ART's `_init_sample` return
  value (`None` for HopSkipJump / Boundary) and `SignOPTAttack._attack()`'s empty
  diff return (`not succeed and diff.size == 0` for Sign-OPT).
"""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any

import numpy as np

from ml_extension.adversarial.victim_wrapper import FrozenSWaTVictimWrapper, QueryBudgetExceeded


def _import_art_components() -> tuple[Any, Any, Any, Any, Any, str]:
    """Safely import ART 1.20.1 classes without failing on read-only ~/.art."""
    tmp_home = tempfile.gettempdir()
    os.environ.setdefault("ART_DATA_PATH", os.path.join(tmp_home, ".art_data"))
    if not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ["USERPROFILE"] = tmp_home
        os.environ["HOME"] = tmp_home
    else:
        art_cfg = os.path.join(os.path.expanduser("~"), ".art", "config.json")
        if os.path.exists(art_cfg) and not os.access(art_cfg, os.R_OK):
            os.environ["USERPROFILE"] = tmp_home
            os.environ["HOME"] = tmp_home

    import art
    from art.attacks.evasion import BoundaryAttack, HopSkipJump, SignOPTAttack, ZooAttack
    from art.estimators.classification import BlackBoxClassifier

    return BlackBoxClassifier, ZooAttack, HopSkipJump, BoundaryAttack, SignOPTAttack, str(art.__version__)


def _classify_outcome_status(
    valid_evasion_observed: bool,
    init_failed: bool,
    budget_exhausted: bool,
    error_note: str,
) -> str:
    """Explicit mutually exclusive outcome classification for each evasion attempt.

    Unexpected runtime exceptions are NEVER classified as ordinary successful
    executions: if a valid evasion was observed before the exception, the status
    is explicitly `error_after_valid_evasion` (preserving pre-exception evasion
    details separately); otherwise `error`.
    """
    if error_note:
        return "error_after_valid_evasion" if valid_evasion_observed else "error"
    if valid_evasion_observed:
        if budget_exhausted:
            return "success_before_budget_exhaustion"
        return "success"
    if init_failed:
        return "init_failed"
    if budget_exhausted:
        return "budget_exhausted_no_evasion"
    return "unsuccessful_search"


def run_single_evasion_attempt(
    attack_name: str,
    wrapper: FrozenSWaTVictimWrapper,
    x_orig_phys: np.ndarray,
    bounds_df_lb: np.ndarray,
    bounds_df_ub: np.ndarray,
    actuator_indices: np.ndarray,
    attack_params_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Execute one untargeted binary evasion attempt with strict query & constraint verification."""
    BlackBoxClassifier, ZooAttack, HopSkipJump, BoundaryAttack, SignOPTAttack, art_ver = _import_art_components()

    np.random.seed(int(seed))
    u0 = wrapper.bind_source_sample(x_orig_phys)
    d_mut = len(u0)

    # Verify exact clean probability via literal frozen preprocessor.transform(DataFrame)
    # Counted separately from attack_oracle_queries.
    clean_verification_queries = 1
    p_clean = float(wrapper.predict_raw_prob_exact_preprocessor(x_orig_phys)[0])
    pred_clean = int(p_clean >= wrapper.tau_deploy)
    if pred_clean != 1:
        raise ValueError(
            f"Source sample is not initially detected as Attack (p_clean={p_clean:.6f} < tau={wrapper.tau_deploy:.6f})."
        )

    bb_clf = BlackBoxClassifier(
        predict_fn=wrapper,
        input_shape=(d_mut,),
        nb_classes=2,
        clip_values=(0.0, 1.0),
    )

    cfg = dict(attack_params_cfg.get(attack_name, {}))
    art_compat_note = ""
    error_note = ""
    init_failed = False
    art_completed_normally = False
    x_adv_u: np.ndarray | None = None

    t0 = time.perf_counter()
    try:
        if attack_name == "ZOO":
            nb_par = min(d_mut, int(cfg.get("nb_parallel_max", 16)))
            atk = ZooAttack(
                classifier=bb_clf,
                confidence=float(cfg.get("confidence", 0.0)),
                targeted=False,
                learning_rate=float(cfg.get("learning_rate", 0.05)),
                max_iter=int(cfg.get("max_iter", 40)),
                binary_search_steps=int(cfg.get("binary_search_steps", 2)),
                initial_const=float(cfg.get("initial_const", 1.0)),
                abort_early=bool(cfg.get("abort_early", True)),
                use_resize=False,
                use_importance=False,
                nb_parallel=max(1, nb_par),
                batch_size=1,
                variable_h=float(cfg.get("variable_h", 0.01)),
                verbose=False,
            )
            res_u = atk.generate(x=u0.reshape(1, -1))
            x_adv_u = np.asarray(res_u[0], dtype=np.float64)
            art_completed_normally = True

        elif attack_name == "HopSkipJump":
            atk = HopSkipJump(
                classifier=bb_clf,
                batch_size=int(cfg.get("batch_size", 64)),
                targeted=False,
                norm=cfg.get("norm", 2),
                max_iter=int(cfg.get("max_iter", 20)),
                max_eval=int(cfg.get("max_eval", 150)),
                init_eval=int(cfg.get("init_eval", 20)),
                init_size=int(cfg.get("init_size", 40)),
                verbose=False,
            )
            orig_init = atk._init_sample

            def _tracked_hsj_init(*args: Any, **kwargs: Any) -> Any:
                nonlocal init_failed
                out = orig_init(*args, **kwargs)
                if out is None:
                    init_failed = True
                return out

            atk._init_sample = _tracked_hsj_init  # type: ignore[method-assign]
            res_u = atk.generate(x=u0.reshape(1, -1))
            x_adv_u = np.asarray(res_u[0], dtype=np.float64)
            art_completed_normally = True

        elif attack_name == "Boundary":
            atk = BoundaryAttack(
                estimator=bb_clf,
                batch_size=int(cfg.get("batch_size", 64)),
                targeted=False,
                delta=float(cfg.get("delta", 0.05)),
                epsilon=float(cfg.get("epsilon", 0.05)),
                step_adapt=float(cfg.get("step_adapt", 0.667)),
                max_iter=int(cfg.get("max_iter", 120)),
                num_trial=int(cfg.get("num_trial", 20)),
                sample_size=int(cfg.get("sample_size", 20)),
                init_size=int(cfg.get("init_size", 40)),
                min_epsilon=float(cfg.get("min_epsilon", 0.0)),
                verbose=False,
            )
            orig_init = atk._init_sample

            def _tracked_bnd_init(*args: Any, **kwargs: Any) -> Any:
                nonlocal init_failed
                out = orig_init(*args, **kwargs)
                if out is None:
                    init_failed = True
                return out

            atk._init_sample = _tracked_bnd_init  # type: ignore[method-assign]
            res_u = atk.generate(x=u0.reshape(1, -1))
            x_adv_u = np.asarray(res_u[0], dtype=np.float64)
            art_completed_normally = True

        elif attack_name == "Sign-OPT":
            art_compat_note = (
                f"ART {art_ver} SignOPTAttack.generate() rejects nb_classes==2 unconditionally; "
                "invoked SignOPTAttack._attack(x_0, y_0=1) directly on 2-column BlackBoxClassifier."
            )
            atk = SignOPTAttack(
                estimator=bb_clf,
                targeted=False,
                epsilon=float(cfg.get("epsilon", 0.01)),
                num_trial=int(cfg.get("num_trial", 40)),
                max_iter=int(cfg.get("max_iter", 80)),
                query_limit=int(cfg.get("query_limit", wrapper.max_queries)),
                k=int(cfg.get("k", 15)),
                alpha=float(cfg.get("alpha", 0.2)),
                beta=float(cfg.get("beta", 0.005)),
                batch_size=int(cfg.get("batch_size", 64)),
                verbose=False,
            )
            res_u, diff, succeed = atk._attack(x_0=u0.astype(np.float32), y_0=1)
            if (not succeed) and np.asarray(diff).size == 0:
                init_failed = True
            x_adv_u = np.asarray(res_u, dtype=np.float64)
            art_completed_normally = True

        else:
            raise ValueError(f"Unsupported attack_name: {attack_name}")

    except QueryBudgetExceeded:
        x_adv_u = wrapper.state.best_valid_u if wrapper.state.best_valid_u is not None else u0.astype(np.float64)
    except Exception as exc:
        error_note = f"{type(exc).__name__}: {exc}"
        x_adv_u = wrapper.state.best_valid_u if wrapper.state.best_valid_u is not None else u0.astype(np.float64)

    elapsed = time.perf_counter() - t0

    # Final verification using literal frozen preprocessor (counted separately from attack_oracle_queries).
    # Explicitly distinguish ART's directly returned candidate from any valid evasion retained in-budget.
    u_final = np.clip(np.asarray(x_adv_u, dtype=np.float64), 0.0, 1.0)
    x_adv_phys = wrapper.u_to_full_physical(u_final.reshape(1, -1))[0][0]
    p_adv = float(wrapper.predict_raw_prob_exact_preprocessor(x_adv_phys)[0])
    final_verification_queries = 1

    art_returned_evasion = bool(art_completed_normally and (p_adv < wrapper.tau_deploy))
    retained_best_fallback_used = False

    if p_adv >= wrapper.tau_deploy and wrapper.state.best_valid_u is not None:
        u_final = wrapper.state.best_valid_u.copy()
        x_adv_phys = wrapper.u_to_full_physical(u_final.reshape(1, -1))[0][0]
        p_adv = float(wrapper.predict_raw_prob_exact_preprocessor(x_adv_phys)[0])
        final_verification_queries += 1
        retained_best_fallback_used = True

    pred_adv = int(p_adv >= wrapper.tau_deploy)
    valid_evasion_observed = bool(pred_adv == 0)
    valid_evasion_observed_before_error = bool(error_note and valid_evasion_observed)
    # Ordinary success excludes errored runs; pre-exception evasions are preserved via
    # `valid_evasion_observed_before_error` and `outcome_status == "error_after_valid_evasion"`.
    success = bool(valid_evasion_observed and not error_note)
    outcome_status = _classify_outcome_status(
        valid_evasion_observed=valid_evasion_observed,
        init_failed=init_failed,
        budget_exhausted=bool(wrapper.state.budget_exhausted),
        error_note=error_note,
    )

    # Exact constraint & perturbation audits relative to exact original physical sample
    tol = 1e-6
    x_orig_f64 = np.asarray(x_orig_phys, dtype=np.float64)
    delta_phys = x_adv_phys - x_orig_f64
    delta_phys_mut = delta_phys[wrapper.mutable_indices]
    delta_norm_dev = delta_phys_mut / wrapper.span_mut

    # Separate mutable effective-box check, mutable dev-range check, and immutable preservation check
    assert wrapper._lo_eff is not None and wrapper._hi_eff is not None
    mut_vals = x_adv_phys[wrapper.mutable_indices]
    mutable_within_effective_bounds = bool(
        np.all(mut_vals >= wrapper._lo_eff - tol) and np.all(mut_vals <= wrapper._hi_eff + tol)
    )
    mutable_within_dev_bounds = bool(
        np.all(mut_vals >= wrapper.lb_mut - tol) and np.all(mut_vals <= wrapper.ub_mut + tol)
    )
    max_immutable_drift = (
        float(np.max(np.abs(delta_phys[wrapper.immutable_indices])))
        if len(wrapper.immutable_indices) > 0
        else 0.0
    )
    immutable_preserved = bool(max_immutable_drift <= 1e-12)

    max_actuator_drift = (
        float(np.max(np.abs(delta_phys[actuator_indices]))) if len(actuator_indices) > 0 else 0.0
    )
    all_actuators_preserved = bool(max_actuator_drift <= 1e-12)

    return {
        "source_within_dev_mutable_bounds": bool(wrapper.source_within_dev_mutable_bounds),
        "n_oob_source_mutable_features": int(wrapper.n_oob_source_mutable_features),
        "p_clean": p_clean,
        "p_adv": p_adv,
        "pred_clean": pred_clean,
        "pred_adv": pred_adv,
        "success": success,
        "art_returned_evasion": art_returned_evasion,
        "retained_best_fallback_used": retained_best_fallback_used,
        "valid_evasion_observed_before_error": valid_evasion_observed_before_error,
        "init_failed": bool(init_failed),
        "budget_exhausted": bool(wrapper.state.budget_exhausted),
        "outcome_status": outcome_status,
        "attack_oracle_queries": int(wrapper.state.queries_used),
        "clean_verification_queries": int(clean_verification_queries),
        "final_verification_queries": int(final_verification_queries),
        "first_evasion_query": wrapper.state.first_evasion_query,
        "runtime_seconds": round(elapsed, 4),
        "l0_phys": int(np.sum(np.abs(delta_phys) > 1e-9)),
        "l2_phys": float(np.linalg.norm(delta_phys, ord=2)),
        "linf_phys": float(np.max(np.abs(delta_phys))) if len(delta_phys) else 0.0,
        "l0_norm_dev": int(np.sum(np.abs(delta_norm_dev) > 1e-9)),
        "l2_norm_dev": float(np.linalg.norm(delta_norm_dev, ord=2)),
        "linf_norm_dev": float(np.max(np.abs(delta_norm_dev))) if len(delta_norm_dev) else 0.0,
        "mutable_within_effective_bounds": mutable_within_effective_bounds,
        "mutable_within_dev_bounds": mutable_within_dev_bounds,
        "max_immutable_drift": max_immutable_drift,
        "immutable_preserved": immutable_preserved,
        "max_actuator_drift": max_actuator_drift,
        "all_actuators_preserved": all_actuators_preserved,
        "n_intermediate_oob_clipped": int(wrapper.state.n_intermediate_oob_clipped),
        "art_compat_note": art_compat_note,
        "error_note": error_note,
    }
