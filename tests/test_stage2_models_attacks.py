"""Stage 2 automated unit & smoke tests: ASR, Delta F1, paired timing, and ART attack smoke."""

from __future__ import annotations

import numpy as np
import pytest

from framework.attacks import (
    compute_asr,
    compute_delta_f1,
    compute_evasion_masks,
    compute_paired_success_timing,
    compute_perturbation_norms,
    run_evasion_attack,
    select_paired_eligible_attacks,
)
from framework.models import compute_binary_metrics, fit_timed, predict_with_scores


def test_asr_excludes_initially_undetected_and_out_of_bounds() -> None:
    # 5 samples:
    # 0: y=1, clean=1, adv=0, in-bounds  -> detected=True,  evaded=True
    # 1: y=1, clean=1, adv=1, in-bounds  -> detected=True,  evaded=False
    # 2: y=1, clean=0, adv=0, in-bounds  -> detected=False, excluded from num & denom!
    # 3: y=1, clean=1, adv=0, OUT-bounds -> detected=True,  evaded=False (invalid domain)
    # 4: y=0, clean=0, adv=0, in-bounds  -> normal sample,  excluded from num & denom!
    y_true = np.array([1, 1, 1, 1, 0], dtype=np.int8)
    y_clean = np.array([1, 1, 0, 1, 0], dtype=np.int8)
    y_adv = np.array([0, 1, 0, 0, 0], dtype=np.int8)
    X_adv = np.array(
        [
            [0.2, 0.3],
            [0.5, 0.5],
            [0.1, 0.1],
            [1.5, 0.2],  # out of [0, 1]
            [0.4, 0.4],
        ],
        dtype=np.float32,
    )
    det, ev, valid = compute_evasion_masks(y_true, y_clean, y_adv, X_adv, clip_values=(0.0, 1.0))
    assert det.tolist() == [True, True, False, True, False]
    assert valid.tolist() == [True, True, True, False, True]
    assert ev.tolist() == [True, False, False, False, False]
    # 1 evaded out of 3 initially detected -> ASR = 1/3
    assert compute_asr(det, ev) == pytest.approx(1.0 / 3.0)

    # Undefined ASR when zero initially detected
    assert np.isnan(compute_asr(np.zeros(3, dtype=bool), np.zeros(3, dtype=bool)))


def test_delta_f1_and_perturbation_norms() -> None:
    y_true = np.array([1, 1, 1, 1], dtype=np.int8)
    y_clean = np.array([1, 1, 1, 1], dtype=np.int8)
    y_adv = np.array([0, 0, 1, 1], dtype=np.int8)

    df1 = compute_delta_f1(y_true, y_clean, y_adv)
    assert df1["attack_f1_clean"] == pytest.approx(1.0)
    # 2 TP, 2 FN, 0 FP -> prec=1.0, rec=0.5 -> F1 = 2/3
    assert df1["attack_f1_adv"] == pytest.approx(2.0 / 3.0)
    assert df1["delta_attack_f1"] == pytest.approx(1.0 / 3.0)

    Xc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    Xa = np.array([[0.3, 0.4], [1.0, 0.0]], dtype=np.float32)
    norms = compute_perturbation_norms(Xc, Xa, mask=np.array([True, False]))
    assert norms["count"] == 1
    assert norms["mean_l0"] == pytest.approx(2.0)
    assert norms["mean_l2"] == pytest.approx(0.5)
    assert norms["mean_linf"] == pytest.approx(0.4)


def test_paired_success_timing_strictly_intersects_evasions() -> None:
    ev_p = np.array([True, True, False, True])
    t_p = np.array([2.0, 4.0, 10.0, 1.0])
    ev_r = np.array([True, False, True, True])
    t_r = np.array([1.5, 9.0, 8.0, 0.5])

    # Paired intersection indices: {0, 3} -> proc sum = 3.0, ref sum = 2.0 -> delta = +1.0 (33.33%)
    res = compute_paired_success_timing(ev_p, t_p, ev_r, t_r)
    assert res["paired_success_count"] == 2
    assert res["paired_time_processed_sum_s"] == pytest.approx(3.0)
    assert res["paired_time_refined_sum_s"] == pytest.approx(2.0)
    assert res["delta_time_sum_s"] == pytest.approx(1.0)
    assert res["delta_time_pct"] == pytest.approx(100.0 / 3.0)


def test_stage2_smoke_classifiers_and_art_attacks() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_te, d = 240, 60, 6
    X0 = rng.uniform(0.0, 0.45, size=(n_tr // 2, d)).astype(np.float32)
    X1 = rng.uniform(0.55, 1.0, size=(n_tr // 2, d)).astype(np.float32)
    X_tr = np.vstack([X0, X1])
    y_tr = np.array([0] * (n_tr // 2) + [1] * (n_tr // 2), dtype=np.int8)

    X_te = np.vstack(
        [
            rng.uniform(0.0, 0.45, size=(n_te // 2, d)),
            rng.uniform(0.55, 1.0, size=(n_te // 2, d)),
        ]
    ).astype(np.float32)
    y_te = np.array([0] * (n_te // 2) + [1] * (n_te // 2), dtype=np.int8)

    for m_name in ("dt", "rf", "xgb"):
        clf, t_fit, _ = fit_timed(m_name, X_tr, y_tr, seed=42, n_jobs=1, n_repeats=1)
        assert t_fit >= 0.0
        yp, ys, _ = predict_with_scores(clf, X_te)
        metrics = compute_binary_metrics(y_te, yp, ys)
        assert metrics["attack_f1"] > 0.90
        assert metrics["roc_auc"] > 0.95

    dt, _, _ = fit_timed("dt", X_tr, y_tr, seed=42, n_jobs=1)
    elig = select_paired_eligible_attacks(dt, X_te, dt, X_te, y_te, n_samples=3, seed=42)
    assert len(elig) == 3

    # Fast smoke check on ZOO + Boundary + HopSkipJump + Sign-OPT with tiny budget
    for atk in ("zoo", "boundary", "hopskipjump", "sign_opt"):
        ovr = {"max_iter": 3}
        if atk == "sign_opt":
            ovr.update({"query_limit": 50, "num_trial": 5, "k": 10})
        elif atk == "hopskipjump":
            ovr.update({"max_eval": 50, "init_eval": 10, "init_size": 20})
        elif atk == "boundary":
            ovr.update({"num_trial": 5, "sample_size": 5, "init_size": 20})
        res = run_evasion_attack(
            attack_name=atk,
            model=dt,
            model_name="dt",
            representation="refined",
            X_eval=X_te[elig],
            y_eval=y_te[elig],
            seed=42,
            max_iter=3,
            attack_overrides=ovr,
        )
        assert res.n_samples == 3
        assert res.n_initially_detected == 3
        assert 0.0 <= res.asr <= 1.0
        assert np.isfinite(res.X_adv).all()
