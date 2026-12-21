"""Regression tests for Milestone 4 — exact source reconstruction (including OOB),
separate constraint audits, threshold alignment, query accounting, explicit outcomes,
Sign-OPT ART 1.20.1 compatibility, and Wilson CIs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from ml_extension.adversarial.attacks import _classify_outcome_status, _import_art_components, run_single_evasion_attempt
from ml_extension.adversarial.milestone4_pilot import _load_partition_episode_metadata_filtered, wilson_ci_95
from ml_extension.adversarial.sampling import select_episode_balanced_tp_samples
from ml_extension.adversarial.victim_wrapper import (
    FrozenSWaTVictimWrapper,
    QueryBudgetExceeded,
    compute_development_feature_bounds,
    map_prob_to_hard_threshold_outputs,
    map_prob_to_threshold_aligned_scores,
    resolve_mutable_feature_mask,
)
from ml_extension.models.preprocessing import FoldLocalPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _AlwaysAttackModel:
    """Dummy binary classifier that always outputs p_attack = 0.99 (forces init failure)."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 0.01), np.full(n, 0.99)])


def test_threshold_alignment_exact_for_non_default_taus() -> None:
    """Both continuous (ZOO) and hard (decision-based) wrappers must align identically with tau_deploy."""
    for tau in (0.0939, 0.2050, 0.5943, 0.8580, 0.9887):
        probs = np.array([0.0, tau - 1e-6, tau, tau + 1e-6, 1.0], dtype=np.float64)
        expected_pred = (probs >= tau).astype(int)

        cont_scores = map_prob_to_threshold_aligned_scores(probs, tau)
        hard_scores = map_prob_to_hard_threshold_outputs(probs, tau)

        assert cont_scores.shape == (5, 2)
        assert hard_scores.shape == (5, 2)
        assert np.allclose(cont_scores.sum(axis=1), 1.0, atol=1e-6)
        assert np.array_equal(np.argmax(cont_scores, axis=1), expected_pred)
        assert np.array_equal(np.argmax(hard_scores, axis=1), expected_pred)
        assert np.all(np.diff(cont_scores[:, 1]) > 0.0)


def test_episode_balanced_tp_sampling_deterministic_and_pure_tp() -> None:
    """Sampling must select ONLY TP attack rows (y_true==1 & p>=tau), balanced across episodes."""
    df_preds = pd.DataFrame({
        "sample_id": [f"s{i:02d}" for i in range(12)],
        "y_true": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "y_prob": [0.99, 0.10, 0.95, 0.92, 0.91, 0.90, 0.20, 0.88, 0.87, 0.86, 0.85, 0.84],
    })
    ep_ids = ["None", "None", "EP_1", "EP_1", "EP_1", "EP_1", "EP_1", "EP_2", "EP_2", "EP_3", "EP_3", "EP_3"]

    sel1, st1 = select_episode_balanced_tp_samples(df_preds, ep_ids, tau_deploy=0.80, max_samples=5, seed=42)
    sel2, _ = select_episode_balanced_tp_samples(df_preds, ep_ids, tau_deploy=0.80, max_samples=5, seed=42)

    assert sel1["sample_id"].tolist() == sel2["sample_id"].tolist()
    assert st1["n_eligible_tp"] == 9
    assert st1["n_selected"] == 5
    assert st1["n_selected_episodes"] == 3
    assert set(sel1["episode_id"].unique()) == {"EP_1", "EP_2", "EP_3"}
    assert "s00" not in sel1["sample_id"].tolist()
    assert "s06" not in sel1["sample_id"].tolist()


def _make_synthetic_physical_pipeline(feature_config: str = "refined_physical"):
    rng = np.random.default_rng(7)
    n = 120
    y = np.array([0] * 80 + [1] * 40, dtype=int)
    s1 = y * 4.0 + rng.normal(0.0, 0.5, size=n)
    s2 = s1 * 1.5 + 2.0  # correlated with s1 -> dropped in refined_physical
    s3 = y * -3.0 + rng.normal(10.0, 0.8, size=n)
    s4 = rng.normal(50.0, 5.0, size=n)
    a1 = np.where(y == 1, 2, 1)
    a2 = np.ones(n, dtype=int)  # constant actuator -> dropped by VarianceThreshold

    X_df = pd.DataFrame({"S1": s1, "S2": s2, "S3": s3, "S4": s4, "A1": a1, "A2": a2})
    schema_df = pd.DataFrame([
        {"feature_name": "S1", "semantic_type": "physical_continuous", "mutability": "spoofable"},
        {"feature_name": "S2", "semantic_type": "physical_continuous", "mutability": "spoofable"},
        {"feature_name": "S3", "semantic_type": "physical_continuous", "mutability": "spoofable"},
        {"feature_name": "S4", "semantic_type": "physical_continuous", "mutability": "spoofable"},
        {"feature_name": "A1", "semantic_type": "discrete_actuator", "mutability": "controllable"},
        {"feature_name": "A2", "semantic_type": "discrete_actuator", "mutability": "controllable"},
    ])
    prep = FoldLocalPreprocessor(
        feature_config=feature_config, correlation_threshold=0.98, correlation_method="pearson"
    ).fit(X_df)
    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42).fit(prep.transform(X_df), y)
    bounds_df = compute_development_feature_bounds(X_df, schema_df)
    return X_df, y, prep, clf, bounds_df


def test_exact_source_reconstruction_including_out_of_range_and_budget() -> None:
    """Zero perturbation must reproduce x_orig bit-for-bit even when x_orig lies outside dev [min, max]."""
    X_df, _, prep, clf, bounds_df = _make_synthetic_physical_pipeline("refined_physical")
    tm_sensor = {
        "mutable_semantic_types": ["physical_continuous"],
        "mutable_mutability_values": ["spoofable"],
    }
    mut_names, mut_idx, lb, ub = resolve_mutable_feature_mask(
        list(X_df.columns), bounds_df, tm_sensor, retained_features=list(prep.retained_features_)
    )
    assert mut_names == ["S1", "S3", "S4"]

    wrapper = FrozenSWaTVictimWrapper(
        model=clf,
        preprocessor=prep,
        all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx,
        lb_mut=lb,
        ub_mut=ub,
        tau_deploy=0.75,
        output_mode="continuous_threshold_aligned",
        max_queries=5,
    )
    # Construct an attack source row with TWO mutable sensors outside dev [lb, ub]
    x_oob = X_df.iloc[-1].to_numpy(dtype=np.float64).copy()
    x_oob[0] = ub[0] + 5.0  # S1 above dev_max
    x_oob[2] = lb[1] - 4.0  # S3 below dev_min
    x_oob[1] = 999.0        # S2 immutable (dropped by correlation)

    u0 = wrapper.bind_source_sample(x_oob)
    assert wrapper.source_within_dev_mutable_bounds is False
    assert wrapper.n_oob_source_mutable_features == 2

    # Zero perturbation (u == u0) MUST reproduce x_oob BIT-FOR-BIT EXACT
    x_recon, n_oob_clip = wrapper.u_to_full_physical(u0.reshape(1, -1))
    assert n_oob_clip == 0
    assert np.array_equal(x_recon[0], x_oob), f"Zero perturbation drift: {x_recon[0] - x_oob}"

    # Wildly out-of-bounds u -> clipped to source_enclosing_dev_box [min(dev, x_oob), max(dev, x_oob)],
    # never extrapolating further outside, and preserving all immutable columns (S2, A1, A2) bit-exact
    u_wild = np.array([[-5.0, 0.5, 9.0], [0.2, 0.3, 0.4]], dtype=np.float64)
    x_full, n_oob = wrapper.u_to_full_physical(u_wild)
    assert n_oob == 1
    assert np.all(x_full[:, 1] == x_oob[1])  # S2 immutable preserved
    assert np.all(x_full[:, 4] == x_oob[4])  # A1 actuator preserved
    assert np.all(x_full[:, 5] == x_oob[5])  # A2 actuator preserved
    assert np.all(x_full[:, mut_idx] >= np.minimum(lb, x_oob[mut_idx]) - 1e-12)
    assert np.all(x_full[:, mut_idx] <= np.maximum(ub, x_oob[mut_idx]) + 1e-12)

    p_exact = wrapper.predict_raw_prob_exact_preprocessor(x_full)
    p_fast = wrapper._predict_raw_prob_fast(x_full)
    assert np.allclose(p_exact, p_fast, atol=1e-12)

    # Hard query budget enforcement (max_queries = 5)
    _ = wrapper(np.full((3, 3), 0.5))
    assert wrapper.state.queries_used == 3
    with pytest.raises(QueryBudgetExceeded):
        _ = wrapper(np.full((4, 3), 0.5))
    assert wrapper.state.queries_used == 5
    assert wrapper.state.budget_exhausted is True


def test_explicit_outcome_taxonomy_and_wilson_ci() -> None:
    """Verify mutually exclusive outcome labels (including error_after_valid_evasion) and Wilson CIs."""
    assert _classify_outcome_status(True, False, False, "") == "success"
    assert _classify_outcome_status(True, False, True, "") == "success_before_budget_exhaustion"
    assert _classify_outcome_status(True, False, False, "RuntimeError: mid-run crash") == "error_after_valid_evasion"
    assert _classify_outcome_status(True, False, True, "RuntimeError: crash") == "error_after_valid_evasion"
    assert _classify_outcome_status(False, True, False, "") == "init_failed"
    assert _classify_outcome_status(False, False, True, "") == "budget_exhausted_no_evasion"
    assert _classify_outcome_status(False, False, False, "") == "unsuccessful_search"
    assert _classify_outcome_status(False, False, False, "RuntimeError: boom") == "error"

    lo0, hi0 = wilson_ci_95(0, 5)
    lo5, hi5 = wilson_ci_95(5, 5)
    assert lo0 == 0.0 and 0.40 < hi0 < 0.46
    assert 0.54 < lo5 < 0.60 and hi5 == 1.0
    assert wilson_ci_95(0, 0) == (None, None)


def test_unexpected_exception_after_valid_evasion_not_classified_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception after a valid evasion must be recorded as error_after_valid_evasion, not success."""
    X_df, _, prep, clf, bounds_df = _make_synthetic_physical_pipeline("full_physical")
    tm_sensor = {"mutable_semantic_types": ["physical_continuous"], "mutable_mutability_values": ["spoofable"]}
    _, mut_idx, lb, ub = resolve_mutable_feature_mask(
        list(X_df.columns), bounds_df, tm_sensor, retained_features=list(prep.retained_features_)
    )
    wrapper = FrozenSWaTVictimWrapper(
        model=clf, preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode="hard_threshold_aligned", max_queries=50,
    )
    x_orig = X_df.iloc[-1].to_numpy(dtype=np.float64)
    x_normal_u = np.clip((X_df.iloc[0].to_numpy(dtype=np.float64)[mut_idx] - lb) / (ub - lb), 0.0, 1.0)

    class _CrashingBoundary:
        def __init__(self, estimator, **kwargs):
            self.estimator = estimator

        def _init_sample(self, *args, **kwargs):
            return None

        def generate(self, x):
            # Query a valid normal point first so wrapper records a valid evasion, then crash
            self.estimator.predict(x_normal_u.reshape(1, -1).astype(np.float32))
            raise RuntimeError("Simulated mid-attack failure")

    BlackBoxClassifier, ZooAttack, HopSkipJump, _, SignOPTAttack, art_ver = _import_art_components()
    monkeypatch.setattr(
        "ml_extension.adversarial.attacks._import_art_components",
        lambda: (BlackBoxClassifier, ZooAttack, HopSkipJump, _CrashingBoundary, SignOPTAttack, art_ver),
    )

    res = run_single_evasion_attempt(
        attack_name="Boundary", wrapper=wrapper, x_orig_phys=x_orig,
        bounds_df_lb=bounds_df["dev_min"].to_numpy(), bounds_df_ub=bounds_df["dev_max"].to_numpy(),
        actuator_indices=np.array([4, 5], dtype=int), attack_params_cfg={}, seed=42,
    )
    assert "RuntimeError: Simulated mid-attack failure" in res["error_note"]
    assert res["outcome_status"] == "error_after_valid_evasion"
    assert res["success"] is False
    assert res["art_returned_evasion"] is False
    assert res["valid_evasion_observed_before_error"] is True
    assert res["p_adv"] < 0.70 and res["first_evasion_query"] == 1


def test_metadata_helper_predicate_pushdown_excludes_final_test(tmp_path: Path) -> None:
    """Parquet metadata helper must filter strictly to allowed continuity groups."""
    pq_path = tmp_path / "mini_canonical.parquet"
    df = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3"],
        "attack_episode_id": ["EP_22", "EP_24", "EP_30"],
        "continuity_group": ["SWAT15_CG_06", "SWAT15_CG_06", "SWAT15_CG_07"],
    })
    df.to_parquet(pq_path, index=False)
    sub = _load_partition_episode_metadata_filtered(pq_path, {"s1", "s2"}, {"SWAT15_CG_06"})
    assert list(sub.index) == ["s1", "s2"]
    assert "SWAT15_CG_07" not in set(sub["continuity_group"].tolist())


def test_sign_opt_compatibility_workaround_and_explicit_init_failure() -> None:
    """Verify ART 1.20.1 SignOPTAttack.generate() rejects nb_classes==2, while our _attack workaround
    evades a separable binary model and explicitly detects init_failed on an un-evadable model."""
    BlackBoxClassifier, _, _, _, SignOPTAttack, _ = _import_art_components()
    X_df, _, prep, clf, bounds_df = _make_synthetic_physical_pipeline("full_physical")
    tm_sensor = {"mutable_semantic_types": ["physical_continuous"], "mutable_mutability_values": ["spoofable"]}
    _, mut_idx, lb, ub = resolve_mutable_feature_mask(
        list(X_df.columns), bounds_df, tm_sensor, retained_features=list(prep.retained_features_)
    )

    # 1. Confirm ART 1.20.1 generate() indeed raises ValueError on nb_classes==2
    w_check = FrozenSWaTVictimWrapper(
        model=clf, preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode="hard_threshold_aligned", max_queries=50,
    )
    x_orig = X_df.iloc[-1].to_numpy(dtype=np.float64)
    u0 = w_check.bind_source_sample(x_orig)
    bb = BlackBoxClassifier(predict_fn=w_check, input_shape=(len(u0),), nb_classes=2, clip_values=(0.0, 1.0))
    atk_raw = SignOPTAttack(estimator=bb, targeted=False, num_trial=5, max_iter=5, query_limit=50, k=4, verbose=False)
    with pytest.raises(ValueError, match="binary classification"):
        atk_raw.generate(x=u0.reshape(1, -1))

    # 2. Confirm our runner succeeds on separable binary model with exact threshold alignment & query separation
    w_ok = FrozenSWaTVictimWrapper(
        model=clf, preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode="hard_threshold_aligned", max_queries=300,
    )
    res_ok = run_single_evasion_attempt(
        attack_name="Sign-OPT", wrapper=w_ok, x_orig_phys=x_orig,
        bounds_df_lb=bounds_df["dev_min"].to_numpy(), bounds_df_ub=bounds_df["dev_max"].to_numpy(),
        actuator_indices=np.array([4, 5], dtype=int),
        attack_params_cfg={"Sign-OPT": {"max_iter": 25, "query_limit": 300, "k": 8, "num_trial": 25}},
        seed=42,
    )
    assert res_ok["success"] is True
    assert res_ok["pred_adv"] == 0 and res_ok["p_adv"] < 0.70
    assert res_ok["outcome_status"] in ("success", "success_before_budget_exhaustion")
    assert res_ok["first_evasion_query"] is not None and 1 <= res_ok["first_evasion_query"] <= res_ok["attack_oracle_queries"]
    assert res_ok["clean_verification_queries"] == 1 and res_ok["final_verification_queries"] >= 1
    assert res_ok["immutable_preserved"] is True and res_ok["all_actuators_preserved"] is True

    # 3. Confirm explicit init_failed + ZERO physical perturbation on an OOB source against AlwaysAttackModel
    x_oob = x_orig.copy()
    x_oob[0] = ub[0] + 6.0  # out-of-range S1
    w_fail = FrozenSWaTVictimWrapper(
        model=_AlwaysAttackModel(), preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode="hard_threshold_aligned", max_queries=100,
    )
    res_fail = run_single_evasion_attempt(
        attack_name="Sign-OPT", wrapper=w_fail, x_orig_phys=x_oob,
        bounds_df_lb=bounds_df["dev_min"].to_numpy(), bounds_df_ub=bounds_df["dev_max"].to_numpy(),
        actuator_indices=np.array([4, 5], dtype=int),
        attack_params_cfg={"Sign-OPT": {"max_iter": 10, "query_limit": 100, "k": 6, "num_trial": 10}},
        seed=42,
    )
    assert res_fail["success"] is False
    assert res_fail["init_failed"] is True
    assert res_fail["outcome_status"] == "init_failed"
    assert res_fail["l2_phys"] == 0.0 and res_fail["l2_norm_dev"] == 0.0 and res_fail["l0_phys"] == 0
    assert res_fail["source_within_dev_mutable_bounds"] is False
    assert res_fail["mutable_within_effective_bounds"] is True
    assert res_fail["mutable_within_dev_bounds"] is False


@pytest.mark.parametrize("attack_name", ["ZOO", "HopSkipJump", "Boundary", "Sign-OPT"])
def test_all_four_art_attacks_oob_source_exact_zero_and_constraints(attack_name: str) -> None:
    """End-to-end check on an OOB source row for all 4 ART attacks (constraints, outcomes, zero-drift)."""
    X_df, _, prep, clf, bounds_df = _make_synthetic_physical_pipeline("full_physical")
    tm_sensor = {"mutable_semantic_types": ["physical_continuous"], "mutable_mutability_values": ["spoofable"]}
    _, mut_idx, lb, ub = resolve_mutable_feature_mask(
        list(X_df.columns), bounds_df, tm_sensor, retained_features=list(prep.retained_features_)
    )
    out_mode = "continuous_threshold_aligned" if attack_name == "ZOO" else "hard_threshold_aligned"

    # Part A: AlwaysAttackModel on an OOB row -> must fail cleanly with l2_phys == 0.0 & l2_norm_dev == 0.0
    x_oob = X_df.iloc[-1].to_numpy(dtype=np.float64).copy()
    x_oob[0] = ub[0] + 5.0
    w_const = FrozenSWaTVictimWrapper(
        model=_AlwaysAttackModel(), preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode=out_mode, max_queries=80,
    )
    res_f = run_single_evasion_attempt(
        attack_name=attack_name, wrapper=w_const, x_orig_phys=x_oob,
        bounds_df_lb=bounds_df["dev_min"].to_numpy(), bounds_df_ub=bounds_df["dev_max"].to_numpy(),
        actuator_indices=np.array([4, 5], dtype=int),
        attack_params_cfg={
            "ZOO": {"max_iter": 5, "binary_search_steps": 1, "initial_const": 1.0, "nb_parallel_max": 2},
            "HopSkipJump": {"max_iter": 3, "max_eval": 15, "init_eval": 5, "init_size": 10},
            "Boundary": {"max_iter": 10, "init_size": 10, "num_trial": 5, "sample_size": 5},
            "Sign-OPT": {"max_iter": 5, "query_limit": 80, "k": 4, "num_trial": 10},
        },
        seed=42,
    )
    assert res_f["success"] is False
    assert res_f["attack_oracle_queries"] <= 80
    assert res_f["mutable_within_effective_bounds"] is True
    assert res_f["immutable_preserved"] is True and res_f["all_actuators_preserved"] is True
    assert (res_f["l2_norm_dev"] == 0.0) == (res_f["l2_phys"] == 0.0)
    if attack_name in ("HopSkipJump", "Boundary", "Sign-OPT"):
        assert res_f["init_failed"] is True
        assert res_f["outcome_status"] == "init_failed"
        assert res_f["l2_phys"] == 0.0

    # Part B: Separable LogisticRegression on OOB row -> valid bounded attempt within budget
    w_sep = FrozenSWaTVictimWrapper(
        model=clf, preprocessor=prep, all_feature_names=list(X_df.columns),
        mutable_indices=mut_idx, lb_mut=lb, ub_mut=ub, tau_deploy=0.70,
        output_mode=out_mode, max_queries=250,
    )
    res_s = run_single_evasion_attempt(
        attack_name=attack_name, wrapper=w_sep, x_orig_phys=x_oob,
        bounds_df_lb=bounds_df["dev_min"].to_numpy(), bounds_df_ub=bounds_df["dev_max"].to_numpy(),
        actuator_indices=np.array([4, 5], dtype=int),
        attack_params_cfg={
            "ZOO": {"max_iter": 15, "binary_search_steps": 1, "initial_const": 1.0, "nb_parallel_max": 4},
            "HopSkipJump": {"max_iter": 5, "max_eval": 40, "init_eval": 10, "init_size": 20},
            "Boundary": {"max_iter": 25, "init_size": 20, "num_trial": 10, "sample_size": 10},
            "Sign-OPT": {"max_iter": 20, "query_limit": 250, "k": 8, "num_trial": 20},
        },
        seed=42,
    )
    assert res_s["error_note"] == ""
    assert res_s["attack_oracle_queries"] <= 250
    assert res_s["mutable_within_effective_bounds"] is True
    assert res_s["immutable_preserved"] is True and res_s["all_actuators_preserved"] is True
    assert (res_s["l2_norm_dev"] == 0.0) == (res_s["l2_phys"] == 0.0)


def test_milestone4_pilot_config_and_confidentiality() -> None:
    """Verify M4 corrected pilot config stays strictly on attack_validation and has zero confidential references."""
    cfg_p = PROJECT_ROOT / "configs" / "milestone_4_swat2015_pilot_v2_corrected.yaml"
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    assert cfg["evaluation_partition"] == "attack_validation"
    assert cfg["perturbation_domain_policy"] == "source_enclosing_dev_box"
    assert cfg["art_version_pinned"] == "1.20.1"
    assert cfg["query_budget"]["max_queries_per_attempt"] == 2000
    assert cfg["sampling"]["pilot_max_samples_per_victim"] == 5
    assert cfg["attacks"] == ["ZOO", "HopSkipJump", "Boundary", "Sign-OPT"]

    doc_pdf_pat = re.compile(r"doc[/\\]+[A-Za-z0-9_.-]+\.pdf", re.IGNORECASE)
    for root_dir in (PROJECT_ROOT / "ml_extension" / "adversarial", PROJECT_ROOT / "outputs" / "milestone_4"):
        if not root_dir.exists():
            continue
        for p in root_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() not in {".parquet", ".pyc", ".png", ".jpg", ".pdf", ".pkl", ".pt", ".zip"}:
                assert not doc_pdf_pat.search(p.read_text(encoding="utf-8", errors="ignore")), str(p)
