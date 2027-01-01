"""Stage 2 ART black-box evasion attacks and rigorous metric definitions."""

from framework.attacks.art_env import ensure_writable_art_home, wrap_art_estimator
from framework.attacks.evasion import (
    ALL_ATTACKS,
    AttackRunResult,
    run_evasion_attack,
    select_paired_eligible_attacks,
)
from framework.attacks.metrics import (
    compute_asr,
    compute_delta_f1,
    compute_evasion_masks,
    compute_paired_success_timing,
    compute_perturbation_norms,
)

__all__ = [
    "ALL_ATTACKS",
    "AttackRunResult",
    "ensure_writable_art_home",
    "wrap_art_estimator",
    "select_paired_eligible_attacks",
    "run_evasion_attack",
    "compute_evasion_masks",
    "compute_asr",
    "compute_delta_f1",
    "compute_perturbation_norms",
    "compute_paired_success_timing",
]
