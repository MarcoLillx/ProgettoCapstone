"""Stage 2 classical IDS models and evaluation utilities."""

from framework.models.classifiers import (
    PRIMARY_MODELS,
    REFERENCE_MODELS,
    build_classifier,
    fit_timed,
    predict_with_scores,
)
from framework.models.metrics import compute_binary_metrics, compute_subgroup_breakdown

__all__ = [
    "PRIMARY_MODELS",
    "REFERENCE_MODELS",
    "build_classifier",
    "fit_timed",
    "predict_with_scores",
    "compute_binary_metrics",
    "compute_subgroup_breakdown",
]
