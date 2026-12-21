"""Threshold-aligned, constraint-enforcing, query-counting victim wrapper for Milestone 4.

Revised Mathematical Threat Model (`source_enclosing_dev_box`, no source-relative cap):
For each bound source sample `x_orig_phys`, the feasible interval for mutable
feature `j` is:

    lo_eff[j] = min(dev_min[j], x_orig_phys[j])
    hi_eff[j] = max(dev_max[j], x_orig_phys[j])

ART attacks optimize in normalized source-enclosing coordinates `u in [0, 1]^d_mutable`
anchored bit-exactly at `u_orig = float32((x_orig_mut - lo_eff) / (hi_eff - lo_eff))`:

    x_mut = clip(x_orig_mut + (clip(u, 0, 1) - float64(u_orig)) * (hi_eff - lo_eff),
                 lo_eff, hi_eff)

This guarantees that zero perturbation (`u == u_orig`) reproduces `x_orig_phys`
bit-for-bit (`delta_phys == 0.0`), even when `x_orig_phys` has coordinates outside
training `[dev_min, dev_max]`, while never allowing the attacker to extrapolate
further outside `[dev_min, dev_max]` than `x_orig_phys` itself.

Coordinate-Scaling & Physical-Feasibility Notes:
- ART attacks optimize in normalized `source_enclosing_dev_box` coordinates, whereas
  reported `dev_range`-normalized distances (`l2_norm_dev`, `linf_norm_dev`) scale
  physical deltas by `dev_range = dev_max - dev_min`. For out-of-range source
  coordinates, these two feature scalings differ; attacks do not minimize the
  reported `dev_range`-normalized distance or guarantee globally minimum distortion.
- No source-relative perturbation cap is imposed, and mathematically bounded sensor
  modifications do not demonstrate physical SWaT attack feasibility.

All immutable features (all discrete actuators under `sensor_only_bounded`,
constant training features, and correlation-dropped features) remain bit-exact
copies of `x_orig_phys` on every intermediate query and final output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class QueryBudgetExceeded(Exception):
    """Raised internally when a black-box attack reaches max_queries actual oracle evaluations."""


def compute_development_feature_bounds(
    X_dev: pd.DataFrame,
    feature_schema_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute physical [min, max] bounds strictly from the development partition."""
    schema_idx = feature_schema_df.set_index("feature_name")
    rows: list[dict[str, Any]] = []
    for col in X_dev.columns:
        vals = X_dev[col].to_numpy(dtype=np.float64)
        lb = float(np.nanmin(vals))
        ub = float(np.nanmax(vals))
        s_row = schema_idx.loc[col]
        rows.append({
            "feature_name": str(col),
            "semantic_type": str(s_row["semantic_type"]),
            "mutability": str(s_row["mutability"]),
            "dev_min": lb,
            "dev_max": ub,
            "dev_range": ub - lb,
            "is_constant_in_dev": bool((ub - lb) <= 0.0),
        })
    return pd.DataFrame(rows)


def resolve_mutable_feature_mask(
    all_feature_names: list[str],
    bounds_df: pd.DataFrame,
    threat_model_cfg: dict[str, Any],
    retained_features: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Resolve mutable feature names, integer indices, and dev [lb, ub] arrays.

    Only features matching the threat model's allowed semantic_type/mutability,
    having strictly positive development range (`dev_max > dev_min`), and (when
    `retained_features` is provided) actually retained by the frozen victim's
    preprocessor are included in the optimization subspace.
    """
    allowed_sem = set(threat_model_cfg["mutable_semantic_types"])
    allowed_mut = set(threat_model_cfg["mutable_mutability_values"])
    ret_set = set(retained_features) if retained_features is not None else None

    b_idx = bounds_df.set_index("feature_name")
    mut_names: list[str] = []
    mut_indices: list[int] = []
    lbs: list[float] = []
    ubs: list[float] = []

    for idx, fname in enumerate(all_feature_names):
        row = b_idx.loc[fname]
        if str(row["semantic_type"]) not in allowed_sem:
            continue
        if str(row["mutability"]) not in allowed_mut:
            continue
        if bool(row["is_constant_in_dev"]):
            continue
        if ret_set is not None and fname not in ret_set:
            continue
        mut_names.append(fname)
        mut_indices.append(idx)
        lbs.append(float(row["dev_min"]))
        ubs.append(float(row["dev_max"]))

    return (
        mut_names,
        np.asarray(mut_indices, dtype=int),
        np.asarray(lbs, dtype=np.float64),
        np.asarray(ubs, dtype=np.float64),
    )


def map_prob_to_threshold_aligned_scores(p_attack: np.ndarray, tau_deploy: float) -> np.ndarray:
    """Monotone piecewise-linear map p in [0, 1] -> [1 - q, q] with argmax == 1 iff p >= tau_deploy.

    Uses a 1e-6 float32-safe tie-break around 0.5 so exact equality `p == tau_deploy`
    maps to `q > 0.5` (`argmax == 1`), matching `predict_attack = (p_attack >= tau_deploy)`.
    """
    if not (0.0 < tau_deploy < 1.0):
        raise ValueError(f"tau_deploy must lie strictly in (0, 1), got {tau_deploy}")
    eps = 1e-6
    p = np.clip(np.asarray(p_attack, dtype=np.float64), 0.0, 1.0)
    q = np.where(
        p < tau_deploy,
        (0.5 - eps) * (p / tau_deploy),
        (0.5 + eps) + (0.5 - eps) * ((p - tau_deploy) / (1.0 - tau_deploy)),
    )
    q = np.clip(q, 0.0, 1.0)
    return np.column_stack([1.0 - q, q]).astype(np.float32)


def map_prob_to_hard_threshold_outputs(p_attack: np.ndarray, tau_deploy: float) -> np.ndarray:
    """Map raw probabilities to exact 2-class one-hot decisions at frozen tau_deploy."""
    p = np.asarray(p_attack, dtype=np.float64)
    is_att = p >= tau_deploy
    out = np.zeros((len(p), 2), dtype=np.float32)
    out[~is_att, 0] = 1.0
    out[is_att, 1] = 1.0
    return out


@dataclass
class AttemptQueryState:
    queries_used: int = 0
    budget_exhausted: bool = False
    n_intermediate_oob_clipped: int = 0
    first_evasion_query: int | None = None
    best_valid_u: np.ndarray | None = None
    best_valid_p_attack: float | None = None
    best_valid_l2_norm_dev: float = float("inf")


class FrozenSWaTVictimWrapper:
    """Query-counting, constraint-enforcing physical-space victim bound to one source row.

    Every attack-oracle query:
    1. Enforces hard budget `max_queries` (counts individual sample evaluations).
    2. Clips proposed `u` into `[0, 1]^d_mutable` (exact `source_enclosing_dev_box`
       bounds `[min(dev_min, x_orig), max(dev_max, x_orig)]`).
    3. Reconstructs the full 51-feature physical vector anchored bit-exactly at
       `x_orig` (`u == u_orig -> delta_phys == 0.0`) and keeping all immutable
       columns strictly unchanged.
    4. Applies the frozen preprocessor's exact column selection and StandardScaler
       parameters, then evaluates the frozen classifier and aligns outputs to `tau_deploy`.
    """

    def __init__(
        self,
        model: Any,
        preprocessor: Any,
        all_feature_names: list[str],
        mutable_indices: np.ndarray,
        lb_mut: np.ndarray,
        ub_mut: np.ndarray,
        tau_deploy: float,
        output_mode: str = "hard_threshold_aligned",
        max_queries: int = 2000,
    ) -> None:
        if output_mode not in ("hard_threshold_aligned", "continuous_threshold_aligned"):
            raise ValueError(f"Unsupported output_mode: {output_mode}")
        self.model = model
        self.preprocessor = preprocessor
        self.all_feature_names = list(all_feature_names)
        self.mutable_indices = np.asarray(mutable_indices, dtype=int)
        mut_set = set(self.mutable_indices.tolist())
        self.immutable_indices = np.asarray(
            [i for i in range(len(self.all_feature_names)) if i not in mut_set], dtype=int
        )
        self.lb_mut = np.asarray(lb_mut, dtype=np.float64)
        self.ub_mut = np.asarray(ub_mut, dtype=np.float64)
        self.span_mut = self.ub_mut - self.lb_mut
        if np.any(self.span_mut <= 0.0):
            raise ValueError("All mutable features must have strictly positive development range.")
        self.tau_deploy = float(tau_deploy)
        self.output_mode = output_mode
        self.max_queries = int(max_queries)

        # Precompute exact retained-feature indexing & scaler arrays from frozen preprocessor
        name_to_idx = {name: i for i, name in enumerate(self.all_feature_names)}
        self.retained_indices = np.asarray(
            [name_to_idx[c] for c in self.preprocessor.retained_features_], dtype=int
        )
        self.scaler_mean = np.asarray(self.preprocessor.scaler_.mean_, dtype=np.float64)
        self.scaler_scale = np.asarray(self.preprocessor.scaler_.scale_, dtype=np.float64)

        self._x_orig_phys: np.ndarray | None = None
        self._lo_eff: np.ndarray | None = None
        self._hi_eff: np.ndarray | None = None
        self._eff_span: np.ndarray | None = None
        self._u_orig_anchor: np.ndarray | None = None
        self.source_within_dev_mutable_bounds: bool = True
        self.n_oob_source_mutable_features: int = 0
        self.state = AttemptQueryState()

    def bind_source_sample(self, x_orig_phys: np.ndarray) -> np.ndarray:
        """Bind one physical source sample under `source_enclosing_dev_box` and return float32 u_orig."""
        x_arr = np.asarray(x_orig_phys, dtype=np.float64).reshape(-1)
        if len(x_arr) != len(self.all_feature_names):
            raise ValueError(f"Expected {len(self.all_feature_names)} physical features, got {len(x_arr)}")
        self._x_orig_phys = x_arr.copy()
        x_mut = x_arr[self.mutable_indices]

        oob_src = (x_mut < self.lb_mut) | (x_mut > self.ub_mut)
        self.n_oob_source_mutable_features = int(np.sum(oob_src))
        self.source_within_dev_mutable_bounds = bool(self.n_oob_source_mutable_features == 0)

        # Source-enclosing box: [min(dev_min, x_orig), max(dev_max, x_orig)]
        self._lo_eff = np.minimum(self.lb_mut, x_mut)
        self._hi_eff = np.maximum(self.ub_mut, x_mut)
        self._eff_span = self._hi_eff - self._lo_eff

        u0_f64 = (x_mut - self._lo_eff) / self._eff_span
        u0_f32 = np.clip(u0_f64, 0.0, 1.0).astype(np.float32)
        # Anchor reconstruction at exact float32 u0 so u == u0 -> delta_phys == 0.0 bit-for-bit
        self._u_orig_anchor = u0_f32.astype(np.float64)
        self.state = AttemptQueryState()
        return u0_f32

    def u_to_full_physical(self, u_batch: np.ndarray) -> tuple[np.ndarray, int]:
        """Map normalized u_batch (N, d_mut) -> exact physical matrix (N, D) within source-enclosing box."""
        assert self._x_orig_phys is not None, "bind_source_sample must be called before querying."
        assert self._lo_eff is not None and self._hi_eff is not None and self._eff_span is not None
        assert self._u_orig_anchor is not None

        u2 = np.atleast_2d(np.asarray(u_batch, dtype=np.float64))
        oob_mask = (u2 < -1e-7) | (u2 > 1.0 + 1e-7)
        n_oob = int(np.any(oob_mask, axis=1).sum())
        u_clip = np.clip(u2, 0.0, 1.0)

        x_full = np.repeat(self._x_orig_phys[None, :], len(u_clip), axis=0)
        delta_u = u_clip - self._u_orig_anchor[None, :]
        x_mut_orig = self._x_orig_phys[self.mutable_indices]
        x_mut_prop = x_mut_orig[None, :] + delta_u * self._eff_span[None, :]
        x_mut_clipped = np.clip(x_mut_prop, self._lo_eff[None, :], self._hi_eff[None, :])
        # Guarantee bit-exact source value whenever delta_u == 0
        x_full[:, self.mutable_indices] = np.where(delta_u == 0.0, x_mut_orig[None, :], x_mut_clipped)
        return x_full, n_oob

    def predict_raw_prob_exact_preprocessor(self, x_full_phys: np.ndarray) -> np.ndarray:
        """Exact ground-truth probability via literal frozen preprocessor.transform(DataFrame)."""
        x2 = np.atleast_2d(np.asarray(x_full_phys, dtype=np.float64))
        df_phys = pd.DataFrame(x2, columns=self.all_feature_names)
        X_prep = self.preprocessor.transform(df_phys)
        return np.asarray(self.model.predict_proba(X_prep)[:, 1], dtype=np.float64)

    def _predict_raw_prob_fast(self, x_full_phys: np.ndarray) -> np.ndarray:
        """Exact vectorized equivalent of frozen preprocessor.transform on finite physical arrays."""
        X_ret = x_full_phys[:, self.retained_indices]
        X_scaled = (X_ret - self.scaler_mean[None, :]) / self.scaler_scale[None, :]
        return np.asarray(self.model.predict_proba(X_scaled)[:, 1], dtype=np.float64)

    def __call__(self, u_batch: np.ndarray) -> np.ndarray:
        """ART BlackBoxClassifier predict_fn callback with strict query accounting & budget cap."""
        u2 = np.atleast_2d(np.asarray(u_batch, dtype=np.float64))
        n_req = len(u2)
        remaining = self.max_queries - self.state.queries_used
        if remaining <= 0:
            self.state.budget_exhausted = True
            raise QueryBudgetExceeded(f"Query budget {self.max_queries} exhausted.")

        truncated = n_req > remaining
        u_eval = u2[:remaining] if truncated else u2
        x_full, n_oob = self.u_to_full_physical(u_eval)
        self.state.n_intermediate_oob_clipped += n_oob
        q_start = self.state.queries_used
        self.state.queries_used += len(u_eval)

        probs = self._predict_raw_prob_fast(x_full)

        # Track first valid evasion query index and lowest dev-range-normalized L2 evasion seen within budget
        assert self._x_orig_phys is not None
        u_clip = np.clip(u_eval, 0.0, 1.0)
        evaded = probs < self.tau_deploy
        if np.any(evaded):
            ev_idx = np.flatnonzero(evaded)
            if self.state.first_evasion_query is None:
                self.state.first_evasion_query = int(q_start + int(ev_idx[0]) + 1)
            delta_phys_mut = x_full[ev_idx][:, self.mutable_indices] - self._x_orig_phys[None, self.mutable_indices]
            delta_norm_dev = delta_phys_mut / self.span_mut[None, :]
            l2s = np.linalg.norm(delta_norm_dev, axis=1)
            best_local = int(np.argmin(l2s))
            cand_l2 = float(l2s[best_local])
            if cand_l2 < self.state.best_valid_l2_norm_dev:
                idx_g = int(ev_idx[best_local])
                self.state.best_valid_l2_norm_dev = cand_l2
                self.state.best_valid_u = u_clip[idx_g].copy()
                self.state.best_valid_p_attack = float(probs[idx_g])

        if truncated:
            self.state.budget_exhausted = True
            raise QueryBudgetExceeded(
                f"Query budget {self.max_queries} reached mid-batch ({n_req} requested, {remaining} evaluated)."
            )

        if self.output_mode == "continuous_threshold_aligned":
            return map_prob_to_threshold_aligned_scores(probs, self.tau_deploy)
        return map_prob_to_hard_threshold_outputs(probs, self.tau_deploy)
