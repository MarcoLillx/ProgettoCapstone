"""Classifier factory and Feature-token Transformer implementation.

[C2] Transformer early stopping uses inner grouped validation split from
     outer-training groups only. The outer validation group is never visible.
[C5] XGBoost scale_pos_weight is computed per fold from training labels.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """[C5] Compute scale_pos_weight from a specific training fold's labels."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    if n_pos == 0:
        logger.warning("No positive samples in training fold; scale_pos_weight=1.0")
        return 1.0
    return n_neg / n_pos


def get_classifier(
    model_name: str,
    seed: int = 42,
    scale_pos_weight: float | None = None,
    model_cfg_params: dict | None = None,
) -> Any:
    """Factory function returning a classifier instance.

    Parameters
    ----------
    model_name : str
        One of: LogReg, DT, RF, XGB, FeatureTokenTransformer.
    seed : int
        Random seed for reproducibility.
    scale_pos_weight : float | None
        [C5] Per-fold class weight for XGB. Ignored for other classifiers.
    model_cfg_params : dict | None
        Classifier-specific parameters from model.yaml.
    """
    params = model_cfg_params or {}

    if model_name == "LogReg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 2000),
            class_weight=params.get("class_weight", "balanced"),
            solver=params.get("solver", "lbfgs"),
            random_state=seed,
        )

    elif model_name == "DT":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", 15),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=params.get("class_weight", "balanced"),
            random_state=seed,
        )

    elif model_name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=params.get("class_weight", "balanced"),
            n_jobs=params.get("n_jobs", -1),
            random_state=seed,
        )

    elif model_name == "XGB":
        from xgboost import XGBClassifier
        assert scale_pos_weight is not None, (
            "[C5] scale_pos_weight must be provided per fold for XGBoost"
        )
        return XGBClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 6),
            learning_rate=params.get("learning_rate", 0.1),
            reg_lambda=params.get("reg_lambda", 1.0),
            eval_metric=params.get("eval_metric", "logloss"),
            n_jobs=params.get("n_jobs", -1),
            random_state=seed,
            scale_pos_weight=scale_pos_weight,
        )

    elif model_name == "FeatureTokenTransformer":
        return FeatureTokenTransformerClassifier(
            d_model=params.get("d_model", 64),
            n_heads=params.get("n_heads", 4),
            n_layers=params.get("n_layers", 2),
            dropout=params.get("dropout", 0.1),
            lr=params.get("lr", 1e-3),
            batch_size=params.get("batch_size", 512),
            max_epochs=params.get("max_epochs", 100),
            patience=params.get("patience", 10),
            seed=seed,
        )

    else:
        raise ValueError(f"Unknown classifier: {model_name}")


# ── Feature-Token Transformer ────────────────────────────────────────────────

class FeatureTokenTransformerClassifier:
    """Sklearn-compatible Feature-token Transformer classifier.

    [C2] Early stopping uses an inner grouped validation split drawn from
    the outer-training continuity groups. The outer validation group is
    never used for early stopping.

    Architecture:
    - Each scalar feature x_i is linearly projected into d_model dimensions
      with a per-feature identity embedding.
    - n_layers multi-head self-attention blocks with LayerNorm, GELU FF,
      residual connections, and dropout.
    - Mean-pooling across feature tokens → linear classification head.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 512,
        max_epochs: int = 100,
        patience: int = 10,
        seed: int = 42,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

        self.model_ = None
        self.training_history_: list[dict] = []
        self.stopped_epoch_: int = -1
        self.best_epoch_: int = max_epochs
        self.n_features_: int = -1
        self._device = "cpu"

    def _build_model(self, n_features: int):
        """Build the PyTorch model."""
        import torch
        import torch.nn as nn

        class _FeatureTokenNet(nn.Module):
            def __init__(self, n_features, d_model, n_heads, n_layers, dropout):
                super().__init__()
                self.n_features = n_features
                self.d_model = d_model

                # Per-feature linear tokenization: x_i -> x_i * w_i + b_i + p_i
                self.feature_weights = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
                self.feature_biases = nn.Parameter(torch.zeros(n_features, d_model))
                self.feature_positions = nn.Parameter(torch.randn(n_features, d_model) * 0.02)

                # Transformer encoder layers
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                    dropout=dropout, activation="gelu", batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

                # Classification head
                self.classifier = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, 1),
                )

            def forward(self, x):
                # x: (batch, n_features)
                # Tokenize: (batch, n_features, d_model)
                tokens = (x.unsqueeze(-1) * self.feature_weights.unsqueeze(0)
                          + self.feature_biases.unsqueeze(0)
                          + self.feature_positions.unsqueeze(0))

                # Self-attention
                tokens = self.encoder(tokens)  # (batch, n_features, d_model)

                # Mean-pool across feature tokens
                pooled = tokens.mean(dim=1)  # (batch, d_model)

                # Classify
                return self.classifier(pooled).squeeze(-1)  # (batch,)

        return _FeatureTokenNet(n_features, self.d_model, self.n_heads, self.n_layers, self.dropout)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        inner_val_X: np.ndarray | None = None,
        inner_val_y: np.ndarray | None = None,
    ) -> "FeatureTokenTransformerClassifier":
        """Fit the Transformer on training data.

        [C2] If inner_val_X/inner_val_y are provided, early stopping uses them.
        These must come from inner grouped CV, NOT the outer validation group.

        Parameters
        ----------
        X_train : np.ndarray
            Training features (preprocessed).
        y_train : np.ndarray
            Training labels.
        inner_val_X : np.ndarray | None
            Inner validation features for early stopping (from outer-training groups).
        inner_val_y : np.ndarray | None
            Inner validation labels for early stopping.
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # Seed everything for determinism
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._device == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.n_features_ = X_train.shape[1]
        self.model_ = self._build_model(self.n_features_)
        self.model_.to(self._device)

        # Compute class weight for loss
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=self._device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        # Training data (keep tensor on CPU, move mini-batches to device)
        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        train_ds = TensorDataset(X_t, y_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(self.seed))

        # Inner validation data for early stopping (batched to avoid VRAM spikes)
        has_inner_val = inner_val_X is not None and inner_val_y is not None
        val_loader = None
        if has_inner_val:
            X_v = torch.tensor(inner_val_X, dtype=torch.float32)
            y_v = torch.tensor(inner_val_y, dtype=torch.float32)
            val_loader = DataLoader(TensorDataset(X_v, y_v), batch_size=2048, shuffle=False)

        self.training_history_ = []
        self.stopped_epoch_ = -1
        self.best_epoch_ = self.max_epochs
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.max_epochs):
            # Training
            self.model_.train()
            total_loss = 0.0
            n_batches = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)
                optimizer.zero_grad()
                logits = self.model_(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            train_loss = total_loss / max(n_batches, 1)
            epoch_record = {"epoch": epoch, "train_loss": train_loss}

            # Inner validation (early stopping)
            if has_inner_val and val_loader is not None:
                self.model_.eval()
                val_loss_sum = 0.0
                val_count = 0
                with torch.no_grad():
                    for X_vb, y_vb in val_loader:
                        X_vb = X_vb.to(self._device)
                        y_vb = y_vb.to(self._device)
                        vb_logits = self.model_(X_vb)
                        vb_loss = criterion(vb_logits, y_vb).item()
                        val_loss_sum += vb_loss * len(y_vb)
                        val_count += len(y_vb)
                val_loss = val_loss_sum / max(val_count, 1)
                epoch_record["inner_val_loss"] = val_loss

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.best_epoch_ = epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        self.stopped_epoch_ = epoch
                        self.training_history_.append(epoch_record)
                        logger.info("Early stopping at epoch %d (best_epoch=%d, inner val loss: %.4f)",
                                    epoch + 1, self.best_epoch_, best_val_loss)
                        break

            self.training_history_.append(epoch_record)

            # Log progress every epoch
            if has_inner_val:
                logger.info("  Transformer epoch %d/%d: train_loss=%.4f inner_val_loss=%.4f (patience=%d/%d)",
                            epoch + 1, self.max_epochs, train_loss, val_loss, patience_counter, self.patience)
            else:
                logger.info("  Transformer epoch %d/%d: train_loss=%.4f",
                            epoch + 1, self.max_epochs, train_loss)

        # Restore best model if early stopping was used
        if has_inner_val and best_state is not None:
            self.model_.load_state_dict({k: v.to(self._device) for k, v in best_state.items()})

        if self.stopped_epoch_ == -1:
            self.stopped_epoch_ = self.max_epochs - 1

        self.model_.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for the positive class.

        Returns
        -------
        np.ndarray
            Array of shape (n_samples, 2) with [P(0), P(1)] columns.
        """
        import torch

        assert self.model_ is not None, "Model must be fitted before predict_proba."

        self.model_.eval()
        n_samples = len(X)
        probs_chunks = []
        eval_batch_size = 4096

        with torch.no_grad():
            for start in range(0, n_samples, eval_batch_size):
                end = min(start + eval_batch_size, n_samples)
                X_b = torch.tensor(X[start:end], dtype=torch.float32, device=self._device)
                logits = self.model_(X_b)
                probs_chunks.append(torch.sigmoid(logits).cpu().numpy())

        probs_pos = np.concatenate(probs_chunks) if probs_chunks else np.array([], dtype=float)
        probs_neg = 1.0 - probs_pos
        return np.column_stack([probs_neg, probs_pos])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels using a given threshold."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)

    def get_training_history(self) -> list[dict]:
        """Return the full training history for persistence [C9]."""
        return self.training_history_

    def save_state(self, path: str) -> None:
        """Save model state dict to a .pt file."""
        import torch
        if self.model_ is not None:
            torch.save({
                "model_state_dict": self.model_.state_dict(),
                "n_features": self.n_features_,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "dropout": self.dropout,
                "stopped_epoch": self.stopped_epoch_,
            }, path)

    def load_state(self, path: str) -> None:
        """Load model state dict from a .pt file."""
        import torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(path, map_location=self._device, weights_only=False)
        self.n_features_ = checkpoint["n_features"]
        self.d_model = checkpoint["d_model"]
        self.n_heads = checkpoint["n_heads"]
        self.n_layers = checkpoint["n_layers"]
        self.dropout = checkpoint["dropout"]
        self.stopped_epoch_ = checkpoint["stopped_epoch"]
        self.model_ = self._build_model(self.n_features_)
        self.model_.load_state_dict(checkpoint["model_state_dict"])
        self.model_.to(self._device)
        self.model_.eval()


def fit_transformer_with_grouped_es_and_refit(
    X_es_train: np.ndarray,
    y_es_train: np.ndarray,
    X_es_val: np.ndarray,
    y_es_val: np.ndarray,
    X_full_train: np.ndarray,
    y_full_train: np.ndarray,
    model_cfg_params: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[FeatureTokenTransformerClassifier, dict[str, Any]]:
    """Fair two-stage Transformer training protocol:
    1. Select epoch count (`best_epoch_`) via grouped early stopping strictly
       inside the training partition (`X_es_train` vs held-out training group `X_es_val`).
    2. Refit a fresh FeatureTokenTransformer on 100% of `X_full_train` for exactly
       `best_epoch_` epochs so the final model trains on the exact same rows and
       preprocessed features as classical models (LogReg, DT, RF, XGB).
    """
    params = dict(model_cfg_params or {})

    clf_es = get_classifier("FeatureTokenTransformer", seed=seed, model_cfg_params=params)
    clf_es.fit(X_es_train, y_es_train, inner_val_X=X_es_val, inner_val_y=y_es_val)
    selected_epochs = max(1, int(clf_es.best_epoch_))
    es_history = clf_es.get_training_history()

    refit_params = dict(params)
    refit_params["max_epochs"] = selected_epochs
    clf_full = get_classifier("FeatureTokenTransformer", seed=seed, model_cfg_params=refit_params)
    clf_full.fit(X_full_train, y_full_train)
    clf_full.best_epoch_ = selected_epochs

    meta = {
        "selected_best_epoch": selected_epochs,
        "es_stopped_epoch": int(clf_es.stopped_epoch_),
        "es_history": es_history,
        "refit_history": clf_full.get_training_history(),
    }
    return clf_full, meta
