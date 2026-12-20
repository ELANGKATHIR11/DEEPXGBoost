"""Standalone DEEPXGBoost estimators: Turbo and Micro-CPU presets (zero xgboost dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from .objectives import BaseObjective, HybridQuadLogCoshObjective, MSEObjective
from .tree import CompactHistTree, compute_bin_edges, quantize_features


class DeepXGBoostRegressor:
    """
    Standalone Physics-Informed, 2nd-Order Histogram Gradient Boosted Regressor.
    Zero dependency on `xgboost` — runs purely on NumPy + SciPy.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.09,
        max_depth: int = 5,
        max_bin: int = 128,
        min_child_weight: float = 6.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.80,
        reg_lambda: float = 3.0,
        reg_alpha: float = 0.5,
        gamma: float = 0.0,
        objective: Literal["quad_logcosh", "mse"] | BaseObjective = "quad_logcosh",
        alpha: float = 0.74,
        logcosh_gamma: float = 0.32,
        random_state: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.max_bin = int(max_bin)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.objective = objective
        self.alpha = float(alpha)
        self.logcosh_gamma = float(logcosh_gamma)
        self.random_state = int(random_state)

        self.base_score_: float = 0.0
        self.trees_: list[CompactHistTree] = []
        self.n_features_in_: int = 0

    def _resolve_objective(self) -> BaseObjective:
        if isinstance(self.objective, BaseObjective):
            return self.objective
        if self.objective == "mse":
            return MSEObjective()
        return HybridQuadLogCoshObjective(alpha=self.alpha, gamma=self.logcosh_gamma)

    def fit(self, X: np.ndarray, y: np.ndarray, base_margin: np.ndarray | None = None) -> "DeepXGBoostRegressor":
        X32 = np.asarray(X, dtype=np.float32)
        y32 = np.asarray(y, dtype=np.float32)
        n_samples, n_features = X32.shape
        self.n_features_in_ = n_features

        obj = self._resolve_objective()
        if base_margin is None:
            self.base_score_ = obj.init_score(y32)
            preds = np.full(n_samples, self.base_score_, dtype=np.float32)
        else:
            self.base_score_ = 0.0
            preds = np.asarray(base_margin, dtype=np.float32).copy()

        bin_edges = compute_bin_edges(X32, max_bin=self.max_bin)
        X_q = quantize_features(X32, bin_edges)

        rng = np.random.default_rng(self.random_state)
        n_sub = max(2, int(round(self.subsample * n_samples))) if self.subsample < 1.0 else n_samples
        n_col = max(1, int(round(self.colsample_bytree * n_features))) if self.colsample_bytree < 1.0 else n_features
        all_rows = np.arange(n_samples, dtype=np.int32)
        all_cols = np.arange(n_features, dtype=np.int32)

        self.trees_ = []
        lr = np.float32(self.learning_rate)
        for _ in range(self.n_estimators):
            grad, hess = obj.grad_hess(y32, preds)
            row_idx = rng.choice(all_rows, size=n_sub, replace=False) if n_sub < n_samples else all_rows
            col_idx = rng.choice(all_cols, size=n_col, replace=False) if n_col < n_features else all_cols

            tree = CompactHistTree.fit(
                X_q=X_q,
                grad=grad,
                hess=hess,
                bin_edges=bin_edges,
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                gamma=self.gamma,
                sample_indices=row_idx,
                feat_indices=col_idx,
            )
            preds += lr * tree.predict(X32)
            self.trees_.append(tree)

        return self

    def predict(self, X: np.ndarray, base_margin: np.ndarray | None = None) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        if base_margin is None:
            out = np.full(X32.shape[0], self.base_score_, dtype=np.float32)
        else:
            out = np.asarray(base_margin, dtype=np.float32).copy()
        lr = np.float32(self.learning_rate)
        for tree in self.trees_:
            out += lr * tree.predict(X32)
        return out

    @property
    def total_nodes_(self) -> int:
        return sum(t.n_nodes for t in self.trees_)

    def save(self, path: str | Path) -> None:
        """Saves model to a compact, pickle-free compressed NumPy .npz archive."""
        offsets = [0]
        feats, threshs, lefts, rights, vals = [], [], [], [], []
        for t in self.trees_:
            feats.append(t.feature)
            threshs.append(t.threshold)
            lefts.append(t.left)
            rights.append(t.right)
            vals.append(t.value)
            offsets.append(offsets[-1] + t.n_nodes)

        np.savez_compressed(
            str(path),
            meta=np.array([self.base_score_, self.learning_rate, self.n_features_in_], dtype=np.float32),
            offsets=np.asarray(offsets, dtype=np.int32),
            feature=np.concatenate(feats),
            threshold=np.concatenate(threshs),
            left=np.concatenate(lefts),
            right=np.concatenate(rights),
            value=np.concatenate(vals),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DeepXGBoostRegressor":
        """Loads a saved .npz model archive (zero pickle)."""
        data = np.load(str(path), allow_pickle=False)
        base_score, lr, n_feat = data["meta"].tolist()
        offsets = data["offsets"]
        feat = data["feature"]
        thresh = data["threshold"]
        left = data["left"]
        right = data["right"]
        val = data["value"]

        model = cls(n_estimators=len(offsets) - 1, learning_rate=float(lr))
        model.base_score_ = float(base_score)
        model.n_features_in_ = int(n_feat)
        model.trees_ = [
            CompactHistTree(
                feature=feat[offsets[i] : offsets[i + 1]],
                threshold=thresh[offsets[i] : offsets[i + 1]],
                left=left[offsets[i] : offsets[i + 1]],
                right=right[offsets[i] : offsets[i + 1]],
                value=val[offsets[i] : offsets[i + 1]],
            )
            for i in range(len(offsets) - 1)
        ]
        return model


class DeepXGBoostTurbo(DeepXGBoostRegressor):
    """Hardware-tuned balanced accuracy & speed preset (80xD5, max_bin=128, Quad+LogCosh)."""

    def __init__(self, random_state: int = 42, **overrides):
        params = dict(
            n_estimators=80,
            learning_rate=0.09,
            max_depth=5,
            max_bin=128,
            min_child_weight=6.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            reg_alpha=0.5,
            objective="quad_logcosh",
            random_state=random_state,
        )
        params.update(overrides)
        super().__init__(**params)


class DeepXGBoostMicroCPU(DeepXGBoostRegressor):
    """Ultra-compact CPU/edge preset (55xD4, max_bin=64, tiny .npz footprint)."""

    def __init__(self, random_state: int = 42, **overrides):
        params = dict(
            n_estimators=55,
            learning_rate=0.11,
            max_depth=4,
            max_bin=64,
            min_child_weight=8.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.5,
            reg_alpha=0.6,
            objective="quad_logcosh",
            random_state=random_state,
        )
        params.update(overrides)
        super().__init__(**params)
