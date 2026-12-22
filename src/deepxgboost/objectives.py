"""Exact second-order loss objectives (Gradient g_i and strictly positive Hessian h_i)."""

from __future__ import annotations

import numpy as np


class BaseObjective:
    """Interface for twice-differentiable boosting objectives."""

    def grad_hess(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def init_score(self, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        if sample_weight is not None:
            return float(np.average(y_true, weights=sample_weight))
        return float(np.mean(y_true))


class MSEObjective(BaseObjective):
    """Standard L2 squared error: g = (y_pred - y_true), h = 1."""

    def grad_hess(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = (y_pred - y_true).astype(np.float32, copy=False)
        h = np.ones_like(g, dtype=np.float32)
        return g, h


class HybridQuadLogCoshObjective(BaseObjective):
    """
    Strictly convex Quadratic + Log-Cosh 2nd-order loss:
        L(r) = alpha * 0.5 * r^2 + (1 - alpha) * gamma^2 * log(cosh(r / gamma))
        g(r) = alpha * r + (1 - alpha) * gamma * tanh(r / gamma)
        h(r) = alpha + (1 - alpha) * sech^2(r / gamma)  >= alpha > 0
    Combines exact RMSE curvature floor with smooth outlier-resistant MAE sharpening.
    """

    def __init__(self, alpha: float = 0.74, gamma: float = 0.32):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        self.alpha = np.float32(alpha)
        self.gamma = np.float32(gamma)
        self._inv_g = np.float32(1.0 / gamma)
        self._oma = np.float32(1.0 - alpha)
        self._oma_g = np.float32((1.0 - alpha) * gamma)

    def grad_hess(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = (y_pred - y_true).astype(np.float32, copy=False)
        th = np.tanh(r * self._inv_g)
        grad = self.alpha * r + self._oma_g * th
        hess = self.alpha + self._oma * (np.float32(1.0) - th * th)
        return grad, hess


class BinaryLogLossObjective(BaseObjective):
    """Exact 2nd-order binary cross-entropy (logistic) loss on log-odds margin."""

    def init_score(self, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        p = float(np.average(y_true, weights=sample_weight)) if sample_weight is not None else float(np.mean(y_true))
        p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        return float(np.log(p / (1.0 - p)))

    def grad_hess(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.clip(y_pred, -30.0, 30.0).astype(np.float32, copy=False)
        p = np.float32(1.0) / (np.float32(1.0) + np.exp(-z))
        grad = (p - y_true).astype(np.float32, copy=False)
        hess = np.maximum(p * (np.float32(1.0) - p), np.float32(1e-6)).astype(np.float32, copy=False)
        return grad, hess
