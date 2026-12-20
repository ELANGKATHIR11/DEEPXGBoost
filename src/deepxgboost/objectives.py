"""Exact second-order loss objectives (Gradient g_i and strictly positive Hessian h_i)."""

from __future__ import annotations

import numpy as np


class BaseObjective:
    """Interface for twice-differentiable boosting objectives."""

    def grad_hess(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def init_score(self, y_true: np.ndarray) -> float:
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
