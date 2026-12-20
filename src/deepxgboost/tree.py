"""
Pure-NumPy 2nd-Order Histogram Decision Tree Engine (Zero xgboost dependency).

Uses compact flat arrays per tree:
  - feature:   int16   (-1 for leaf)
  - threshold: float32 (exact split value)
  - left:      int32   (left child node index)
  - right:     int32   (right child node index)
  - value:     float32 (leaf prediction weight)
"""

from __future__ import annotations

import numpy as np


def compute_bin_edges(X: np.ndarray, max_bin: int = 128) -> list[np.ndarray]:
    """Computes unique quantile bin thresholds per feature column."""
    n_features = X.shape[1]
    qs = np.linspace(0.0, 1.0, max_bin + 1)[1:-1]
    edges: list[np.ndarray] = []
    for j in range(n_features):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            edges.append(np.empty(0, dtype=np.float32))
        else:
            e = np.unique(np.quantile(col, qs)).astype(np.float32)
            edges.append(e)
    return edges


def quantize_features(X: np.ndarray, bin_edges: list[np.ndarray]) -> np.ndarray:
    """Maps float32 feature matrix into compact uint8 bin indices (max_bin <= 255)."""
    n_samples, n_features = X.shape
    X_q = np.empty((n_samples, n_features), dtype=np.uint8)
    for j in range(n_features):
        e = bin_edges[j]
        if len(e) == 0:
            X_q[:, j] = 0
        else:
            X_q[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
    return X_q


class CompactHistTree:
    """Single depth-limited 2nd-order Newton histogram regression tree."""

    __slots__ = ("feature", "threshold", "left", "right", "value", "n_nodes")

    def __init__(
        self,
        feature: np.ndarray,
        threshold: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        value: np.ndarray,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.n_nodes = int(len(value))

    @classmethod
    def fit(
        cls,
        X_q: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        bin_edges: list[np.ndarray],
        max_depth: int = 5,
        min_child_weight: float = 6.0,
        reg_lambda: float = 3.0,
        reg_alpha: float = 0.2,
        gamma: float = 0.0,
        sample_indices: np.ndarray | None = None,
        feat_indices: np.ndarray | None = None,
    ) -> "CompactHistTree":
        if sample_indices is None:
            sample_indices = np.arange(X_q.shape[0], dtype=np.int32)
        if feat_indices is None:
            feat_indices = np.arange(X_q.shape[1], dtype=np.int32)

        feats: list[int] = []
        threshs: list[float] = []
        lefts: list[int] = []
        rights: list[int] = []
        vals: list[float] = []

        def _leaf_weight(G: float, H: float) -> float:
            if reg_alpha > 0.0:
                if G > reg_alpha:
                    G_eff = G - reg_alpha
                elif G < -reg_alpha:
                    G_eff = G + reg_alpha
                else:
                    return 0.0
            else:
                G_eff = G
            return -G_eff / (H + reg_lambda)

        def _build(idx: np.ndarray, depth: int) -> int:
            node_id = len(vals)
            feats.append(-1)
            threshs.append(0.0)
            lefts.append(-1)
            rights.append(-1)

            g_sub = grad[idx]
            h_sub = hess[idx]
            G_tot = float(g_sub.sum())
            H_tot = float(h_sub.sum())
            vals.append(_leaf_weight(G_tot, H_tot))

            if depth >= max_depth or len(idx) < 2 or H_tot < 2.0 * min_child_weight:
                return node_id

            base_score = (G_tot * G_tot) / (H_tot + reg_lambda)
            best_gain = gamma
            best_feat = -1
            best_bin = -1

            for f in feat_indices:
                e = bin_edges[f]
                n_e = len(e)
                if n_e == 0:
                    continue
                n_bins = n_e + 1
                col_q = X_q[idx, f]
                G_hist = np.bincount(col_q, weights=g_sub, minlength=n_bins)
                H_hist = np.bincount(col_q, weights=h_sub, minlength=n_bins)

                GL = np.cumsum(G_hist[:-1])
                HL = np.cumsum(H_hist[:-1])
                GR = G_tot - GL
                HR = H_tot - HL

                valid = (HL >= min_child_weight) & (HR >= min_child_weight)
                if not np.any(valid):
                    continue
                gains = np.where(
                    valid,
                    0.5 * ((GL * GL) / (HL + reg_lambda) + (GR * GR) / (HR + reg_lambda) - base_score),
                    -1e30,
                )
                b = int(np.argmax(gains))
                if gains[b] > best_gain:
                    best_gain = float(gains[b])
                    best_feat = int(f)
                    best_bin = b

            if best_feat == -1:
                return node_id

            left_mask = X_q[idx, best_feat] <= best_bin
            idx_l = idx[left_mask]
            idx_r = idx[~left_mask]
            if len(idx_l) == 0 or len(idx_r) == 0:
                return node_id

            feats[node_id] = best_feat
            threshs[node_id] = float(bin_edges[best_feat][best_bin])
            lefts[node_id] = _build(idx_l, depth + 1)
            rights[node_id] = _build(idx_r, depth + 1)
            return node_id

        _build(sample_indices, 0)

        return cls(
            feature=np.asarray(feats, dtype=np.int16),
            threshold=np.asarray(threshs, dtype=np.float32),
            left=np.asarray(lefts, dtype=np.int32),
            right=np.asarray(rights, dtype=np.int32),
            value=np.asarray(vals, dtype=np.float32),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Vectorized tree traversal in pure NumPy."""
        n = X.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        f = self.feature
        th = self.threshold
        le = self.left
        ri = self.right
        while True:
            cur_f = f[nodes]
            active = cur_f >= 0
            if not np.any(active):
                break
            a_idx = np.flatnonzero(active)
            a_nodes = nodes[a_idx]
            go_left = X[a_idx, cur_f[a_idx]] <= th[a_nodes]
            nodes[a_idx] = np.where(go_left, le[a_nodes], ri[a_nodes])
        return self.value[nodes]
