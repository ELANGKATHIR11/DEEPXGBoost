"""
Pure-NumPy 2nd-Order Histogram Decision Tree Engine (Zero xgboost dependency).

Uses compact flat arrays per tree:
  - feature:      int32   (-1 for leaf)
  - threshold:    float32 (exact split value)
  - left:         int32   (left child node index)
  - right:        int32   (right child node index)
  - value:        float32 (leaf prediction weight)
  - default_left: uint8   (1 if NaN goes left, 0 if NaN goes right)
  - gain:         float32 (split gain for feature importance)
"""

from __future__ import annotations

import numpy as np

from ._cpp_backend import (
    HAS_CPP,
    compute_bin_edges_cpp,
    fit_tree_cpp,
    pack_bin_edges,
    predict_tree_cpp,
    quantize_features_cpp,
)

# Reserved uint8 bin index for NaN values (allows up to 255 finite bins: 0..254)
NAN_BIN = np.uint8(255)
MAX_ALLOWED_BIN = 254


def compute_bin_edges(X: np.ndarray, max_bin: int = 128) -> list[np.ndarray]:
    """Computes unique quantile bin thresholds per feature column."""
    if not (2 <= max_bin <= MAX_ALLOWED_BIN):
        raise ValueError(f"max_bin must be between 2 and {MAX_ALLOWED_BIN}, got {max_bin}")
    if HAS_CPP:
        return compute_bin_edges_cpp(X, max_bin=max_bin)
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
    """
    Maps float32 feature matrix into compact uint8 bin indices.
    Finite values map to [0, len(e)] (<= 254); NaN values map to NAN_BIN (255).
    """
    if HAS_CPP:
        return quantize_features_cpp(X, bin_edges)
    n_samples, n_features = X.shape
    X_q = np.empty((n_samples, n_features), dtype=np.uint8)
    for j in range(n_features):
        e = bin_edges[j]
        col = X[:, j]
        if len(e) == 0:
            bins = np.zeros(n_samples, dtype=np.uint8)
        else:
            bins = np.searchsorted(e, col, side="left").astype(np.uint8)
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            bins[nan_mask] = NAN_BIN
        X_q[:, j] = bins
    return X_q


def _soft_threshold(G: np.ndarray | float, reg_alpha: float) -> np.ndarray | float:
    """Exact L1 soft-thresholding T_alpha(G) used in XGBoost gain & leaf weight."""
    if reg_alpha <= 0.0:
        return G
    return np.sign(G) * np.maximum(np.abs(G) - reg_alpha, 0.0)


def _build_node_histograms(
    X_q: np.ndarray,
    idx: np.ndarray,
    g_sub: np.ndarray,
    h_sub: np.ndarray,
    feat_indices: np.ndarray,
    bin_edges: list[np.ndarray],
) -> dict[int, tuple[np.ndarray, np.ndarray, float, float]]:
    """Builds (G_hist, H_hist, G_nan, H_nan) per candidate feature for a node."""
    hists: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    for f in feat_indices:
        f_int = int(f)
        n_e = len(bin_edges[f_int])
        if n_e == 0:
            continue
        n_bins = n_e + 1
        col_q = X_q[idx, f_int]
        nan_mask = col_q == NAN_BIN
        if np.any(nan_mask):
            fin_mask = ~nan_mask
            fin_q = col_q[fin_mask]
            G_hist = np.bincount(fin_q, weights=g_sub[fin_mask], minlength=n_bins)
            H_hist = np.bincount(fin_q, weights=h_sub[fin_mask], minlength=n_bins)
            G_nan = float(g_sub[nan_mask].sum())
            H_nan = float(h_sub[nan_mask].sum())
        else:
            G_hist = np.bincount(col_q, weights=g_sub, minlength=n_bins)
            H_hist = np.bincount(col_q, weights=h_sub, minlength=n_bins)
            G_nan = 0.0
            H_nan = 0.0
        hists[f_int] = (G_hist, H_hist, G_nan, H_nan)
    return hists


def _subtract_histograms(
    parent: dict[int, tuple[np.ndarray, np.ndarray, float, float]],
    child: dict[int, tuple[np.ndarray, np.ndarray, float, float]],
) -> dict[int, tuple[np.ndarray, np.ndarray, float, float]]:
    """Computes sibling histograms via O(max_bin) subtraction instead of O(N) bincount."""
    out: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    for f_int, (pG, pH, pGn, pHn) in parent.items():
        cG, cH, cGn, cHn = child[f_int]
        out[f_int] = (pG - cG, pH - cH, pGn - cGn, pHn - cHn)
    return out


class CompactHistTree:
    """Single depth-limited 2nd-order Newton histogram regression tree with NaN routing."""

    __slots__ = ("default_left", "feature", "gain", "left", "n_nodes", "right", "threshold", "value")

    def __init__(
        self,
        feature: np.ndarray,
        threshold: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        value: np.ndarray,
        default_left: np.ndarray | None = None,
        gain: np.ndarray | None = None,
    ):
        self.feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float32)
        self.left = np.asarray(left, dtype=np.int32)
        self.right = np.asarray(right, dtype=np.int32)
        self.value = np.asarray(value, dtype=np.float32)
        if default_left is None:
            self.default_left = np.ones(len(self.value), dtype=np.uint8)
        else:
            self.default_left = np.asarray(default_left, dtype=np.uint8)
        if gain is None:
            self.gain = np.zeros(len(self.value), dtype=np.float32)
        else:
            self.gain = np.asarray(gain, dtype=np.float32)
        self.n_nodes = len(self.value)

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
        train_leaf_out: np.ndarray | None = None,
    ) -> CompactHistTree:
        if sample_indices is None:
            sample_indices = np.arange(X_q.shape[0], dtype=np.int32)
        if feat_indices is None:
            feat_indices = np.arange(X_q.shape[1], dtype=np.int32)

        if HAS_CPP and max_depth <= 20:
            be_flat, be_off = pack_bin_edges(bin_edges)
            f, th, le, ri, va, dl, ga = fit_tree_cpp(
                X_q=X_q,
                grad=grad,
                hess=hess,
                bin_edges_flat=be_flat,
                bin_offsets=be_off,
                sample_indices=sample_indices,
                feat_indices=feat_indices,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                gamma=gamma,
                train_leaf_out=train_leaf_out,
            )
            return cls(feature=f, threshold=th, left=le, right=ri, value=va, default_left=dl, gain=ga)

        # Accumulate gradients/hessians in float64 to prevent precision drift
        grad64 = np.asarray(grad, dtype=np.float64)
        hess64 = np.asarray(hess, dtype=np.float64)

        feats: list[int] = []
        threshs: list[float] = []
        lefts: list[int] = []
        rights: list[int] = []
        vals: list[float] = []
        def_lefts: list[int] = []
        node_gains: list[float] = []

        def _leaf_weight(G: float, H: float) -> float:
            G_eff = float(_soft_threshold(G, reg_alpha))
            if G_eff == 0.0:
                return 0.0
            return -G_eff / (H + reg_lambda)

        def _score(G: np.ndarray | float, H: np.ndarray | float) -> np.ndarray | float:
            G_eff = _soft_threshold(G, reg_alpha)
            return (G_eff * G_eff) / (H + reg_lambda)

        def _build(
            idx: np.ndarray,
            depth: int,
            hists: dict[int, tuple[np.ndarray, np.ndarray, float, float]] | None,
            G_tot: float,
            H_tot: float,
        ) -> int:
            node_id = len(vals)
            feats.append(-1)
            threshs.append(0.0)
            lefts.append(-1)
            rights.append(-1)
            def_lefts.append(1)
            node_gains.append(0.0)

            leaf_val = _leaf_weight(G_tot, H_tot)
            vals.append(leaf_val)

            if depth >= max_depth or len(idx) < 2 or H_tot < 2.0 * min_child_weight:
                if train_leaf_out is not None:
                    train_leaf_out[idx] = leaf_val
                return node_id

            if hists is None:
                hists = _build_node_histograms(X_q, idx, grad64[idx], hess64[idx], feat_indices, bin_edges)

            base_score = float(_score(G_tot, H_tot))
            best_gain = gamma
            best_feat = -1
            best_bin = -1
            best_def_left = 1

            for f_int, (G_hist, H_hist, G_nan, H_nan) in hists.items():
                has_nan = H_nan > 0.0
                GL_fin = np.cumsum(G_hist[:-1])
                HL_fin = np.cumsum(H_hist[:-1])
                G_fin_tot = G_tot - G_nan
                H_fin_tot = H_tot - H_nan
                GR_fin = G_fin_tot - GL_fin
                HR_fin = H_fin_tot - HL_fin

                # Option 1: Route NaN to right child (or no NaN present)
                GL_r = GL_fin
                HL_r = HL_fin
                GR_r = GR_fin + G_nan
                HR_r = HR_fin + H_nan
                valid_r = (HL_r >= min_child_weight) & (HR_r >= min_child_weight)
                if np.any(valid_r):
                    gains_r = np.where(
                        valid_r,
                        0.5 * (_score(GL_r, HL_r) + _score(GR_r, HR_r) - base_score),
                        -1e30,
                    )
                    b_r = int(np.argmax(gains_r))
                    if gains_r[b_r] > best_gain:
                        best_gain = float(gains_r[b_r])
                        best_feat = f_int
                        best_bin = b_r
                        best_def_left = 0

                # Option 2: Route NaN to left child (only needed if NaNs exist)
                if has_nan:
                    GL_l = GL_fin + G_nan
                    HL_l = HL_fin + H_nan
                    GR_l = GR_fin
                    HR_l = HR_fin
                    valid_l = (HL_l >= min_child_weight) & (HR_l >= min_child_weight)
                    if np.any(valid_l):
                        gains_l = np.where(
                            valid_l,
                            0.5 * (_score(GL_l, HL_l) + _score(GR_l, HR_l) - base_score),
                            -1e30,
                        )
                        b_l = int(np.argmax(gains_l))
                        if gains_l[b_l] > best_gain:
                            best_gain = float(gains_l[b_l])
                            best_feat = f_int
                            best_bin = b_l
                            best_def_left = 1

            if best_feat == -1:
                if train_leaf_out is not None:
                    train_leaf_out[idx] = leaf_val
                return node_id

            col_best = X_q[idx, best_feat]
            if best_def_left == 1:
                left_mask = (col_best <= best_bin) | (col_best == NAN_BIN)
            else:
                left_mask = (col_best <= best_bin) & (col_best != NAN_BIN)

            idx_l = idx[left_mask]
            idx_r = idx[~left_mask]
            if len(idx_l) == 0 or len(idx_r) == 0:
                if train_leaf_out is not None:
                    train_leaf_out[idx] = leaf_val
                return node_id

            feats[node_id] = best_feat
            threshs[node_id] = float(bin_edges[best_feat][best_bin])
            def_lefts[node_id] = best_def_left
            node_gains[node_id] = float(best_gain)

            # Histogram subtraction: only build histograms for the smaller child when children can split
            next_depth = depth + 1
            if next_depth < max_depth:
                if len(idx_l) <= len(idx_r):
                    g_l = grad64[idx_l]
                    h_l = hess64[idx_l]
                    G_l = float(g_l.sum())
                    H_l = float(h_l.sum())
                    G_r = G_tot - G_l
                    H_r = H_tot - H_l
                    hists_l = _build_node_histograms(X_q, idx_l, g_l, h_l, feat_indices, bin_edges)
                    hists_r = _subtract_histograms(hists, hists_l)
                else:
                    g_r = grad64[idx_r]
                    h_r = hess64[idx_r]
                    G_r = float(g_r.sum())
                    H_r = float(h_r.sum())
                    G_l = G_tot - G_r
                    H_l = H_tot - H_r
                    hists_r = _build_node_histograms(X_q, idx_r, g_r, h_r, feat_indices, bin_edges)
                    hists_l = _subtract_histograms(hists, hists_r)
            else:
                G_l = float(grad64[idx_l].sum())
                H_l = float(hess64[idx_l].sum())
                G_r = G_tot - G_l
                H_r = H_tot - H_l
                hists_l = None
                hists_r = None

            lefts[node_id] = _build(idx_l, next_depth, hists_l, G_l, H_l)
            rights[node_id] = _build(idx_r, next_depth, hists_r, G_r, H_r)
            return node_id

        G_root = float(grad64[sample_indices].sum())
        H_root = float(hess64[sample_indices].sum())
        _build(sample_indices, 0, None, G_root, H_root)

        return cls(
            feature=np.asarray(feats, dtype=np.int32),
            threshold=np.asarray(threshs, dtype=np.float32),
            left=np.asarray(lefts, dtype=np.int32),
            right=np.asarray(rights, dtype=np.int32),
            value=np.asarray(vals, dtype=np.float32),
            default_left=np.asarray(def_lefts, dtype=np.uint8),
            gain=np.asarray(node_gains, dtype=np.float32),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Vectorized tree traversal in pure NumPy with NaN routing and bounded steps."""
        n = X.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if HAS_CPP:
            out = np.zeros(n, dtype=np.float32)
            predict_tree_cpp(
                X=X,
                feature=self.feature,
                threshold=self.threshold,
                left=self.left,
                right=self.right,
                value=self.value,
                default_left=self.default_left,
                scale=1.0,
                out=out,
            )
            return out
        nodes = np.zeros(n, dtype=np.int32)
        f = self.feature
        th = self.threshold
        le = self.left
        ri = self.right
        dl = self.default_left

        # Bounded by n_nodes to guarantee termination even on corrupted trees
        for _ in range(self.n_nodes):
            cur_f = f[nodes]
            active = cur_f >= 0
            if not np.any(active):
                break
            a_idx = np.flatnonzero(active)
            a_nodes = nodes[a_idx]
            vals = X[a_idx, cur_f[a_idx]]
            is_nan = np.isnan(vals)
            go_left = np.where(is_nan, dl[a_nodes] == 1, vals <= th[a_nodes])
            nodes[a_idx] = np.where(go_left, le[a_nodes], ri[a_nodes])
        else:
            if np.any(f[nodes] >= 0):
                raise RuntimeError("Tree traversal exceeded maximum node count (possible cycle).")
        return self.value[nodes]
