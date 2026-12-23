"""Standalone physics-informed spatial & Empirical Bayes feature encoders (NumPy + SciPy only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ._cpp_backend import HAS_CPP, ordered_target_encode_cpp

EARTH_RADIUS_KM = 6371.0088


def _to_unit_sphere(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    cl = np.cos(lat)
    return np.column_stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)])


class YukawaSpatialEncoder:
    """
    Exact spherical Haversine multi-scale Yukawa potential field & Kriging encoder.
    Uses 3D unit-sphere chord cKDTree (O(N log N)) with strictly leave-self-out queries on fit.
    """

    def __init__(self, k_neighbors: int = 16, lambdas_km: tuple[float, ...] = (1.5, 6.0), eps_km: float = 0.08):
        self.k_neighbors = int(k_neighbors)
        self.lambdas_km = tuple(float(l) for l in lambdas_km)
        self.eps_km = np.float32(eps_km)
        self._tree: cKDTree | None = None
        self._xyz_ref: np.ndarray | None = None
        self._y_ref: np.ndarray | None = None
        self._mass_ref: np.ndarray | None = None

    def _compute_fields(self, dists_km: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        if self._y_ref is None or self._mass_ref is None:
            raise RuntimeError("YukawaSpatialEncoder must be fit before computing fields.")
        inv_d = np.float32(1.0) / (dists_km + self.eps_km)
        y_nbr = self._y_ref[idxs]
        m_nbr = self._mass_ref[idxs]
        cols = []
        for lam in self.lambdas_km:
            w = np.exp(-dists_km * np.float32(1.0 / lam)) * inv_d * m_nbr
            w_sum = w.sum(axis=1) + np.float32(1e-8)
            krig = (w * y_nbr).sum(axis=1) / w_sum
            cols.append(krig)
            cols.append(np.log1p(w_sum))
        return np.column_stack(cols).astype(np.float32)

    def fit_transform(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        y: np.ndarray,
        mass: np.ndarray | None = None,
    ) -> np.ndarray:
        n = len(y)
        if n < 2:
            raise ValueError(f"YukawaSpatialEncoder requires at least 2 samples, got {n}.")
        xyz = _to_unit_sphere(lat, lon)
        self._xyz_ref = xyz
        self._tree = cKDTree(xyz, leafsize=32)
        self._y_ref = np.asarray(y, dtype=np.float32)
        if mass is None:
            self._mass_ref = np.ones(n, dtype=np.float32)
        else:
            self._mass_ref = np.float32(0.5) + np.log1p(np.clip(np.asarray(mass, dtype=np.float32), 0.0, None))

        k = min(self.k_neighbors, n - 1)
        ch, idx = self._tree.query(xyz, k=k + 1, workers=-1)
        if ch.ndim == 1:
            ch = ch[:, None]
            idx = idx[:, None]

        # Strictly exclude self even when duplicate coordinates tie at distance 0
        row_ids = np.arange(n)[:, None]
        is_self = idx == row_ids
        has_self = np.any(is_self, axis=1)
        # Drop self where present, otherwise drop the farthest (last) neighbor
        drop_col = np.where(has_self, np.argmax(is_self, axis=1), k)
        keep_mask = np.arange(k + 1)[None, :] != drop_col[:, None]
        ch_lso = ch[keep_mask].reshape(n, k)
        idx_lso = idx[keep_mask].reshape(n, k)

        d_km = (2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(ch_lso * 0.5, 0.0, 1.0))).astype(np.float32)
        return self._compute_fields(d_km, idx_lso)

    def transform(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        if self._tree is None or self._y_ref is None:
            raise RuntimeError("YukawaSpatialEncoder must be fit before transform().")
        xyz = _to_unit_sphere(lat, lon)
        k = min(self.k_neighbors, len(self._y_ref))
        ch, idx = self._tree.query(xyz, k=k, workers=-1)
        d_km = (2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(ch * 0.5, 0.0, 1.0))).astype(np.float32)
        return self._compute_fields(d_km, idx)

    def save(self, path: str | Path) -> None:
        """Saves fitted encoder to a pickle-free .npz archive."""
        if self._xyz_ref is None or self._y_ref is None or self._mass_ref is None:
            raise RuntimeError("Cannot save an unfitted YukawaSpatialEncoder.")
        np.savez_compressed(
            str(path),
            meta=np.array([self.k_neighbors, float(self.eps_km)], dtype=np.float32),
            lambdas_km=np.asarray(self.lambdas_km, dtype=np.float32),
            xyz_ref=self._xyz_ref,
            y_ref=self._y_ref,
            mass_ref=self._mass_ref,
        )

    @classmethod
    def load(cls, path: str | Path) -> YukawaSpatialEncoder:
        """Loads a saved .npz YukawaSpatialEncoder archive (zero pickle)."""
        with np.load(str(path), allow_pickle=False) as data:
            k_nbr, eps_km = data["meta"].tolist()
            lambdas = tuple(float(v) for v in data["lambdas_km"].tolist())
            xyz_ref = np.asarray(data["xyz_ref"], dtype=np.float64)
            y_ref = np.asarray(data["y_ref"], dtype=np.float32)
            mass_ref = np.asarray(data["mass_ref"], dtype=np.float32)
        enc = cls(k_neighbors=int(k_nbr), lambdas_km=lambdas, eps_km=float(eps_km))
        enc._xyz_ref = xyz_ref
        enc._y_ref = y_ref
        enc._mass_ref = mass_ref
        enc._tree = cKDTree(xyz_ref, leafsize=32)
        return enc


class HierarchicalEBEncoder:
    """
    Pure-NumPy Out-Of-Fold James-Stein Empirical Bayes shrinkage encoder (np.bincount).
    Encodes arbitrary integer-coded or string categorical arrays in O(N).
    """

    def __init__(self, tau: float = 5.0, n_splits: int = 5, seed: int = 42):
        self.tau = float(tau)
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        self._uniq: np.ndarray | None = None
        self._tot_w: np.ndarray | None = None
        self._tot_wy: np.ndarray | None = None
        self._fallback: float = 0.0

    def fit_transform(
        self,
        values: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        prior: np.ndarray | float | None = None,
    ) -> np.ndarray:
        vals = np.asarray(values, dtype=str)
        y32 = np.asarray(y, dtype=np.float32)
        w32 = np.ones_like(y32) if weights is None else np.asarray(weights, dtype=np.float32)
        uniq, codes = np.unique(vals, return_inverse=True)
        n_bins = len(uniq)
        wy = w32 * y32

        tot_w = np.bincount(codes, weights=w32, minlength=n_bins).astype(np.float32)
        tot_wy = np.bincount(codes, weights=wy, minlength=n_bins).astype(np.float32)

        if prior is None:
            g = float(np.average(y32, weights=w32))
            p_arr = np.full(len(vals), g, dtype=np.float32)
            self._fallback = g
        elif isinstance(prior, (int, float, np.number)):
            p_arr = np.full(len(vals), float(prior), dtype=np.float32)
            self._fallback = float(prior)
        else:
            p_arr = np.asarray(prior, dtype=np.float32)
            self._fallback = float(np.mean(p_arr))

        rng = np.random.default_rng(self.seed)
        fold_ids = rng.integers(0, self.n_splits, size=len(vals))
        oof = np.empty(len(vals), dtype=np.float32)
        for f in range(self.n_splits):
            m = fold_ids == f
            vc = codes[m]
            vw = np.bincount(vc, weights=w32[m], minlength=n_bins)
            vwy = np.bincount(vc, weights=wy[m], minlength=n_bins)
            oof[m] = (tot_wy[vc] - vwy[vc] + self.tau * p_arr[m]) / (tot_w[vc] - vw[vc] + self.tau)

        self._uniq = uniq
        self._tot_w = tot_w
        self._tot_wy = tot_wy
        return oof

    def transform(self, values: np.ndarray, prior: np.ndarray | float | None = None) -> np.ndarray:
        if self._uniq is None or self._tot_w is None or self._tot_wy is None:
            raise RuntimeError("HierarchicalEBEncoder must be fit before transform().")
        vals = np.asarray(values, dtype=str)
        n_u = len(self._uniq)
        if prior is None:
            p_arr = np.full(len(vals), self._fallback, dtype=np.float32)
        elif isinstance(prior, (int, float, np.number)):
            p_arr = np.full(len(vals), float(prior), dtype=np.float32)
        else:
            p_arr = np.asarray(prior, dtype=np.float32)

        if n_u == 0:
            return p_arr.astype(np.float32, copy=True)

        idx = np.clip(np.searchsorted(self._uniq, vals), 0, n_u - 1)
        matched = self._uniq[idx] == vals
        fw = np.where(matched, self._tot_w[idx], 0.0).astype(np.float32)
        fwy = np.where(matched, self._tot_wy[idx], 0.0).astype(np.float32)
        return (fwy + self.tau * p_arr) / (fw + self.tau)

    def save(self, path: str | Path) -> None:
        """Saves fitted encoder to a pickle-free .npz archive."""
        if self._uniq is None or self._tot_w is None or self._tot_wy is None:
            raise RuntimeError("Cannot save an unfitted HierarchicalEBEncoder.")
        np.savez_compressed(
            str(path),
            meta=np.array([self.tau, float(self.n_splits), float(self.seed), self._fallback], dtype=np.float64),
            uniq=self._uniq,
            tot_w=self._tot_w,
            tot_wy=self._tot_wy,
        )

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalEBEncoder:
        """Loads a saved .npz HierarchicalEBEncoder archive (zero pickle)."""
        with np.load(str(path), allow_pickle=False) as data:
            tau, n_splits, seed, fallback = data["meta"].tolist()
            uniq = np.asarray(data["uniq"])
            tot_w = np.asarray(data["tot_w"], dtype=np.float32)
            tot_wy = np.asarray(data["tot_wy"], dtype=np.float32)
        enc = cls(tau=float(tau), n_splits=int(n_splits), seed=int(seed))
        enc._uniq = uniq
        enc._tot_w = tot_w
        enc._tot_wy = tot_wy
        enc._fallback = float(fallback)
        return enc


class OrderedTargetEncoder:
    """CatBoost-style Ordered Target Statistics (OTS) encoder backed by C++17.

    Eliminates target leakage during training by encoding each sample using only
    preceding samples in a random permutation, with O(N) single-pass C++ execution.
    """

    def __init__(self, a0: float = 5.0, seed: int = 42):
        if a0 <= 0.0:
            raise ValueError(f"a0 must be > 0, got {a0}")
        self.a0 = float(a0)
        self.seed = int(seed)
        self.prior_: float = 0.0
        self.mapping_: dict[str, float] = {}

    def fit_transform(self, col: np.ndarray, y: np.ndarray) -> np.ndarray:
        col_str = np.asarray(col, dtype=str)
        y32 = np.asarray(y, dtype=np.float32)
        if len(col_str) == 0:
            self.prior_ = 0.0
            self.mapping_ = {}
            return np.empty(0, dtype=np.float32)
        self.prior_ = float(np.mean(y32))
        uniq, inv = np.unique(col_str, return_inverse=True)
        cat_ids = inv.astype(np.int32)
        n_cats = len(uniq)

        if HAS_CPP:
            out_tr, cat_enc = ordered_target_encode_cpp(
                cat_ids=cat_ids, y=y32, n_cats=n_cats, prior=self.prior_, a0=self.a0, seed=self.seed
            )
            self.mapping_ = {str(k): float(v) for k, v in zip(uniq, cat_enc, strict=True)}
            return out_tr

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(col_str))
        sum_y = np.zeros(n_cats, dtype=np.float64)
        cnt_y = np.zeros(n_cats, dtype=np.int32)
        out = np.empty(len(col_str), dtype=np.float32)
        for row in perm:
            c = int(cat_ids[row])
            out[row] = np.float32((sum_y[c] + self.a0 * self.prior_) / (cnt_y[c] + self.a0))
            sum_y[c] += float(y32[row])
            cnt_y[c] += 1
        cat_enc = ((sum_y + self.a0 * self.prior_) / (cnt_y + self.a0)).astype(np.float32)
        self.mapping_ = {str(k): float(v) for k, v in zip(uniq, cat_enc, strict=True)}
        return out

    def transform(self, col: np.ndarray) -> np.ndarray:
        col_str = np.asarray(col, dtype=str)
        return np.array([self.mapping_.get(str(v), self.prior_) for v in col_str], dtype=np.float32)

    def save(self, path: str | Path) -> None:
        keys = np.array(list(self.mapping_.keys()), dtype=str)
        vals = np.array(list(self.mapping_.values()), dtype=np.float32)
        np.savez_compressed(
            path,
            a0=np.array([self.a0], dtype=np.float32),
            seed=np.array([self.seed], dtype=np.int32),
            prior=np.array([self.prior_], dtype=np.float32),
            keys=keys,
            values=vals,
        )

    @classmethod
    def load(cls, path: str | Path) -> OrderedTargetEncoder:
        with np.load(path, allow_pickle=False) as data:
            enc = cls(a0=float(data["a0"][0]), seed=int(data["seed"][0]))
            enc.prior_ = float(data["prior"][0])
            enc.mapping_ = {str(k): float(v) for k, v in zip(data["keys"], data["values"], strict=True)}
        return enc
