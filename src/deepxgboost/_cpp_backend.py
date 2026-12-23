"""ctypes bridge to the C++17 DEEPXGBoost engine (_core.dll/.so)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent


def _find_core_lib() -> Path | None:
    """Locate compiled C++17 _core shared library (.dll/.so/.dylib or setuptools .pyd/.so)."""
    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    direct = _PKG_DIR / f"_core{ext}"
    if direct.exists():
        return direct
    patterns = ("_core*.pyd", "_core*.dll") if sys.platform == "win32" else ("_core*.so", "_core*.dylib")
    for pat in patterns:
        for cand in sorted(_PKG_DIR.glob(pat)):
            if "_cuda" not in cand.name:
                return cand
    return None


_LIB_PATH = _find_core_lib()

_C_VOID_P = ctypes.c_void_p
_C_I32 = ctypes.c_int32
_C_U64 = ctypes.c_uint64
_C_F32 = ctypes.c_float
_C_F64 = ctypes.c_double

_LIB: ctypes.CDLL | None = None
HAS_CPP: bool = False

if _LIB_PATH is not None and _LIB_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_LIB_PATH))
        _lib.compute_bin_edges_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_I32, _C_VOID_P, _C_VOID_P,
        ]
        _lib.compute_bin_edges_cpp.restype = _C_I32

        _lib.quantize_features_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_VOID_P, _C_VOID_P,
        ]
        _lib.quantize_features_cpp.restype = None

        _lib.fit_hist_tree_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
            _C_VOID_P, _C_I32, _C_VOID_P, _C_I32, _C_I32, _C_F64, _C_F64, _C_F64, _C_F64,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
        ]
        _lib.fit_hist_tree_cpp.restype = _C_I32

        _lib.predict_tree_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
            _C_VOID_P, _C_VOID_P, _C_I32, _C_F32, _C_VOID_P,
        ]
        _lib.predict_tree_cpp.restype = None

        _lib.predict_ensemble_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_I32, _C_VOID_P, _C_VOID_P,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_F32, _C_VOID_P,
        ]
        _lib.predict_ensemble_cpp.restype = None

        _lib.fit_ensemble_cpp.argtypes = [
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_VOID_P,
            _C_I32, _C_F32, _C_I32, _C_F64, _C_F64, _C_F64, _C_F64, _C_F64, _C_F64,
            _C_I32, _C_F32, _C_F32, _C_U64, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_I32,
            _C_I32, _C_I32, _C_F32,
            _C_I32, _C_F32, _C_F32, _C_VOID_P,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
            _C_VOID_P, _C_VOID_P, _C_VOID_P,
        ]
        _lib.fit_ensemble_cpp.restype = _C_I32

        _lib.fit_mlp_cpp.argtypes = [
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_I32, _C_I32, _C_I32, _C_I32,
            _C_F32, _C_F32, _C_I32, _C_U64,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
        ]
        _lib.fit_mlp_cpp.restype = None

        _lib.predict_mlp_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_I32,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
            _C_F32, _C_VOID_P,
        ]
        _lib.predict_mlp_cpp.restype = None

        _lib.predict_contributions_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_VOID_P, _C_I32, _C_VOID_P, _C_VOID_P,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_F32, _C_F32, _C_VOID_P,
        ]
        _lib.predict_contributions_cpp.restype = None

        _lib.fit_multiclass_cpp.argtypes = [
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_I32, _C_I32, _C_I32,
            _C_VOID_P, _C_VOID_P, _C_I32, _C_F32, _C_I32, _C_F64, _C_F64, _C_F64,
            _C_F64, _C_F64, _C_F64, _C_U64,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
        ]
        _lib.fit_multiclass_cpp.restype = _C_I32

        _lib.predict_multiclass_cpp.argtypes = [
            _C_VOID_P, _C_I32, _C_I32, _C_I32, _C_VOID_P, _C_I32,
            _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P, _C_VOID_P,
            _C_F32, _C_VOID_P,
        ]
        _lib.predict_multiclass_cpp.restype = None

        if hasattr(_lib, "set_grow_policy_cpp"):
            _lib.set_grow_policy_cpp.argtypes = [_C_I32, _C_I32]
            _lib.set_grow_policy_cpp.restype = None

        if hasattr(_lib, "ordered_target_encode_cpp"):
            _lib.ordered_target_encode_cpp.argtypes = [
                _C_VOID_P, _C_VOID_P, _C_I32, _C_I32, _C_F32, _C_F32, _C_U64, _C_VOID_P, _C_VOID_P,
            ]
            _lib.ordered_target_encode_cpp.restype = None

        _LIB = _lib
        HAS_CPP = True
    except (OSError, AttributeError):
        _LIB = None
        HAS_CPP = False


def set_grow_policy_cpp(policy: int, max_leaves: int = 31) -> None:
    if _LIB is not None and hasattr(_LIB, "set_grow_policy_cpp"):
        _LIB.set_grow_policy_cpp(int(policy), int(max_leaves))


def ordered_target_encode_cpp(
    cat_ids: np.ndarray,
    y: np.ndarray,
    n_cats: int,
    prior: float,
    a0: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    assert _LIB is not None
    c_arr = np.ascontiguousarray(cat_ids, dtype=np.int32)
    y_arr = np.ascontiguousarray(y, dtype=np.float32)
    n_samples = len(c_arr)
    out_tr = np.empty(n_samples, dtype=np.float32)
    out_cat = np.empty(max(1, n_cats), dtype=np.float32)
    _LIB.ordered_target_encode_cpp(
        c_arr.ctypes.data,
        y_arr.ctypes.data,
        n_samples,
        int(n_cats),
        float(prior),
        float(a0),
        int(seed),
        out_tr.ctypes.data,
        out_cat.ctypes.data,
    )
    return out_tr, out_cat[:n_cats]


def pack_bin_edges(bin_edges: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Packs per-feature bin edges into flat (edges_f32, offsets_i32) arrays for C++."""
    offsets = np.empty(len(bin_edges) + 1, dtype=np.int32)
    offsets[0] = 0
    for i, e in enumerate(bin_edges):
        offsets[i + 1] = offsets[i] + len(e)
    flat = (
        np.concatenate(bin_edges).astype(np.float32, copy=False)
        if offsets[-1] > 0
        else np.empty(0, dtype=np.float32)
    )
    return np.ascontiguousarray(flat, dtype=np.float32), offsets


def compute_bin_edges_cpp(X: np.ndarray, max_bin: int = 128) -> list[np.ndarray]:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, n_features = X_c.shape
    out_edges = np.empty(max(1, n_features * (max_bin - 1)), dtype=np.float32)
    out_offsets = np.empty(n_features + 1, dtype=np.int32)
    _LIB.compute_bin_edges_cpp(
        X_c.ctypes.data, n_samples, n_features, max_bin,
        out_edges.ctypes.data, out_offsets.ctypes.data,
    )
    return [out_edges[int(out_offsets[j]) : int(out_offsets[j + 1])].copy() for j in range(n_features)]


def quantize_features_cpp(X: np.ndarray, bin_edges: list[np.ndarray]) -> np.ndarray:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    be_flat, be_off = pack_bin_edges(bin_edges)
    X_q = np.empty(X_c.shape, dtype=np.uint8)
    _LIB.quantize_features_cpp(
        X_c.ctypes.data,
        X_c.shape[0],
        X_c.shape[1],
        be_flat.ctypes.data,
        be_off.ctypes.data,
        X_q.ctypes.data,
    )
    return X_q


def fit_tree_cpp(
    X_q: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    bin_edges_flat: np.ndarray,
    bin_offsets: np.ndarray,
    sample_indices: np.ndarray,
    feat_indices: np.ndarray,
    max_depth: int,
    min_child_weight: float,
    reg_lambda: float,
    reg_alpha: float,
    gamma: float,
    train_leaf_out: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert _LIB is not None
    X_q_c = np.ascontiguousarray(X_q, dtype=np.uint8)
    g_c = np.ascontiguousarray(grad, dtype=np.float32)
    h_c = np.ascontiguousarray(hess, dtype=np.float32)
    s_c = np.ascontiguousarray(sample_indices, dtype=np.int32)
    f_c = np.ascontiguousarray(feat_indices, dtype=np.int32)

    max_nodes = (1 << (max_depth + 1)) - 1
    out_feat = np.empty(max_nodes, dtype=np.int32)
    out_thresh = np.empty(max_nodes, dtype=np.float32)
    out_left = np.empty(max_nodes, dtype=np.int32)
    out_right = np.empty(max_nodes, dtype=np.int32)
    out_val = np.empty(max_nodes, dtype=np.float32)
    out_dl = np.empty(max_nodes, dtype=np.uint8)
    out_gain = np.empty(max_nodes, dtype=np.float32)
    leaf_ptr = train_leaf_out.ctypes.data if train_leaf_out is not None else 0

    n_nodes = _LIB.fit_hist_tree_cpp(
        X_q_c.ctypes.data, X_q_c.shape[0], X_q_c.shape[1],
        g_c.ctypes.data, h_c.ctypes.data,
        bin_edges_flat.ctypes.data, bin_offsets.ctypes.data,
        s_c.ctypes.data, len(s_c), f_c.ctypes.data, len(f_c),
        max_depth, float(min_child_weight), float(reg_lambda), float(reg_alpha), float(gamma),
        out_feat.ctypes.data, out_thresh.ctypes.data, out_left.ctypes.data, out_right.ctypes.data,
        out_val.ctypes.data, out_dl.ctypes.data, out_gain.ctypes.data, leaf_ptr,
    )
    return (
        out_feat[:n_nodes].copy(),
        out_thresh[:n_nodes].copy(),
        out_left[:n_nodes].copy(),
        out_right[:n_nodes].copy(),
        out_val[:n_nodes].copy(),
        out_dl[:n_nodes].copy(),
        out_gain[:n_nodes].copy(),
    )


def fit_ensemble_cpp(
    X: np.ndarray,
    X_q: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    bin_edges: list[np.ndarray],
    n_estimators: int,
    lr: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    reg_alpha: float,
    gamma: float,
    obj_type: int,
    alpha: float,
    logcosh_gamma: float,
    seed: int,
    preds: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    early_stopping_rounds: int | None,
    is_binary: bool,
    base_score: float,
    use_goss: bool = False,
    goss_top_rate: float = 0.2,
    goss_other_rate: float = 0.1,
    monotone_constraints: np.ndarray | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    list[float], int,
]:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    X_q_c = np.ascontiguousarray(X_q, dtype=np.uint8)
    y_c = np.ascontiguousarray(y, dtype=np.float32)
    sw_c = np.ascontiguousarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
    be_flat, be_off = pack_bin_edges(bin_edges)
    preds_c = np.ascontiguousarray(preds, dtype=np.float32)

    X_val_c = np.ascontiguousarray(X_val, dtype=np.float32) if X_val is not None else None
    y_val_c = np.ascontiguousarray(y_val, dtype=np.float32) if y_val is not None else None
    n_val = X_val_c.shape[0] if X_val_c is not None else 0

    max_nodes_per_tree = (1 << (max_depth + 1)) - 1
    cap = max(1, n_estimators * max_nodes_per_tree)

    out_offsets = np.zeros(n_estimators + 1, dtype=np.int32)
    out_feat = np.empty(cap, dtype=np.int32)
    out_thresh = np.empty(cap, dtype=np.float32)
    out_left = np.empty(cap, dtype=np.int32)
    out_right = np.empty(cap, dtype=np.int32)
    out_val = np.empty(cap, dtype=np.float32)
    out_dl = np.empty(cap, dtype=np.uint8)
    out_gain = np.empty(cap, dtype=np.float32)

    eval_losses = np.empty(max(1, n_estimators), dtype=np.float64)
    n_evals = ctypes.c_int32(0)
    best_iter = ctypes.c_int32(0)

    mc_c = np.ascontiguousarray(monotone_constraints, dtype=np.int32) if monotone_constraints is not None else None
    n_trees = _LIB.fit_ensemble_cpp(
        X_c.ctypes.data, X_q_c.ctypes.data, y_c.ctypes.data,
        sw_c.ctypes.data if sw_c is not None else 0,
        X_c.shape[0], X_c.shape[1], be_flat.ctypes.data, be_off.ctypes.data,
        n_estimators, float(lr), max_depth, float(min_child_weight),
        float(subsample), float(colsample_bytree), float(reg_lambda), float(reg_alpha), float(gamma),
        obj_type, float(alpha), float(logcosh_gamma), int(seed) & 0xFFFFFFFFFFFFFFFF,
        preds_c.ctypes.data,
        X_val_c.ctypes.data if X_val_c is not None else 0,
        y_val_c.ctypes.data if y_val_c is not None else 0,
        n_val, int(early_stopping_rounds or 0), 1 if is_binary else 0, float(base_score),
        1 if use_goss else 0, float(goss_top_rate), float(goss_other_rate),
        mc_c.ctypes.data if mc_c is not None else 0,
        out_offsets.ctypes.data, out_feat.ctypes.data, out_thresh.ctypes.data,
        out_left.ctypes.data, out_right.ctypes.data, out_val.ctypes.data,
        out_dl.ctypes.data, out_gain.ctypes.data,
        eval_losses.ctypes.data, ctypes.byref(n_evals), ctypes.byref(best_iter),
    )

    offsets_used = out_offsets[: n_trees + 1].copy()
    total_nodes = int(offsets_used[-1])
    return (
        offsets_used,
        out_feat[:total_nodes].copy(),
        out_thresh[:total_nodes].copy(),
        out_left[:total_nodes].copy(),
        out_right[:total_nodes].copy(),
        out_val[:total_nodes].copy(),
        out_dl[:total_nodes].copy(),
        out_gain[:total_nodes].copy(),
        eval_losses[: n_evals.value].tolist(),
        int(best_iter.value),
    )


def predict_tree_cpp(
    X: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    value: np.ndarray,
    default_left: np.ndarray,
    scale: float,
    out: np.ndarray,
) -> None:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    _LIB.predict_tree_cpp(
        X_c.ctypes.data, X_c.shape[0], X_c.shape[1],
        feature.ctypes.data, threshold.ctypes.data, left.ctypes.data, right.ctypes.data,
        value.ctypes.data, default_left.ctypes.data, len(value), float(scale), out.ctypes.data,
    )


def predict_ensemble_cpp(
    X: np.ndarray,
    offsets: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    value: np.ndarray,
    default_left: np.ndarray,
    lr: float,
    out: np.ndarray,
) -> None:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    n_trees = len(offsets) - 1
    if n_trees <= 0:
        return
    _LIB.predict_ensemble_cpp(
        X_c.ctypes.data, X_c.shape[0], X_c.shape[1],
        offsets.ctypes.data, n_trees,
        feature.ctypes.data, threshold.ctypes.data, left.ctypes.data, right.ctypes.data,
        value.ctypes.data, default_left.ctypes.data, float(lr), out.ctypes.data,
    )


def fit_mlp_cpp(
    X: np.ndarray,
    target: np.ndarray,
    base_pred: np.ndarray,
    hidden_dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    is_binary: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    t_c = np.ascontiguousarray(target, dtype=np.float32)
    b_c = np.ascontiguousarray(base_pred, dtype=np.float32)
    n_samples, n_features = X_c.shape

    out_mean = np.empty(n_features, dtype=np.float32)
    out_inv_std = np.empty(n_features, dtype=np.float32)
    out_W1 = np.empty((n_features, hidden_dim), dtype=np.float32)
    out_b1 = np.empty(hidden_dim, dtype=np.float32)
    out_W2 = np.empty(hidden_dim, dtype=np.float32)
    out_b2 = np.empty(1, dtype=np.float32)

    _LIB.fit_mlp_cpp(
        X_c.ctypes.data, t_c.ctypes.data, b_c.ctypes.data,
        n_samples, n_features, hidden_dim, epochs,
        float(lr), float(weight_decay), 1 if is_binary else 0, int(seed) & 0xFFFFFFFFFFFFFFFF,
        out_mean.ctypes.data, out_inv_std.ctypes.data,
        out_W1.ctypes.data, out_b1.ctypes.data, out_W2.ctypes.data, out_b2.ctypes.data,
    )
    return out_mean, out_inv_std, out_W1, out_b1, out_W2, out_b2


def predict_mlp_cpp(
    X: np.ndarray,
    mean: np.ndarray,
    inv_std: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    scale: float,
    out: np.ndarray,
) -> None:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    _LIB.predict_mlp_cpp(
        X_c.ctypes.data, X_c.shape[0], X_c.shape[1], len(b1),
        mean.ctypes.data, inv_std.ctypes.data,
        W1.ctypes.data, b1.ctypes.data, W2.ctypes.data, b2.ctypes.data,
        float(scale), out.ctypes.data,
    )


def predict_contributions_cpp(
    X: np.ndarray,
    offsets: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    value: np.ndarray,
    default_left: np.ndarray,
    lr: float,
    base_score: float,
) -> np.ndarray:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, n_features = X_c.shape
    out = np.empty((n_samples, n_features + 1), dtype=np.float32)
    n_trees = len(offsets) - 1
    _LIB.predict_contributions_cpp(
        X_c.ctypes.data, n_samples, n_features,
        offsets.ctypes.data, n_trees,
        feature.ctypes.data, threshold.ctypes.data, left.ctypes.data, right.ctypes.data,
        value.ctypes.data, default_left.ctypes.data,
        float(lr), float(base_score), out.ctypes.data,
    )
    return out


def fit_multiclass_cpp(
    X: np.ndarray,
    X_q: np.ndarray,
    y_cls: np.ndarray,
    sample_weight: np.ndarray | None,
    bin_edges: list[np.ndarray],
    n_classes: int,
    n_estimators: int,
    lr: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    reg_alpha: float,
    gamma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    X_q_c = np.ascontiguousarray(X_q, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_cls, dtype=np.int32)
    sw_c = np.ascontiguousarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
    be_flat, be_off = pack_bin_edges(bin_edges)

    max_nodes_per_tree = (1 << (max_depth + 1)) - 1
    total_trees_max = n_estimators * n_classes
    cap = max(1, total_trees_max * max_nodes_per_tree)

    out_offsets = np.zeros(total_trees_max + 1, dtype=np.int32)
    out_feat = np.empty(cap, dtype=np.int32)
    out_thresh = np.empty(cap, dtype=np.float32)
    out_left = np.empty(cap, dtype=np.int32)
    out_right = np.empty(cap, dtype=np.int32)
    out_val = np.empty(cap, dtype=np.float32)
    out_dl = np.empty(cap, dtype=np.uint8)
    out_gain = np.empty(cap, dtype=np.float32)

    n_trees = _LIB.fit_multiclass_cpp(
        X_c.ctypes.data, X_q_c.ctypes.data, y_c.ctypes.data,
        sw_c.ctypes.data if sw_c is not None else 0,
        X_c.shape[0], X_c.shape[1], n_classes,
        be_flat.ctypes.data, be_off.ctypes.data,
        n_estimators, float(lr), max_depth, float(min_child_weight),
        float(subsample), float(colsample_bytree), float(reg_lambda), float(reg_alpha), float(gamma),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        out_offsets.ctypes.data, out_feat.ctypes.data, out_thresh.ctypes.data,
        out_left.ctypes.data, out_right.ctypes.data, out_val.ctypes.data,
        out_dl.ctypes.data, out_gain.ctypes.data,
    )
    offsets_used = out_offsets[: n_trees + 1].copy()
    total_nodes = int(offsets_used[-1])
    return (
        offsets_used,
        out_feat[:total_nodes].copy(),
        out_thresh[:total_nodes].copy(),
        out_left[:total_nodes].copy(),
        out_right[:total_nodes].copy(),
        out_val[:total_nodes].copy(),
        out_dl[:total_nodes].copy(),
        out_gain[:total_nodes].copy(),
    )


def predict_multiclass_cpp(
    X: np.ndarray,
    n_classes: int,
    offsets: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    value: np.ndarray,
    default_left: np.ndarray,
    lr: float,
) -> np.ndarray:
    assert _LIB is not None
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, n_features = X_c.shape
    out = np.empty((n_samples, n_classes), dtype=np.float32)
    n_trees = len(offsets) - 1
    _LIB.predict_multiclass_cpp(
        X_c.ctypes.data, n_samples, n_features, n_classes,
        offsets.ctypes.data, n_trees,
        feature.ctypes.data, threshold.ctypes.data, left.ctypes.data, right.ctypes.data,
        value.ctypes.data, default_left.ctypes.data, float(lr), out.ctypes.data,
    )
    return out
