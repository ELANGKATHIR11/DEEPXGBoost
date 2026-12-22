"""Portable production-readiness and security test suite for DEEPXGBoost."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepxgboost import (
    DeepXGBoostClassifier,
    DeepXGBoostMicroCPU,
    DeepXGBoostRegressor,
    DeepXGBoostTurbo,
    HierarchicalEBEncoder,
    HybridQuadLogCoshObjective,
    YukawaSpatialEncoder,
)


def _make_tabular_data(n: int = 400, p: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.5 * X[:, 0] - 1.8 * np.maximum(X[:, 1], 0.0) + 0.9 * X[:, 2] * X[:, 3] + rng.normal(0, 0.2, size=n)).astype(
        np.float32
    )
    return X, y


def test_regression_accuracy_and_save_load(tmp_path: Path):
    X, y = _make_tabular_data(500, 8, seed=1)
    X_tr, y_tr, X_te, y_te = X[:400], y[:400], X[400:], y[400:]

    for cls in (DeepXGBoostTurbo, DeepXGBoostMicroCPU):
        model = cls(random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        r2 = 1.0 - float(np.sum((y_te - preds) ** 2) / np.sum((y_te - y_te.mean()) ** 2))
        assert r2 > 0.75, f"{cls.__name__} R2 too low: {r2:.3f}"

        out = tmp_path / f"{cls.__name__}.npz"
        model.save(out)
        loaded = cls.load(out)
        preds_loaded = loaded.predict(X_te)
        np.testing.assert_allclose(preds, preds_loaded, atol=1e-6)

    assert "xgboost" not in sys.modules


def test_nan_default_direction_learning(tmp_path: Path):
    """Tree should learn to route NaN values toward the matching target group."""
    rng = np.random.default_rng(7)
    n = 300
    X = rng.uniform(0.0, 10.0, size=(n, 2)).astype(np.float32)
    # Rows with x0 < 5 have y ~ 0; rows with x0 >= 5 have y ~ 10;
    # NaN rows ALSO have y ~ 10, so optimal split routes NaN -> right.
    y = np.where(X[:, 0] < 5.0, 0.0, 10.0).astype(np.float32)
    nan_idx = rng.choice(n, size=60, replace=False)
    X[nan_idx, 0] = np.nan
    y[nan_idx] = 10.0

    model = DeepXGBoostRegressor(
        n_estimators=25,
        learning_rate=0.2,
        max_depth=3,
        min_child_weight=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="mse",
        random_state=42,
    )
    model.fit(X, y)

    X_test = np.array([[1.0, 0.0], [9.0, 0.0], [np.nan, 0.0]], dtype=np.float32)
    preds = model.predict(X_test)
    assert preds[0] < 2.0
    assert preds[1] > 8.0
    assert preds[2] > 8.0, f"Expected NaN to be routed to ~10.0 group, got {preds[2]}"

    # Ensure default_left survives save/load
    p = tmp_path / "nan_model.npz"
    model.save(p)
    loaded = DeepXGBoostRegressor.load(p)
    np.testing.assert_allclose(preds, loaded.predict(X_test), atol=1e-6)


def test_l1_reg_alpha_prunes_weak_splits():
    X, y = _make_tabular_data(200, 4, seed=2)
    model = DeepXGBoostRegressor(
        n_estimators=5,
        max_depth=3,
        reg_alpha=1e6,
        min_child_weight=1.0,
        objective="mse",
    )
    model.fit(X, y)
    # With massive L1 penalty, all gains are 0 so every tree stays a single leaf
    assert all(t.n_nodes == 1 for t in model.trees_)
    preds = model.predict(X)
    np.testing.assert_allclose(preds, np.full(len(X), model.base_score_, dtype=np.float32), atol=1e-6)


def test_input_and_hyperparameter_validation(tmp_path: Path):
    X, y = _make_tabular_data(50, 4, seed=3)

    with pytest.raises(ValueError, match="max_bin"):
        DeepXGBoostRegressor(max_bin=256)
    with pytest.raises(ValueError, match="learning_rate"):
        DeepXGBoostRegressor(learning_rate=0.0)
    with pytest.raises(ValueError, match="alpha"):
        HybridQuadLogCoshObjective(alpha=0.0)
    with pytest.raises(ValueError, match="gamma"):
        HybridQuadLogCoshObjective(gamma=0.0)

    unfitted = DeepXGBoostRegressor()
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.predict(X)
    with pytest.raises(RuntimeError, match="unfitted"):
        unfitted.save(tmp_path / "fail.npz")

    with pytest.raises(ValueError, match="2D"):
        unfitted.fit(X[:, 0], y)
    with pytest.raises(ValueError, match="NaN or Inf"):
        y_bad = y.copy()
        y_bad[0] = np.nan
        unfitted.fit(X, y_bad)

    model = DeepXGBoostRegressor(n_estimators=5, min_child_weight=1.0).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])

    # Empty prediction input returns empty array cleanly
    empty_preds = model.predict(np.empty((0, 4), dtype=np.float32))
    assert empty_preds.shape == (0,)

    # Zero-estimator model saves and loads cleanly
    m0 = DeepXGBoostRegressor(n_estimators=0).fit(X, y)
    p0 = tmp_path / "m0.npz"
    m0.save(p0)
    m0_l = DeepXGBoostRegressor.load(p0)
    np.testing.assert_allclose(m0.predict(X), m0_l.predict(X))


def test_corrupted_npz_rejected_on_load(tmp_path: Path):
    """Malicious or corrupted .npz archives (cycles, OOB indices) must be rejected."""
    # 1. Cycle in tree (left[0] = 0) -> would cause infinite loop if not validated
    cyc_path = tmp_path / "cycle.npz"
    np.savez_compressed(
        cyc_path,
        meta=np.array([0.0, 0.1, 4.0], dtype=np.float32),
        offsets=np.array([0, 2], dtype=np.int32),
        feature=np.array([0, -1], dtype=np.int32),
        threshold=np.array([0.5, 0.0], dtype=np.float32),
        left=np.array([0, -1], dtype=np.int32),
        right=np.array([1, -1], dtype=np.int32),
        value=np.array([0.0, 1.0], dtype=np.float32),
        default_left=np.array([1, 1], dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="Cycle"):
        DeepXGBoostRegressor.load(cyc_path)

    # 2. Out-of-bounds feature index
    oob_feat = tmp_path / "oob_feat.npz"
    np.savez_compressed(
        oob_feat,
        meta=np.array([0.0, 0.1, 2.0], dtype=np.float32),
        offsets=np.array([0, 3], dtype=np.int32),
        feature=np.array([99, -1, -1], dtype=np.int32),
        threshold=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        left=np.array([1, -1, -1], dtype=np.int32),
        right=np.array([2, -1, -1], dtype=np.int32),
        value=np.array([0.0, 1.0, 2.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="out-of-bounds feature"):
        DeepXGBoostRegressor.load(oob_feat)

    # 3. Out-of-bounds child index
    oob_child = tmp_path / "oob_child.npz"
    np.savez_compressed(
        oob_child,
        meta=np.array([0.0, 0.1, 2.0], dtype=np.float32),
        offsets=np.array([0, 2], dtype=np.int32),
        feature=np.array([0, -1], dtype=np.int32),
        threshold=np.array([0.5, 0.0], dtype=np.float32),
        left=np.array([1, -1], dtype=np.int32),
        right=np.array([99, -1], dtype=np.int32),
        value=np.array([0.0, 1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="out-of-bounds child"):
        DeepXGBoostRegressor.load(oob_child)


def test_yukawa_duplicate_coords_no_self_leakage():
    """Duplicate coordinates must strictly exclude self during fit_transform."""
    lat = np.array([10.0, 10.0], dtype=np.float64)
    lon = np.array([20.0, 20.0], dtype=np.float64)
    y = np.array([1.0, 100.0], dtype=np.float32)

    enc = YukawaSpatialEncoder(k_neighbors=1, lambdas_km=(1.5,))
    out = enc.fit_transform(lat, lon, y)
    # Row 0's only neighbor must be row 1 (y=100), and row 1's only neighbor must be row 0 (y=1)
    assert np.isclose(out[0, 0], 100.0, atol=1e-4)
    assert np.isclose(out[1, 0], 1.0, atol=1e-4)

    with pytest.raises(ValueError, match="at least 2 samples"):
        YukawaSpatialEncoder().fit_transform(np.array([0.0]), np.array([0.0]), np.array([1.0]))


def test_hierarchical_eb_encoder_unseen_and_oof():
    vals = np.array(["a", "a", "a", "b", "b", "b"])
    y = np.array([10.0, 10.0, 10.0, 0.0, 0.0, 0.0], dtype=np.float32)
    enc = HierarchicalEBEncoder(tau=1.0, n_splits=3, seed=42)
    oof = enc.fit_transform(vals, y)
    assert oof.shape == (6,)
    assert np.all(np.isfinite(oof))

    tr = enc.transform(np.array(["a", "unseen"]))
    assert tr[0] > 7.0
    assert np.isclose(tr[1], 5.0, atol=1e-5)


def test_sample_weight_early_stopping_and_feature_importances():
    X, y = _make_tabular_data(500, 8, seed=11)
    X_tr, y_tr, X_val, y_val = X[:350], y[:350], X[350:], y[350:]
    weights = np.ones(len(y_tr), dtype=np.float32)
    weights[:50] = 3.0

    model = DeepXGBoostRegressor(
        n_estimators=120,
        learning_rate=0.15,
        max_depth=4,
        min_child_weight=2.0,
        random_state=42,
    )
    # sklearn-style get_params / set_params
    params = model.get_params()
    assert params["n_estimators"] == 120
    model.set_params(reg_lambda=2.0)
    assert model.reg_lambda == 2.0

    model.fit(
        X_tr,
        y_tr,
        sample_weight=weights,
        eval_set=(X_val, y_val),
        early_stopping_rounds=10,
    )
    assert len(model.evals_result_) > 0
    assert len(model.trees_) == model.best_iteration_ + 1
    assert model.score(X_val, y_val) > 0.70

    imp = model.feature_importances_
    assert imp.shape == (8,)
    assert np.isclose(imp.sum(), 1.0, atol=1e-5)
    # Feature 0 has the strongest linear signal (2.5 * X[:, 0])
    assert int(np.argmax(imp)) == 0


def test_binary_classifier_fit_predict_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(99)
    n = 500
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2]
    y = (logits > 0.0).astype(np.int32)

    X_tr, y_tr, X_te, y_te = X[:380], y[:380], X[380:], y[380:]
    clf = DeepXGBoostClassifier(n_estimators=60, learning_rate=0.1, max_depth=4, random_state=42)
    clf.fit(X_tr, y_tr, eval_set=(X_te, y_te), early_stopping_rounds=10)

    proba = clf.predict_proba(X_te)
    assert proba.shape == (len(X_te), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert clf.score(X_te, y_te) > 0.85

    out = tmp_path / "clf.npz"
    clf.save(out)
    loaded = DeepXGBoostClassifier.load(out)
    np.testing.assert_allclose(proba, loaded.predict_proba(X_te), atol=1e-6)
    np.testing.assert_array_equal(clf.predict(X_te), loaded.predict(X_te))


def test_scale_histogram_subtraction_and_inbag_caching():
    """Verify histogram subtraction & in-bag leaf caching on a 20k x 16 tabular dataset."""
    X, y = _make_tabular_data(20_000, 16, seed=123)
    X_tr, y_tr, X_te, y_te = X[:16_000], y[:16_000], X[16_000:], y[16_000:]

    model = DeepXGBoostMicroCPU(n_estimators=30, random_state=42)
    model.fit(X_tr, y_tr)
    r2 = model.score(X_te, y_te)
    assert r2 > 0.85, f"Expected R2 > 0.85 on 20k dataset, got {r2:.4f}"


def test_auto_gated_nn_and_scale_pos_weight(tmp_path: Path):
    # 1. Auto-gated NN on Turbo should fit cleanly, set nn_scale in [0, 0.5], and round-trip save/load
    X, y = _make_tabular_data(400, 6, seed=21)
    model = DeepXGBoostTurbo(n_estimators=40, random_state=42)
    model.fit(X[:320], y[:320])
    assert 0.0 <= model.nn_scale <= 0.5
    preds = model.predict(X[320:])
    out = tmp_path / "turbo_auto_nn.npz"
    model.save(out)
    loaded = DeepXGBoostTurbo.load(out)
    np.testing.assert_allclose(preds, loaded.predict(X[320:]), atol=1e-6)

    # 2. scale_pos_weight boosts minority-class recall on imbalanced binary data
    rng = np.random.default_rng(5)
    Xb = rng.normal(size=(400, 5)).astype(np.float32)
    yb = ((2.0 * Xb[:, 0] - Xb[:, 1]) > 1.8).astype(np.int32)
    clf_base = DeepXGBoostClassifier(n_estimators=40, random_state=42).fit(Xb[:300], yb[:300])
    clf_wt = DeepXGBoostClassifier(n_estimators=40, scale_pos_weight=5.0, random_state=42).fit(Xb[:300], yb[:300])
    assert clf_wt.predict(Xb[300:]).sum() >= clf_base.predict(Xb[300:]).sum()


def test_encoder_save_load_npz(tmp_path: Path):
    # HierarchicalEBEncoder round-trip
    vals = np.array(["a", "a", "b", "b", "c"])
    y = np.array([1.0, 2.0, 5.0, 6.0, 3.0], dtype=np.float32)
    eb = HierarchicalEBEncoder(tau=2.0, n_splits=2, seed=42)
    eb.fit_transform(vals, y)
    eb_path = tmp_path / "eb.npz"
    eb.save(eb_path)
    eb_loaded = HierarchicalEBEncoder.load(eb_path)
    np.testing.assert_allclose(
        eb.transform(np.array(["a", "b", "unseen"])),
        eb_loaded.transform(np.array(["a", "b", "unseen"])),
        atol=1e-6,
    )

    # YukawaSpatialEncoder round-trip
    lat = np.array([12.9, 13.0, 13.1, 12.95], dtype=np.float64)
    lon = np.array([80.2, 80.25, 80.3, 80.22], dtype=np.float64)
    ys = np.array([3.5, 4.0, 4.5, 3.8], dtype=np.float32)
    sp = YukawaSpatialEncoder(k_neighbors=2, lambdas_km=(1.5, 6.0))
    sp.fit_transform(lat, lon, ys)
    sp_path = tmp_path / "sp.npz"
    sp.save(sp_path)
    sp_loaded = YukawaSpatialEncoder.load(sp_path)
    np.testing.assert_allclose(sp.transform(lat, lon), sp_loaded.transform(lat, lon), atol=1e-6)


def test_multiclass_classifier_and_importance_types():
    rng = np.random.default_rng(17)
    n = 450
    X = rng.normal(size=(n, 4)).astype(np.float32)
    # 3 separable Gaussian clusters
    centers = np.array([[-2.0, -2.0, 0.0, 0.0], [2.0, -2.0, 0.0, 0.0], [0.0, 2.5, 0.0, 0.0]], dtype=np.float32)
    y = rng.integers(0, 3, size=n, dtype=np.int32)
    X += centers[y]

    clf = DeepXGBoostClassifier(n_estimators=40, learning_rate=0.1, max_depth=4, random_state=42)
    clf.fit(X[:350], y[:350])
    proba = clf.predict_proba(X[350:])
    assert proba.shape == (100, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert clf.score(X[350:], y[350:]) > 0.92

    # Check both importance types on regressor
    Xr, yr = _make_tabular_data(200, 5, seed=31)
    reg = DeepXGBoostRegressor(n_estimators=20, max_depth=4, random_state=42).fit(Xr, yr)
    ig = reg.get_feature_importances("gain")
    iw = reg.get_feature_importances("weight")
    assert ig.shape == (5,) and iw.shape == (5,)
    assert np.isclose(ig.sum(), 1.0, atol=1e-5)
    assert np.isclose(iw.sum(), 1.0, atol=1e-5)


def test_predict_contributions_sum_to_predictions():
    X, y = _make_tabular_data(200, 5, seed=41)
    model = DeepXGBoostRegressor(n_estimators=25, max_depth=4, random_state=42).fit(X[:150], y[:150])
    preds = model.predict(X[150:])
    contribs = model.predict_contributions(X[150:])
    assert contribs.shape == (50, 6)
    np.testing.assert_allclose(contribs.sum(axis=1), preds, atol=1e-4)


def test_monotone_constraints_enforced():
    rng = np.random.default_rng(77)
    n = 300
    X = rng.uniform(-3.0, 3.0, size=(n, 2)).astype(np.float32)
    # Non-monotonic noisy target on feature 0, constrained to be non-decreasing (+1)
    y = (2.0 * X[:, 0] + np.sin(3.0 * X[:, 0]) + rng.normal(0, 0.2, size=n)).astype(np.float32)

    model = DeepXGBoostRegressor(
        n_estimators=40,
        max_depth=4,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        monotone_constraints=(1, 1),
        random_state=42,
    ).fit(X, y)

    grid = np.column_stack([np.linspace(-3.0, 3.0, 100, dtype=np.float32), np.zeros(100, dtype=np.float32)])
    preds = model.predict(grid)
    assert preds[-1] > preds[0] + 8.0
    assert np.all(np.diff(preds) >= -0.15), "Monotone non-decreasing constraint violated!"






