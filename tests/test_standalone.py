"""End-to-end verification: runs DeepXGBoostTurbo & DeepXGBoostMicroCPU with ZERO xgboost dependency."""

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepxgboost import (
    DeepXGBoostMicroCPU,
    DeepXGBoostTurbo,
    HierarchicalEBEncoder,
    YukawaSpatialEncoder,
)

# Verify xgboost is NOT imported!
assert "xgboost" not in sys.modules, "xgboost must NOT be imported!"

DATA_PATH = Path(r"f:\Restaurent-ML\Dataset .csv")


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = df[df["Aggregate rating"] > 0].copy().reset_index(drop=True)
    df["Cuisines"] = df["Cuisines"].fillna("Unknown").astype(str)
    df["Restaurant Name"] = df["Restaurant Name"].fillna("Unknown").astype(str).str.strip()

    # Deterministic 80/20 split (pure NumPy)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    cut = int(0.8 * len(df))
    tr = df.iloc[perm[:cut]].reset_index(drop=True)
    te = df.iloc[perm[cut:]].reset_index(drop=True)

    y_tr = tr["Aggregate rating"].values.astype(np.float32)
    y_te = te["Aggregate rating"].values.astype(np.float32)
    v_tr = tr["Votes"].values.astype(np.float32)
    v_te = te["Votes"].values.astype(np.float32)
    w_tr = 0.15 + 0.85 * (v_tr / (v_tr + 20.0))

    # Build standalone physics + Empirical Bayes features (zero sklearn/xgboost)
    t_f0 = time.perf_counter()
    spat = YukawaSpatialEncoder(k_neighbors=16, lambdas_km=(1.5, 6.0))
    sp_tr = spat.fit_transform(tr["Latitude"].values, tr["Longitude"].values, y_tr, mass=v_tr)
    sp_te = spat.transform(te["Latitude"].values, te["Longitude"].values)

    eb_ci = HierarchicalEBEncoder(tau=8.0)
    ci_tr = eb_ci.fit_transform(tr["City"].values, y_tr, weights=w_tr)
    ci_te = eb_ci.transform(te["City"].values)

    eb_lo = HierarchicalEBEncoder(tau=6.0)
    lo_tr = eb_lo.fit_transform(tr["Locality"].values, y_tr, weights=w_tr, prior=ci_tr)
    lo_te = eb_lo.transform(te["Locality"].values, prior=ci_te)

    eb_br = HierarchicalEBEncoder(tau=2.2)
    br_tr = eb_br.fit_transform(tr["Restaurant Name"].values, y_tr, weights=w_tr, prior=lo_tr)
    br_te = eb_br.transform(te["Restaurant Name"].values, prior=lo_te)

    eb_cu = HierarchicalEBEncoder(tau=5.0)
    cu_tr = eb_cu.fit_transform(tr["Cuisines"].values, y_tr, weights=w_tr, prior=ci_tr)
    cu_te = eb_cu.transform(te["Cuisines"].values, prior=ci_te)

    def _pack(d, sp, ci, lo, br, cu, v):
        logv = np.log1p(np.clip(v, 0.0, None))
        logc = np.log1p(np.clip(d["Average Cost for two"].values.astype(np.float32), 0.0, None))
        tb = (d["Has Table booking"].astype(str).str.lower() == "yes").values.astype(np.float32)
        od = (d["Has Online delivery"].astype(str).str.lower() == "yes").values.astype(np.float32)
        q = 0.45 * br + 0.35 * sp[:, 0] + 0.20 * cu
        cred15 = ci + (v / (v + 15.0)) * (q - ci)
        cred50 = ci + (v / (v + 50.0)) * (q - ci)
        return np.column_stack([
            sp, ci, lo, br, cu, cred15, cred50,
            v, logv, logc, d["Price range"].values, tb, od, d["Restaurant ID"].values,
        ]).astype(np.float32)

    X_tr = _pack(tr, sp_tr, ci_tr, lo_tr, br_tr, cu_tr, v_tr)
    X_te = _pack(te, sp_te, ci_te, lo_te, br_te, cu_te, v_te)
    t_feat_ms = (time.perf_counter() - t_f0) * 1000.0

    print(f"xgboost imported? {'xgboost' in sys.modules}")
    print(f"Standalone features built in {t_feat_ms:.1f} ms | shape={X_tr.shape}")
    print("\nModel                         |   RMSE |    MAE |     R2 | Train(ms) | Infer(ms) | Nodes | .npz (KB)")
    print("-" * 100)

    for label, cls in [
        ("DeepXGBoostTurbo (standalone)", DeepXGBoostTurbo),
        ("DeepXGBoostMicroCPU (stand.)", DeepXGBoostMicroCPU),
    ]:
        model = cls(random_state=42)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0

        ti0 = time.perf_counter()
        for _ in range(10):
            pred = model.predict(X_te)
        inf_ms = ((time.perf_counter() - ti0) / 10.0) * 1000.0

        yp = np.clip(pred, 1.8, 4.9)
        rmse = math.sqrt(float(np.mean((y_te - yp) ** 2)))
        mae = float(np.mean(np.abs(y_te - yp)))
        ss_res = float(np.sum((y_te - yp) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            npz_path = tf.name
        model.save(npz_path)
        size_kb = os.path.getsize(npz_path) / 1024.0
        loaded = cls.load(npz_path)
        pred_loaded = loaded.predict(X_te)
        assert np.allclose(pred, pred_loaded, atol=1e-6), "Save/load mismatch!"
        os.remove(npz_path)

        print(
            f"{label:<29s} | {rmse:.4f} | {mae:.4f} | {r2:.4f} | {tr_ms:9.1f} | {inf_ms:9.2f} | {model.total_nodes_:5d} | {size_kb:9.1f}"
        )

    assert "xgboost" not in sys.modules, "xgboost was unexpectedly imported!"
    print("\nALL CHECKS PASSED — 100% standalone, zero xgboost dependency!")


if __name__ == "__main__":
    main()
