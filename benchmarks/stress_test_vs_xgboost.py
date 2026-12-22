"""Extreme Industry-Grade Stress Test: Full-C++ DEEPXGBoost vs XGBoost 3.4."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from deepxgboost import (
    DeepXGBoostClassifier,
    DeepXGBoostMicroCPU,
    DeepXGBoostRegressor,
    DeepXGBoostTurbo,
    HierarchicalEBEncoder,
)
from deepxgboost._cpp_backend import HAS_CPP

DATA_ROOT = REPO_ROOT / "Tabular_Data_Analysis_and_ML-main" / "data"


def _encode_fold(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    y_tr: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    tr_parts = [tr_df[num_cols].to_numpy(dtype=np.float32)] if num_cols else []
    te_parts = [te_df[num_cols].to_numpy(dtype=np.float32)] if num_cols else []
    for c in cat_cols:
        enc = HierarchicalEBEncoder(tau=5.0, n_splits=5, seed=42)
        tr_c = tr_df[c].fillna("__MISSING__").astype(str).to_numpy()
        te_c = te_df[c].fillna("__MISSING__").astype(str).to_numpy()
        tr_parts.append(enc.fit_transform(tr_c, y_tr.astype(np.float32))[:, None])
        te_parts.append(enc.transform(te_c)[:, None])
    return np.hstack(tr_parts).astype(np.float32), np.hstack(te_parts).astype(np.float32)


def _save_load_bench(model, is_xgb: bool) -> tuple[float, float]:
    suffix = ".ubj" if is_xgb else ".npz"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        p = tf.name
    try:
        if is_xgb:
            model.save_model(p)
            size_kb = os.path.getsize(p) / 1024.0
            t0 = time.perf_counter()
            m2 = type(model)()
            m2.load_model(p)
            load_ms = (time.perf_counter() - t0) * 1000.0
        else:
            model.save(p)
            size_kb = os.path.getsize(p) / 1024.0
            t0 = time.perf_counter()
            type(model).load(p)
            load_ms = (time.perf_counter() - t0) * 1000.0
        return size_kb, load_ms
    finally:
        if os.path.exists(p):
            os.remove(p)


def cv_regression(
    X_df: pd.DataFrame,
    y: np.ndarray,
    nan_rate: float = 0.0,
    outlier_rate: float = 0.0,
) -> dict:
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(42)

    builders = {
        "DEEPXGBoost Turbo": (lambda: DeepXGBoostTurbo(random_state=42), False),
        "DEEPXGBoost MicroCPU": (lambda: DeepXGBoostMicroCPU(random_state=42), False),
        "XGBoost 3.4 (1-thread)": (
            lambda: xgb.XGBRegressor(
                n_estimators=80, learning_rate=0.09, max_depth=5, max_bin=128,
                min_child_weight=6.0, subsample=0.85, colsample_bytree=0.80,
                reg_lambda=3.0, reg_alpha=0.5, tree_method="hist", n_jobs=1, random_state=42,
            ),
            True,
        ),
    }

    out: dict = {}
    for name, (fn, is_xgb) in builders.items():
        rmses, r2s, tr_ms, inf_ms = [], [], [], []
        size_kb, load_ms = 0.0, 0.0
        for fold, (tr_i, te_i) in enumerate(kf.split(X_df)):
            y_tr_f = y[tr_i].copy()
            y_te_f = y[te_i].copy()
            X_tr, X_te = _encode_fold(X_df.iloc[tr_i], X_df.iloc[te_i], y_tr_f, num_cols, cat_cols)

            if nan_rate > 0.0:
                X_tr[rng.random(X_tr.shape) < nan_rate] = np.nan
                X_te[rng.random(X_te.shape) < nan_rate] = np.nan
            if outlier_rate > 0.0:
                n_out = max(1, int(outlier_rate * len(y_tr_f)))
                o_idx = rng.choice(len(y_tr_f), size=n_out, replace=False)
                y_tr_f[o_idx] += 5.0 * float(np.std(y_tr_f))

            m = fn()
            t0 = time.perf_counter()
            m.fit(X_tr, y_tr_f)
            tr_ms.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            pred = m.predict(X_te)
            inf_ms.append((time.perf_counter() - ti0) * 1000.0)

            rmses.append(math.sqrt(float(np.mean((y_te_f - pred) ** 2))))
            r2s.append(float(r2_score(y_te_f, pred)))
            if fold == 0:
                size_kb, load_ms = _save_load_bench(m, is_xgb)

        out[name] = {
            "rmse_mean": float(np.mean(rmses)),
            "rmse_std": float(np.std(rmses)),
            "r2_mean": float(np.mean(r2s)),
            "r2_std": float(np.std(r2s)),
            "train_ms": float(np.mean(tr_ms)),
            "infer_ms": float(np.mean(inf_ms)),
            "size_kb": size_kb,
            "load_ms": load_ms,
        }
    return out


def cv_binary(
    X_df: pd.DataFrame,
    y: np.ndarray,
    nan_rate: float = 0.0,
) -> dict:
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(42)

    builders = {
        "DEEPXGBoost Classifier": (
            lambda: DeepXGBoostClassifier(
                n_estimators=80, learning_rate=0.09, max_depth=5, max_bin=128,
                min_child_weight=1.0, subsample=0.85, colsample_bytree=0.80,
                reg_lambda=3.0, reg_alpha=0.5, random_state=42,
            ),
            False,
        ),
        "XGBoost 3.4 (1-thread)": (
            lambda: xgb.XGBClassifier(
                n_estimators=80, learning_rate=0.09, max_depth=5, max_bin=128,
                min_child_weight=1.0, subsample=0.85, colsample_bytree=0.80,
                reg_lambda=3.0, reg_alpha=0.5, tree_method="hist", n_jobs=1,
                eval_metric="logloss", random_state=42,
            ),
            True,
        ),
    }

    out: dict = {}
    for name, (fn, is_xgb) in builders.items():
        oof_proba = np.zeros(len(y), dtype=np.float32)
        tr_ms, inf_ms = [], []
        size_kb, load_ms = 0.0, 0.0
        for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
            X_tr, X_te = _encode_fold(X_df.iloc[tr_i], X_df.iloc[te_i], y[tr_i], num_cols, cat_cols)
            if nan_rate > 0.0:
                X_tr[rng.random(X_tr.shape) < nan_rate] = np.nan
                X_te[rng.random(X_te.shape) < nan_rate] = np.nan

            m = fn()
            t0 = time.perf_counter()
            m.fit(X_tr, y[tr_i])
            tr_ms.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            p = m.predict_proba(X_te)[:, 1]
            inf_ms.append((time.perf_counter() - ti0) * 1000.0)
            oof_proba[te_i] = p

            if fold == 0:
                size_kb, load_ms = _save_load_bench(m, is_xgb)

        oof_pred = (oof_proba >= 0.5).astype(np.int32)
        out[name] = {
            "accuracy": float(accuracy_score(y, oof_pred)),
            "roc_auc": float(roc_auc_score(y, oof_proba)),
            "f1": float(f1_score(y, oof_pred)),
            "logloss": float(log_loss(y, np.clip(oof_proba, 1e-7, 1.0 - 1e-7))),
            "cm": confusion_matrix(y, oof_pred).tolist(),
            "train_ms": float(np.mean(tr_ms)),
            "infer_ms": float(np.mean(inf_ms)),
            "size_kb": size_kb,
            "load_ms": load_ms,
        }
    return out


def stress_100k_scale() -> dict:
    rng = np.random.default_rng(7)
    n, p = 100_000, 32
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.05] = np.nan
    y = (
        2.0 * np.nan_to_num(X[:, 0])
        - 1.5 * np.maximum(np.nan_to_num(X[:, 1]), 0.0)
        + np.nan_to_num(X[:, 2]) * np.nan_to_num(X[:, 3])
        + rng.normal(0, 0.3, size=n)
    ).astype(np.float32)
    X_tr, y_tr, X_te, y_te = X[:80_000], y[:80_000], X[80_000:], y[80_000:]

    models = {
        "DEEPXGBoost (100xD6)": (
            DeepXGBoostRegressor(
                n_estimators=100, learning_rate=0.08, max_depth=6, max_bin=128,
                subsample=0.8, colsample_bytree=0.8, random_state=42,
            ),
            False,
        ),
        "XGBoost 3.4 (100xD6, 1-thread)": (
            xgb.XGBRegressor(
                n_estimators=100, learning_rate=0.08, max_depth=6, max_bin=128,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=1, random_state=42,
            ),
            True,
        ),
    }

    out = {}
    for name, (m, is_xgb) in models.items():
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000.0

        latencies = []
        for _ in range(5):
            ti0 = time.perf_counter()
            pred = m.predict(X_te)
            latencies.append((time.perf_counter() - ti0) * 1000.0)
        size_kb, load_ms = _save_load_bench(m, is_xgb)

        out[name] = {
            "r2": float(r2_score(y_te, pred)),
            "rmse": math.sqrt(float(np.mean((y_te - pred) ** 2))),
            "train_ms": train_ms,
            "rows_per_sec": float(len(X_tr) / (train_ms / 1000.0)),
            "infer_ms_20k": float(np.median(latencies)),
            "size_kb": size_kb,
            "load_ms": load_ms,
        }
    return out


def main():
    print(f"HAS_CPP = {HAS_CPP}", flush=True)
    results = {}

    # 1. Iowa House Prices (Clean + 50% NaN Stress + 5% Outlier Stress)
    df_iowa = pd.read_csv(DATA_ROOT / "predict_iowa_house_price" / "train.csv")
    y_iowa = np.log1p(df_iowa["SalePrice"].to_numpy(dtype=np.float32))
    X_iowa = df_iowa.drop(columns=["Id", "SalePrice"])
    results["iowa_5fold"] = cv_regression(X_iowa, y_iowa)
    results["iowa_nan50_stress"] = cv_regression(X_iowa, y_iowa, nan_rate=0.50)
    results["iowa_outlier5_stress"] = cv_regression(X_iowa, y_iowa, outlier_rate=0.05)

    # 2. Gym Class Attendance (5-Fold Stratified CV)
    df_gym = pd.read_csv(DATA_ROOT / "predicting_gym_class_attendance" / "fitness_class_2212.csv")
    df_gym["days_before"] = df_gym["days_before"].astype(str).str.replace(" days", "", regex=False).astype(float)
    y_gym = df_gym["attended"].to_numpy(dtype=np.int32)
    X_gym = df_gym.drop(columns=["booking_id", "attended"])
    results["gym_5fold"] = cv_binary(X_gym, y_gym)

    # 3. Song Genre (5-Fold Stratified CV + 50% NaN Stress)
    df_song = pd.read_csv(DATA_ROOT / "predict_song_classification" / "fma-rock-vs-hiphop.csv")
    y_song = (df_song["genre_top"] == "Hip-Hop").to_numpy(dtype=np.int32)
    drop_cols = ["track_id", "genre_top", "genres", "genres_all", "title", "information"]
    X_song = df_song.drop(columns=[c for c in drop_cols if c in df_song.columns])
    results["song_5fold"] = cv_binary(X_song, y_song)

    # 4. Iris (Binary: Iris-virginica vs Rest, 5-Fold Stratified CV)
    df_iris = pd.read_csv(DATA_ROOT / "Iris.csv")
    y_iris = (df_iris["Species"] == "Iris-virginica").to_numpy(dtype=np.int32)
    X_iris = df_iris.drop(columns=["Id", "Species"])
    results["iris_5fold"] = cv_binary(X_iris, y_iris)

    # 5. Extreme 100k x 32 Scale Stress Test
    results["scale_100k"] = stress_100k_scale()

    out_json = Path(r"C:\Users\elang\.gemini\antigravity\brain\193f9856-1624-45b4-9f7c-488825576540\stress_results.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
