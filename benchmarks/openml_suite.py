"""Automated unbiased tabular benchmark suite: DEEPXGBoost vs XGBoost (optional LightGBM)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)
from sklearn.metrics import accuracy_score, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import xgboost as xgb
from deepxgboost import DeepXGBoostClassifier, DeepXGBoostMicroCPU, DeepXGBoostTurbo
from deepxgboost._cpp_backend import HAS_CPP


def _size_kb(save_fn, suffix: str) -> float:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        p = tf.name
    try:
        save_fn(p)
        return os.path.getsize(p) / 1024.0
    finally:
        if os.path.exists(p):
            os.remove(p)


def bench_regression_suite(use_openml: bool = False) -> None:
    datasets: list[tuple[str, np.ndarray, np.ndarray]] = []
    d = load_diabetes()
    datasets.append(("Diabetes (442x10)", d.data.astype(np.float32), d.target.astype(np.float32)))

    if use_openml:
        for name, data_id in [("Concrete (1030x8)", 4353), ("Airfoil (1503x5)", 44957)]:
            try:
                oml = fetch_openml(data_id=data_id, as_frame=False, parser="auto")
                X = np.asarray(oml.data, dtype=np.float32)
                y = np.asarray(oml.target, dtype=np.float32)
                datasets.append((name, X, y))
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[skip] {name}: {exc}")

    print(f"\n=== REGRESSION SUITE (5-Fold CV, HAS_CPP={HAS_CPP}) ===")
    print(f"{'Dataset':<22s} | {'Model':<22s} | {'R2':>7s} | {'RMSE':>8s} | {'Train(ms)':>9s} | {'Size(KB)':>8s}")
    print("-" * 92)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for ds_name, X, y in datasets:
        for m_name, fn, is_xgb in [
            ("DEEPXGBoost Turbo", lambda: DeepXGBoostTurbo(random_state=42), False),
            ("DEEPXGBoost MicroCPU", lambda: DeepXGBoostMicroCPU(random_state=42), False),
            (
                "XGBoost 3.4 (hist)",
                lambda: xgb.XGBRegressor(
                    n_estimators=80, learning_rate=0.09, max_depth=5, max_bin=128,
                    subsample=0.85, colsample_bytree=0.80, reg_lambda=3.0, reg_alpha=0.5,
                    tree_method="hist", n_jobs=1, random_state=42,
                ),
                True,
            ),
        ]:
            r2s, rmses, tr_ms = [], [], []
            kb = 0.0
            for fold, (tr, te) in enumerate(kf.split(X)):
                m = fn()
                t0 = time.perf_counter()
                m.fit(X[tr], y[tr])
                tr_ms.append((time.perf_counter() - t0) * 1000.0)
                pred = m.predict(X[te])
                r2s.append(float(r2_score(y[te], pred)))
                rmses.append(math.sqrt(float(np.mean((y[te] - pred) ** 2))))
                if fold == 0:
                    kb = _size_kb(m.save_model if is_xgb else m.save, ".ubj" if is_xgb else ".npz")
            print(
                f"{ds_name:<22s} | {m_name:<22s} | {np.mean(r2s):7.4f} | {np.mean(rmses):8.4f} | "
                f"{np.mean(tr_ms):9.1f} | {kb:8.1f}"
            )


def bench_classification_suite() -> None:
    datasets: list[tuple[str, np.ndarray, np.ndarray]] = []
    bc = load_breast_cancer()
    datasets.append(("BreastCancer (569x30)", bc.data.astype(np.float32), bc.target.astype(np.int32)))
    iris = load_iris()
    datasets.append(("Iris-3cls (150x4)", iris.data.astype(np.float32), iris.target.astype(np.int32)))
    wine = load_wine()
    datasets.append(("Wine-3cls (178x13)", wine.data.astype(np.float32), wine.target.astype(np.int32)))

    print(f"\n=== CLASSIFICATION SUITE (5-Fold Stratified CV, HAS_CPP={HAS_CPP}) ===")
    print(f"{'Dataset':<22s} | {'Model':<22s} | {'Acc':>7s} | {'AUC':>7s} | {'LogLoss':>7s} | {'Train(ms)':>9s}")
    print("-" * 88)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for ds_name, X, y in datasets:
        n_cls = len(np.unique(y))
        eval_m = "logloss" if n_cls == 2 else "mlogloss"
        for m_name, fn in [
            ("DEEPXGBoost Clf", lambda: DeepXGBoostClassifier(n_estimators=80, max_depth=5, random_state=42)),
            (
                "XGBoost 3.4 (hist)",
                lambda em=eval_m: xgb.XGBClassifier(
                    n_estimators=80, learning_rate=0.09, max_depth=5, max_bin=128,
                    subsample=0.85, colsample_bytree=0.80, reg_lambda=3.0, reg_alpha=0.5,
                    tree_method="hist", n_jobs=1, eval_metric=em,
                    random_state=42,
                ),
            ),
        ]:
            accs, aucs, lls, tr_ms = [], [], [], []
            for tr, te in skf.split(X, y):
                m = fn()
                t0 = time.perf_counter()
                m.fit(X[tr], y[tr])
                tr_ms.append((time.perf_counter() - t0) * 1000.0)
                proba = m.predict_proba(X[te])
                pred = m.predict(X[te])
                accs.append(float(accuracy_score(y[te], pred)))
                lls.append(float(log_loss(y[te], np.clip(proba, 1e-7, 1.0 - 1e-7))))
                if n_cls == 2:
                    aucs.append(float(roc_auc_score(y[te], proba[:, 1])))
                else:
                    aucs.append(float(roc_auc_score(y[te], proba, multi_class="ovr")))
            print(
                f"{ds_name:<22s} | {m_name:<22s} | {np.mean(accs):7.4f} | {np.mean(aucs):7.4f} | "
                f"{np.mean(lls):7.4f} | {np.mean(tr_ms):9.1f}"
            )


def main() -> None:
    use_openml = "--openml" in sys.argv
    bench_regression_suite(use_openml=use_openml)
    bench_classification_suite()


if __name__ == "__main__":
    main()
