"""End-to-end brutally honest benchmark on Data1..Data7: DEEPXGBoost (C++17) vs XGBoost 3.4."""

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
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from deepxgboost import (
    DeepXGBoostClassifier,
    DeepXGBoostMicroCPU,
    DeepXGBoostTurbo,
    HierarchicalEBEncoder,
)
from deepxgboost._cpp_backend import HAS_CPP

DATA_DIR = REPO_ROOT / "Data"


def _size_kb(save_fn, suffix: str) -> float:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        p = tf.name
    try:
        save_fn(p)
        return os.path.getsize(p) / 1024.0
    finally:
        if os.path.exists(p):
            os.remove(p)


def _encode(tr_df: pd.DataFrame, te_df: pd.DataFrame, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_cols = tr_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in tr_df.columns if c not in num_cols]
    tr_p = [tr_df[num_cols].to_numpy(dtype=np.float32)] if num_cols else []
    te_p = [te_df[num_cols].to_numpy(dtype=np.float32)] if num_cols else []
    for c in cat_cols:
        enc = HierarchicalEBEncoder(tau=5.0, n_splits=5, seed=42)
        tr_c = tr_df[c].fillna("__MISSING__").astype(str).to_numpy()
        te_c = te_df[c].fillna("__MISSING__").astype(str).to_numpy()
        tr_p.append(enc.fit_transform(tr_c, y_tr.astype(np.float32))[:, None])
        te_p.append(enc.transform(te_c)[:, None])
    return np.hstack(tr_p).astype(np.float32), np.hstack(te_p).astype(np.float32)


def run_reg(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    out = {"task": "regression", "shape": [int(X_tr.shape[0] + X_te.shape[0]), int(X_tr.shape[1])], "models": {}}
    models = [
        ("DEEPXGBoost Turbo", DeepXGBoostTurbo(n_estimators=80, max_depth=5, random_state=42), False),
        ("DEEPXGBoost MicroCPU", DeepXGBoostMicroCPU(n_estimators=55, max_depth=4, random_state=42), False),
        (
            "XGBoost 3.4 (hist)",
            xgb.XGBRegressor(
                n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=3.0, reg_alpha=0.5,
                tree_method="hist", n_jobs=-1, random_state=42,
            ),
            True,
        ),
    ]
    for mname, m, is_xgb in models:
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0
        ti0 = time.perf_counter()
        pred = m.predict(X_te)
        inf_ms = (time.perf_counter() - ti0) * 1000.0
        r2 = float(r2_score(y_te, pred))
        rmse = math.sqrt(float(np.mean((y_te - pred) ** 2)))
        kb = _size_kb(m.save_model if is_xgb else m.save, ".ubj" if is_xgb else ".npz")
        out["models"][mname] = {"r2": r2, "rmse": rmse, "train_ms": tr_ms, "infer_ms": inf_ms, "size_kb": kb}
        print(f"  [{name}] {mname:<22s} | R2={r2:7.4f} | RMSE={rmse:8.4f} | Tr={tr_ms:7.1f}ms | Inf={inf_ms:5.1f}ms | {kb:5.1f}KB", flush=True)
    return out


def run_clf(
    name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_cls: int
) -> dict:
    out = {"task": "multiclass" if n_cls > 2 else "binary", "shape": [int(len(y_tr) + len(y_te)), int(X_tr.shape[1])], "models": {}}
    models = [
        ("DEEPXGBoost Clf", DeepXGBoostClassifier(n_estimators=80, max_depth=5, random_state=42), False),
        (
            "XGBoost 3.4 (hist)",
            xgb.XGBClassifier(
                n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=3.0, reg_alpha=0.5,
                tree_method="hist", n_jobs=-1,
                eval_metric="logloss" if n_cls == 2 else "mlogloss",
                random_state=42,
            ),
            True,
        ),
    ]
    for mname, m, is_xgb in models:
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0
        ti0 = time.perf_counter()
        proba = m.predict_proba(X_te)
        inf_ms = (time.perf_counter() - ti0) * 1000.0
        pred = m.predict(X_te)
        acc = float(accuracy_score(y_te, pred))
        ll = float(log_loss(y_te, np.clip(proba, 1e-7, 1.0 - 1e-7)))
        auc = float(roc_auc_score(y_te, proba[:, 1]) if n_cls == 2 else roc_auc_score(y_te, proba, multi_class="ovr"))
        f1 = float(f1_score(y_te, pred, average="binary" if n_cls == 2 else "macro"))
        cm = confusion_matrix(y_te, pred).tolist()
        kb = _size_kb(m.save_model if is_xgb else m.save, ".ubj" if is_xgb else ".npz") if (is_xgb or n_cls == 2) else 0.0
        out["models"][mname] = {
            "accuracy": acc, "roc_auc": auc, "f1": f1, "logloss": ll,
            "train_ms": tr_ms, "infer_ms": inf_ms, "size_kb": kb, "cm": cm,
        }
        print(f"  [{name}] {mname:<22s} | Acc={acc:.4f} | AUC={auc:.4f} | F1={f1:.4f} | LL={ll:.4f} | Tr={tr_ms:7.1f}ms | Inf={inf_ms:5.1f}ms | {kb:5.1f}KB", flush=True)
    return out


def main() -> None:
    print(f"HAS_CPP = {HAS_CPP}", flush=True)
    results = {}

    # Data1: drug200.csv (5-class classification)
    df1 = pd.read_csv(DATA_DIR / "Data1" / "drug200.csv")
    labels1 = sorted(df1["Drug"].unique())
    y1 = df1["Drug"].map({k: i for i, k in enumerate(labels1)}).to_numpy(dtype=np.int32)
    X1_tr_df, X1_te_df, y1_tr, y1_te = train_test_split(df1.drop(columns=["Drug"]), y1, test_size=0.25, stratify=y1, random_state=42)
    X1_tr, X1_te = _encode(X1_tr_df, X1_te_df, y1_tr)
    results["Data1_drug200"] = run_clf("Data1 Drug (5-cls)", X1_tr, y1_tr, X1_te, y1_te, n_cls=len(labels1))
    results["Data1_drug200"]["labels"] = labels1

    # Data3: sp500_stocks.csv (Regression, extreme NaN)
    df3 = pd.read_csv(DATA_DIR / "Data3" / "sp500_stocks.csv", nrows=100_000)
    df3 = df3.dropna(subset=["Close"]).reset_index(drop=True)
    y3 = df3["Close"].to_numpy(dtype=np.float32)
    X3_df = df3[["Open", "High", "Low", "Volume", "Symbol"]]
    X3_tr_df, X3_te_df, y3_tr, y3_te = train_test_split(X3_df, y3, test_size=0.2, random_state=42)
    X3_tr, X3_te = _encode(X3_tr_df, X3_te_df, y3_tr)
    results["Data3_sp500"] = run_reg("Data3 SP500", X3_tr, y3_tr, X3_te, y3_te)

    # Data4: student_performance.csv (Regression, 100k sample)
    df4 = pd.read_csv(DATA_DIR / "Data4" / "student_performance.csv", nrows=100_000)
    y4 = df4["total_score"].to_numpy(dtype=np.float32)
    X4 = df4[["weekly_self_study_hours", "attendance_percentage", "class_participation"]].to_numpy(dtype=np.float32)
    X4_tr, X4_te, y4_tr, y4_te = train_test_split(X4, y4, test_size=0.2, random_state=42)
    results["Data4_student"] = run_reg("Data4 Student (100k)", X4_tr, y4_tr, X4_te, y4_te)

    # Data5: train.csv / test.csv (1D smooth regression, 50k sample)
    df5_tr = pd.read_csv(DATA_DIR / "Data5" / "train.csv", nrows=50_000).dropna()
    df5_te = pd.read_csv(DATA_DIR / "Data5" / "test.csv", nrows=20_000).dropna()
    results["Data5_xy"] = run_reg(
        "Data5 X->Y (70k)",
        df5_tr[["x"]].to_numpy(dtype=np.float32), df5_tr["y"].to_numpy(dtype=np.float32),
        df5_te[["x"]].to_numpy(dtype=np.float32), df5_te["y"].to_numpy(dtype=np.float32),
    )

    # Data6: traffic.csv (Ultra-wide 861 numeric features)
    df6 = pd.read_csv(DATA_DIR / "Data6" / "traffic.csv", nrows=10_000)
    num_cols6 = [c for c in df6.columns if c != "Date"]
    target6 = num_cols6[-1]
    feat6 = num_cols6[:-1]
    X6 = df6[feat6].to_numpy(dtype=np.float32)
    y6 = df6[target6].to_numpy(dtype=np.float32)
    X6_tr, X6_te, y6_tr, y6_te = train_test_split(X6, y6, test_size=0.2, random_state=42)
    results["Data6_traffic_wide"] = run_reg("Data6 Traffic (861 cols)", X6_tr, y6_tr, X6_te, y6_te)

    # Data7: Credit Default (Imbalanced Binary Classification)
    app = pd.read_csv(DATA_DIR / "Data7" / "application_record.csv")
    cred = pd.read_csv(DATA_DIR / "Data7" / "credit_record.csv")
    # Label 1 if ever >= 60 days past due (STATUS in 2,3,4,5)
    cred["bad"] = cred["STATUS"].isin(["2", "3", "4", "5"]).astype(np.int32)
    tgt = cred.groupby("ID")["bad"].max().reset_index()
    df7 = app.merge(tgt, on="ID", how="inner")
    y7 = df7["bad"].to_numpy(dtype=np.int32)
    X7_df = df7.drop(columns=["ID", "bad"])
    X7_tr_df, X7_te_df, y7_tr, y7_te = train_test_split(X7_df, y7, test_size=0.2, stratify=y7, random_state=42)
    X7_tr, X7_te = _encode(X7_tr_df, X7_te_df, y7_tr)
    results["Data7_credit"] = run_clf("Data7 Credit Default", X7_tr, y7_tr, X7_te, y7_te, n_cls=2)

    out_path = Path(r"C:\Users\elang\.gemini\antigravity\brain\193f9856-1624-45b4-9f7c-488825576540\data1_to_7_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
