"""4-Way Industry Benchmark: DEEPXGBoost vs XGBoost 3.4 vs LightGBM 4.7 vs CatBoost 1.2."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, r2_score, roc_auc_score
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

D1 = REPO_ROOT / "Data"
D2 = REPO_ROOT / "Tabular_Data_Analysis_and_ML-main" / "data"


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


def _size_kb(m, kind: str) -> float:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        p = tf.name
    try:
        if kind == "deep":
            p = p + ".npz"
            m.save(p)
        elif kind == "xgb":
            m.save_model(p + ".ubj")
            p = p + ".ubj"
        elif kind == "lgb":
            m.booster_.save_model(p)
        elif kind == "cb":
            m.save_model(p)
        return os.path.getsize(p) / 1024.0
    except (OSError, ValueError, RuntimeError):
        return 0.0
    finally:
        for fp in (p, p + ".ubj", p + ".npz"):
            if os.path.exists(fp):
                os.remove(fp)


def bench_reg(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    models = [
        ("DEEPXGBoost", DeepXGBoostTurbo(n_estimators=80, max_depth=5, random_state=42), "deep"),
        ("DEEPXGB-Micro", DeepXGBoostMicroCPU(n_estimators=55, max_depth=4, random_state=42), "deep"),
        ("XGBoost", xgb.XGBRegressor(n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128, tree_method="hist", n_jobs=-1, random_state=42), "xgb"),
        ("LightGBM", lgb.LGBMRegressor(n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128, n_jobs=-1, random_state=42, verbose=-1), "lgb"),
        ("CatBoost", cb.CatBoostRegressor(iterations=80, depth=5, learning_rate=0.09, random_seed=42, verbose=0), "cb"),
    ]
    out = {"task": "reg", "models": {}}
    print(f"\n[{name}] ({X_tr.shape[0] + X_te.shape[0]:,} x {X_tr.shape[1]})", flush=True)
    for mname, m, kind in models:
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        pred = m.predict(X_te)
        inf_ms = (time.perf_counter() - t1) * 1000.0
        r2 = float(r2_score(y_te, pred))
        rmse = math.sqrt(float(np.mean((y_te - pred) ** 2)))
        kb = _size_kb(m, kind)
        out["models"][mname] = {"r2": r2, "rmse": rmse, "train_ms": tr_ms, "infer_ms": inf_ms, "size_kb": kb}
        print(f"  {mname:<14s} | R2={r2:7.4f} | RMSE={rmse:8.4f} | Tr={tr_ms:7.1f}ms | Inf={inf_ms:5.1f}ms | {kb:5.1f}KB", flush=True)
    return out


def bench_clf(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_cls: int) -> dict:
    models = [
        ("DEEPXGBoost", DeepXGBoostClassifier(n_estimators=80, max_depth=5, random_state=42), "deep"),
        ("XGBoost", xgb.XGBClassifier(n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128, tree_method="hist", n_jobs=-1, eval_metric="logloss" if n_cls == 2 else "mlogloss", random_state=42), "xgb"),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=80, max_depth=5, learning_rate=0.09, max_bin=128, n_jobs=-1, random_state=42, verbose=-1), "lgb"),
        ("CatBoost", cb.CatBoostClassifier(iterations=80, depth=5, learning_rate=0.09, random_seed=42, verbose=0), "cb"),
    ]
    out = {"task": "clf", "n_cls": n_cls, "models": {}}
    print(f"\n[{name}] ({len(y_tr) + len(y_te):,} x {X_tr.shape[1]}, {n_cls}-cls)", flush=True)
    for mname, m, kind in models:
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        tr_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        proba = m.predict_proba(X_te)
        inf_ms = (time.perf_counter() - t1) * 1000.0
        pred = m.predict(X_te).ravel()
        acc = float(accuracy_score(y_te, pred))
        ll = float(log_loss(y_te, np.clip(proba, 1e-7, 1.0 - 1e-7)))
        auc = float(roc_auc_score(y_te, proba[:, 1]) if n_cls == 2 else roc_auc_score(y_te, proba, multi_class="ovr"))
        kb = _size_kb(m, kind) if not (kind == "deep" and n_cls > 2) else 0.0
        out["models"][mname] = {"acc": acc, "auc": auc, "ll": ll, "train_ms": tr_ms, "infer_ms": inf_ms, "size_kb": kb}
        print(f"  {mname:<14s} | Acc={acc:.4f} | AUC={auc:.4f} | LL={ll:.4f} | Tr={tr_ms:7.1f}ms | Inf={inf_ms:5.1f}ms | {kb:5.1f}KB", flush=True)
    return out


def main() -> None:
    print(f"HAS_CPP={HAS_CPP} | XGB={xgb.__version__} | LGB={lgb.__version__} | CB={cb.__version__}", flush=True)
    res = {}

    # 1. Iowa House Prices
    df = pd.read_csv(D2 / "predict_iowa_house_price" / "train.csv")
    y = np.log1p(df["SalePrice"].to_numpy(dtype=np.float32))
    tr_d, te_d, y_tr, y_te = train_test_split(df.drop(columns=["Id", "SalePrice"]), y, test_size=0.2, random_state=42)
    res["Iowa"] = bench_reg("Iowa House Prices", *_encode(tr_d, te_d, y_tr), y_tr, y_te) if False else None
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["Iowa"] = bench_reg("Iowa House Prices", X_tr, y_tr, X_te, y_te)

    # 2. Data3 SP500
    df = pd.read_csv(D1 / "Data3" / "sp500_stocks.csv", nrows=100_000).dropna(subset=["Close"]).reset_index(drop=True)
    y = df["Close"].to_numpy(dtype=np.float32)
    tr_d, te_d, y_tr, y_te = train_test_split(df[["Open", "High", "Low", "Volume", "Symbol"]], y, test_size=0.2, random_state=42)
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["SP500"] = bench_reg("Data3 SP500", X_tr, y_tr, X_te, y_te)

    # 3. Data4 Student (100k)
    df = pd.read_csv(D1 / "Data4" / "student_performance.csv", nrows=100_000)
    X = df[["weekly_self_study_hours", "attendance_percentage", "class_participation"]].to_numpy(dtype=np.float32)
    y = df["total_score"].to_numpy(dtype=np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    res["Student"] = bench_reg("Data4 Student (100k)", X_tr, y_tr, X_te, y_te)

    # 4. Data5 X->Y (70k)
    dtr = pd.read_csv(D1 / "Data5" / "train.csv", nrows=50_000).dropna()
    dte = pd.read_csv(D1 / "Data5" / "test.csv", nrows=20_000).dropna()
    res["XY"] = bench_reg(
        "Data5 X->Y (70k)",
        dtr[["x"]].to_numpy(dtype=np.float32), dtr["y"].to_numpy(dtype=np.float32),
        dte[["x"]].to_numpy(dtype=np.float32), dte["y"].to_numpy(dtype=np.float32),
    )

    # 5. Data6 Traffic (861 cols)
    df = pd.read_csv(D1 / "Data6" / "traffic.csv", nrows=10_000)
    nc = [c for c in df.columns if c != "Date"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[nc[:-1]].to_numpy(dtype=np.float32), df[nc[-1]].to_numpy(dtype=np.float32), test_size=0.2, random_state=42
    )
    res["Traffic"] = bench_reg("Data6 Traffic (861 cols)", X_tr, y_tr, X_te, y_te)

    # 6. Gym Attendance (Binary)
    df = pd.read_csv(D2 / "predicting_gym_class_attendance" / "fitness_class_2212.csv")
    df["days_before"] = df["days_before"].astype(str).str.replace(" days", "", regex=False).astype(float)
    y = df["attended"].to_numpy(dtype=np.int32)
    tr_d, te_d, y_tr, y_te = train_test_split(df.drop(columns=["booking_id", "attended"]), y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["Gym"] = bench_clf("Gym Attendance", X_tr, y_tr, X_te, y_te, 2)

    # 7. Song Genre (Binary, 26.8% NaN)
    df = pd.read_csv(D2 / "predict_song_classification" / "fma-rock-vs-hiphop.csv")
    y = (df["genre_top"] == "Hip-Hop").to_numpy(dtype=np.int32)
    drop_c = [c for c in ["track_id", "genre_top", "genres", "genres_all", "title", "information"] if c in df.columns]
    tr_d, te_d, y_tr, y_te = train_test_split(df.drop(columns=drop_c), y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["Song"] = bench_clf("Song Genre (17.7k)", X_tr, y_tr, X_te, y_te, 2)

    # 8. Data7 Credit Default (Imbalanced Binary)
    app = pd.read_csv(D1 / "Data7" / "application_record.csv")
    cred = pd.read_csv(D1 / "Data7" / "credit_record.csv")
    cred["bad"] = cred["STATUS"].isin(["2", "3", "4", "5"]).astype(np.int32)
    df = app.merge(cred.groupby("ID")["bad"].max().reset_index(), on="ID", how="inner")
    y = df["bad"].to_numpy(dtype=np.int32)
    tr_d, te_d, y_tr, y_te = train_test_split(df.drop(columns=["ID", "bad"]), y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["Credit"] = bench_clf("Data7 Credit Default", X_tr, y_tr, X_te, y_te, 2)

    # 9. Iris (3-cls)
    df = pd.read_csv(D2 / "Iris.csv")
    l_i = sorted(df["Species"].unique())
    y = df["Species"].map({k: i for i, k in enumerate(l_i)}).to_numpy(dtype=np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(df.drop(columns=["Id", "Species"]).to_numpy(dtype=np.float32), y, test_size=0.25, stratify=y, random_state=42)
    res["Iris"] = bench_clf("Iris (3-cls)", X_tr, y_tr, X_te, y_te, 3)

    # 10. Data1 Drug200 (5-cls)
    df = pd.read_csv(D1 / "Data1" / "drug200.csv")
    l_d = sorted(df["Drug"].unique())
    y = df["Drug"].map({k: i for i, k in enumerate(l_d)}).to_numpy(dtype=np.int32)
    tr_d, te_d, y_tr, y_te = train_test_split(df.drop(columns=["Drug"]), y, test_size=0.25, stratify=y, random_state=42)
    X_tr, X_te = _encode(tr_d, te_d, y_tr)
    res["Drug200"] = bench_clf("Data1 Drug200 (5-cls)", X_tr, y_tr, X_te, y_te, 5)

    out_p = Path(r"C:\Users\elang\.gemini\antigravity\brain\193f9856-1624-45b4-9f7c-488825576540\bench_4way.json")
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nDONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
