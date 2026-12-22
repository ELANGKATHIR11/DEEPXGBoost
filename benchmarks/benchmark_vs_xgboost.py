"""Industry-grade benchmark: DEEPXGBoost vs XGBoost across all 3 real-world tabular datasets."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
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

DATA_ROOT = REPO_ROOT / "Tabular_Data_Analysis_and_ML-main" / "data"
ARTIFACT_DIR = Path(r"C:\Users\elang\.gemini\antigravity\brain\193f9856-1624-45b4-9f7c-488825576540")


def _encode_tabular(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free encoding: keep numeric NaNs native, OOF Empirical Bayes encode categoricals."""
    tr_parts = [df_tr[num_cols].to_numpy(dtype=np.float32)] if num_cols else []
    te_parts = [df_te[num_cols].to_numpy(dtype=np.float32)] if num_cols else []

    for c in cat_cols:
        enc = HierarchicalEBEncoder(tau=5.0, n_splits=5, seed=42)
        tr_c = df_tr[c].fillna("__MISSING__").astype(str).to_numpy()
        te_c = df_te[c].fillna("__MISSING__").astype(str).to_numpy()
        tr_parts.append(enc.fit_transform(tr_c, y_tr)[:, None])
        te_parts.append(enc.transform(te_c)[:, None])

    return np.hstack(tr_parts).astype(np.float32), np.hstack(te_parts).astype(np.float32)


def _measure_size_kb(save_fn, suffix: str) -> float:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        p = tf.name
    try:
        save_fn(p)
        return os.path.getsize(p) / 1024.0
    finally:
        if os.path.exists(p):
            os.remove(p)


def benchmark_iowa() -> dict:
    df = pd.read_csv(DATA_ROOT / "predict_iowa_house_price" / "train.csv")
    y = np.log1p(df["SalePrice"].to_numpy(dtype=np.float32))
    X_df = df.drop(columns=["Id", "SalePrice"])
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]

    tr_df, te_df, y_tr, y_te = train_test_split(X_df, y, test_size=0.2, random_state=42)
    X_tr, X_te = _encode_tabular(tr_df, te_df, y_tr, cat_cols, num_cols)

    models = {
        "DEEPXGBoost Turbo": DeepXGBoostTurbo(random_state=42),
        "DEEPXGBoost MicroCPU": DeepXGBoostMicroCPU(random_state=42),
        "XGBoost (hist, 1-thread)": xgb.XGBRegressor(
            n_estimators=80,
            learning_rate=0.09,
            max_depth=5,
            max_bin=128,
            min_child_weight=6.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            reg_alpha=0.5,
            tree_method="hist",
            n_jobs=1,
            random_state=42,
        ),
    }

    res = {"dataset": "Iowa House Prices (1,460 x 80)", "task": "regression", "models": {}}
    for name, m in models.items():
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000.0

        ti0 = time.perf_counter()
        for _ in range(10):
            pred = m.predict(X_te)
        infer_ms = ((time.perf_counter() - ti0) / 10.0) * 1000.0

        rmse = math.sqrt(float(np.mean((y_te - pred) ** 2)))
        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        if isinstance(m, xgb.XGBRegressor):
            size_kb = _measure_size_kb(m.save_model, ".ubj")
        else:
            size_kb = _measure_size_kb(m.save, ".npz")

        res["models"][name] = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "train_ms": train_ms,
            "infer_ms": infer_ms,
            "size_kb": size_kb,
            "y_true": y_te.tolist(),
            "y_pred": pred.tolist(),
        }
    return res


def _run_binary_bench(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    models = {
        "DEEPXGBoost Classifier": DeepXGBoostClassifier(
            n_estimators=80,
            learning_rate=0.09,
            max_depth=5,
            max_bin=128,
            min_child_weight=1.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            reg_alpha=0.5,
            random_state=42,
        ),
        "XGBoost (hist, 1-thread)": xgb.XGBClassifier(
            n_estimators=80,
            learning_rate=0.09,
            max_depth=5,
            max_bin=128,
            min_child_weight=1.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            reg_alpha=0.5,
            tree_method="hist",
            n_jobs=1,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    res = {"dataset": name, "task": "binary", "models": {}}
    for mname, m in models.items():
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000.0

        ti0 = time.perf_counter()
        for _ in range(10):
            proba = m.predict_proba(X_te)[:, 1]
        infer_ms = ((time.perf_counter() - ti0) / 10.0) * 1000.0
        pred = (proba >= 0.5).astype(np.int32)

        if isinstance(m, xgb.XGBClassifier):
            size_kb = _measure_size_kb(m.save_model, ".ubj")
        else:
            size_kb = _measure_size_kb(m.save, ".npz")

        res["models"][mname] = {
            "accuracy": float(accuracy_score(y_te, pred)),
            "roc_auc": float(roc_auc_score(y_te, proba)),
            "f1": float(f1_score(y_te, pred)),
            "logloss": float(log_loss(y_te, np.clip(proba, 1e-7, 1.0 - 1e-7))),
            "cm": confusion_matrix(y_te, pred).tolist(),
            "train_ms": train_ms,
            "infer_ms": infer_ms,
            "size_kb": size_kb,
        }
    return res


def benchmark_gym() -> dict:
    df = pd.read_csv(DATA_ROOT / "predicting_gym_class_attendance" / "fitness_class_2212.csv")
    df["days_before"] = df["days_before"].astype(str).str.replace(" days", "", regex=False).astype(float)
    y = df["attended"].to_numpy(dtype=np.int32)
    X_df = df.drop(columns=["booking_id", "attended"])
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]

    tr_df, te_df, y_tr, y_te = train_test_split(X_df, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te = _encode_tabular(tr_df, te_df, y_tr.astype(np.float32), cat_cols, num_cols)
    return _run_binary_bench("Gym Attendance (1,500 x 6)", X_tr, y_tr, X_te, y_te)


def benchmark_song() -> dict:
    df = pd.read_csv(DATA_ROOT / "predict_song_classification" / "fma-rock-vs-hiphop.csv")
    y = (df["genre_top"] == "Hip-Hop").to_numpy(dtype=np.int32)
    drop_cols = ["track_id", "genre_top", "genres", "genres_all", "title", "information"]
    X_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]

    tr_df, te_df, y_tr, y_te = train_test_split(X_df, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te = _encode_tabular(tr_df, te_df, y_tr.astype(np.float32), cat_cols, num_cols)
    return _run_binary_bench("Song Genre: Rock vs Hip-Hop (17,734 x 15)", X_tr, y_tr, X_te, y_te)


def plot_dashboard(iowa: dict, gym: dict, song: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(18, 11), dpi=130)
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)
    fig.suptitle(
        "DEEPXGBoost (Pure NumPy/SciPy) vs XGBoost 3.4 (C++ hist) - Real-World Tabular Benchmark",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    c_deep = "#2563EB"
    c_xgb = "#F97316"

    # 1. Primary Quality Metric Comparison (R2 / ROC-AUC)
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ["Iowa\n(R2)", "Gym\n(ROC-AUC)", "Song\n(ROC-AUC)"]
    deep_scores = [
        iowa["models"]["DEEPXGBoost Turbo"]["r2"],
        gym["models"]["DEEPXGBoost Classifier"]["roc_auc"],
        song["models"]["DEEPXGBoost Classifier"]["roc_auc"],
    ]
    xgb_scores = [
        iowa["models"]["XGBoost (hist, 1-thread)"]["r2"],
        gym["models"]["XGBoost (hist, 1-thread)"]["roc_auc"],
        song["models"]["XGBoost (hist, 1-thread)"]["roc_auc"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax1.bar(x - w / 2, deep_scores, w, label="DEEPXGBoost", color=c_deep)
    b2 = ax1.bar(x + w / 2, xgb_scores, w, label="XGBoost", color=c_xgb)
    ax1.set_ylim(0.65, 1.02)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Score (Higher is Better)")
    ax1.set_title("Predictive Quality (R2 / ROC-AUC)")
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # 2. Training Latency Comparison (ms, log scale)
    ax2 = fig.add_subplot(gs[0, 1])
    deep_tr = [
        iowa["models"]["DEEPXGBoost Turbo"]["train_ms"],
        gym["models"]["DEEPXGBoost Classifier"]["train_ms"],
        song["models"]["DEEPXGBoost Classifier"]["train_ms"],
    ]
    xgb_tr = [
        iowa["models"]["XGBoost (hist, 1-thread)"]["train_ms"],
        gym["models"]["XGBoost (hist, 1-thread)"]["train_ms"],
        song["models"]["XGBoost (hist, 1-thread)"]["train_ms"],
    ]
    b1 = ax2.bar(x - w / 2, deep_tr, w, label="DEEPXGBoost", color=c_deep)
    b2 = ax2.bar(x + w / 2, xgb_tr, w, label="XGBoost (1-thread)", color=c_xgb)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Iowa\n(1.5k)", "Gym\n(1.5k)", "Song\n(17.7k)"])
    ax2.set_ylabel("Train Time (ms, log scale)")
    ax2.set_title("Training Speed (Lower is Better)")
    ax2.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.08, f"{h:.0f}ms", ha="center", va="bottom", fontsize=8)

    # 3. Model Footprint Comparison (KB)
    ax3 = fig.add_subplot(gs[0, 2])
    deep_kb = [
        iowa["models"]["DEEPXGBoost Turbo"]["size_kb"],
        gym["models"]["DEEPXGBoost Classifier"]["size_kb"],
        song["models"]["DEEPXGBoost Classifier"]["size_kb"],
    ]
    xgb_kb = [
        iowa["models"]["XGBoost (hist, 1-thread)"]["size_kb"],
        gym["models"]["XGBoost (hist, 1-thread)"]["size_kb"],
        song["models"]["XGBoost (hist, 1-thread)"]["size_kb"],
    ]
    b1 = ax3.bar(x - w / 2, deep_kb, w, label="DEEPXGBoost (.npz)", color=c_deep)
    b2 = ax3.bar(x + w / 2, xgb_kb, w, label="XGBoost (.ubj)", color=c_xgb)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Iowa", "Gym", "Song"])
    ax3.set_ylabel("Serialized Model Size (KB)")
    ax3.set_title("Model Footprint (Lower is Better)")
    ax3.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}KB", ha="center", va="bottom", fontsize=8)

    # 4. Iowa House Prices: Predicted vs Actual
    ax4 = fig.add_subplot(gs[1, 0])
    yt = np.array(iowa["models"]["DEEPXGBoost Turbo"]["y_true"])
    yp_d = np.array(iowa["models"]["DEEPXGBoost Turbo"]["y_pred"])
    yp_x = np.array(iowa["models"]["XGBoost (hist, 1-thread)"]["y_pred"])
    ax4.scatter(yt, yp_d, alpha=0.5, s=18, color=c_deep, label=f"DEEPXGBoost (RMSE={iowa['models']['DEEPXGBoost Turbo']['rmse']:.4f})")
    ax4.scatter(yt, yp_x, alpha=0.4, s=18, color=c_xgb, marker="^", label=f"XGBoost (RMSE={iowa['models']['XGBoost (hist, 1-thread)']['rmse']:.4f})")
    lo, hi = float(yt.min()), float(yt.max())
    ax4.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax4.set_xlabel("Actual log1p(SalePrice)")
    ax4.set_ylabel("Predicted log1p(SalePrice)")
    ax4.set_title("Iowa House Prices: Actual vs Predicted")
    ax4.legend(fontsize=8)

    # 5 & 6. Confusion Matrices for Gym & Song (DEEPXGBoost vs XGBoost side-by-side text)
    for col_idx, (bench, title, cls_names) in enumerate(
        [
            (gym, "Gym Attendance Confusion Matrix\n(DEEPXGBoost | XGBoost in parens)", ["No-Show", "Attended"]),
            (song, "Song Genre Confusion Matrix\n(DEEPXGBoost | XGBoost in parens)", ["Rock", "Hip-Hop"]),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[1, col_idx])
        cm_d = np.array(bench["models"]["DEEPXGBoost Classifier"]["cm"])
        cm_x = np.array(bench["models"]["XGBoost (hist, 1-thread)"]["cm"])
        ax.imshow(cm_d, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(cls_names)
        ax.set_yticklabels(cls_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title, fontsize=10)
        thresh = cm_d.max() / 2.0
        for r in range(2):
            for c in range(2):
                color = "white" if cm_d[r, c] > thresh else "black"
                ax.text(
                    c,
                    r,
                    f"{cm_d[r, c]}\n({cm_x[r, c]})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    iowa = benchmark_iowa()
    gym = benchmark_gym()
    song = benchmark_song()

    print("\n=== IOWA HOUSE PRICES (Regression, log1p SalePrice) ===", flush=True)
    for k, v in iowa["models"].items():
        print(f"{k:<26s} | RMSE={v['rmse']:.4f} | MAE={v['mae']:.4f} | R2={v['r2']:.4f} | Train={v['train_ms']:6.1f}ms | Infer={v['infer_ms']:5.2f}ms | Size={v['size_kb']:5.1f}KB", flush=True)

    for label, b in [("GYM ATTENDANCE (Binary)", gym), ("SONG GENRE (Binary, 17.7k)", song)]:
        print(f"\n=== {label} ===", flush=True)
        for k, v in b["models"].items():
            print(
                f"{k:<26s} | Acc={v['accuracy']:.4f} | AUC={v['roc_auc']:.4f} | F1={v['f1']:.4f} | LogLoss={v['logloss']:.4f} | Train={v['train_ms']:6.1f}ms | Infer={v['infer_ms']:5.2f}ms | Size={v['size_kb']:5.1f}KB | CM={v['cm']}",
                flush=True,
            )

    out_png = ARTIFACT_DIR / "benchmark_dashboard.png"
    plot_dashboard(iowa, gym, song, out_png)
    print(f"\nSaved dashboard to: {out_png}", flush=True)


if __name__ == "__main__":
    main()
