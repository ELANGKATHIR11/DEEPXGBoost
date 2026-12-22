# D-Boost (`v0.1.2`)

An ultra-fast, lightweight **C++17 multi-core** (plus optional **CUDA** kernel) histogram gradient boosting library featuring the **D-Boost** algorithm (Proximal Newton + Hybrid Quad-LogCosh + ACOB v2.1 6-moment confidence-guided split selection + auto-gated Residual SiLU MLP) — zero `xgboost` or `scikit-learn` runtime dependency.

## Highlights (`v0.1.2`)
- **Full C++17 Multi-Core Engine (`_core.cpp`)**: Persistent `ThreadPool`, parallel quantile sketching (`compute_bin_edges_cpp`), parallel quantization, histogram subtraction, parallel row partitioning, and cache-blocked batch inference (`predict_ensemble_cpp`).
- **GOSS Sampling**: Opt-in Gradient-Based One-Side Sampling (`use_goss=True`) using `O(N)` `std::nth_element` for massive datasets (100k–10M+ rows).
- **Auto-Gated Residual Neural Network**: Built-in C++ 2-layer SiLU MLP with AdamW, cosine LR decay, and Log-Cosh gradients (`use_nn="auto"`). Automatically validated on a holdout slice so it never degrades outlier-heavy data.
- **Full Tabular ML Support**:
  - Regression (`HybridQuadLogCoshObjective`, `MSEObjective`)
  - Binary & Multiclass Classification (`DeepXGBoostClassifier`, `scale_pos_weight`, OvR + softmax)
  - Native `NaN` default-direction split learning
  - `monotone_constraints` in C++ `TreeBuilder`
  - `predict_contributions(X)` (exact path-based SHAP-style additive attributions)
  - `get_feature_importances("gain" | "weight")`
  - `sample_weight`, `eval_set`, `early_stopping_rounds`, `get_params()` / `set_params()` / `score()`
- **Hardened & Self-Contained**:
  - Pickle-free `.npz` serialization with bounds & cycle validation on `load()`
  - `.npz` `save()` / `load()` for `YukawaSpatialEncoder` and `HierarchicalEBEncoder`
  - Cross-platform `scripts/build_cpp.py`, `CMakeLists.txt`, GitHub Actions CI matrix, and `cibuildwheel` PyPI publishing
  - Optional CUDA histogram kernel (`src/deepxgboost/_core_cuda.cu`)

## Install
```bash
pip install deepxgboost
```

For local development with the C++17 engine:
```bash
pip install -e .
python scripts/build_cpp.py
```

## Quick Start
```python
from deepxgboost import DBoostClassifier, DBoostMicroCPU, DBoostTurbo

# Regression with auto-gated C++ Residual MLP
model = DBoostTurbo()
model.fit(X_train, y_train)
preds = model.predict(X_test)
contribs = model.predict_contributions(X_test)  # shape: (n_samples, n_features + 1)
model.save("model_turbo.npz")

loaded = DBoostTurbo.load("model_turbo.npz")

# Binary or Multiclass Classification
clf = DBoostClassifier(scale_pos_weight=1.0)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

## Presets
- **`DeepXGBoostTurbo`**: Balanced accuracy & speed (`max_bin=128`, `max_depth=5`, `n_estimators=80`, `use_nn="auto"`).
- **`DeepXGBoostMicroCPU`**: Ultra-compact CPU/edge preset (`max_bin=64`, `max_depth=4`, `n_estimators=55`, ~13 KB `.npz`).

## License
Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for details.
