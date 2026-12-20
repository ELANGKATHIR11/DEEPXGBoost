# DEEPXGBoost (Standalone Python Package)

A **100% standalone** Python ML library implementing physics-informed, second-order histogram gradient boosting from scratch using **only NumPy and SciPy** — **zero `xgboost` dependency**.

## Presets
- **`DeepXGBoostTurbo`**: Balanced accuracy & speed (`max_bin=128`, `max_depth=5`, `n_estimators=80`, `k_neighbors=16`).
- **`DeepXGBoostMicroCPU`**: Ultra-compact CPU/edge preset (`max_bin=64`, `max_depth=4`, `n_estimators=55`, `k_neighbors=12`, compact `.npz` serialization).

## Install (editable)
```bash
pip install -e ./deepxgboost
```

## Quick Start
```python
from deepxgboost import DeepXGBoostTurbo, DeepXGBoostMicroCPU

model = DeepXGBoostTurbo()
model.fit(X_train, y_train)
preds = model.predict(X_test)
model.save("model_turbo.npz")

loaded = DeepXGBoostTurbo.load("model_turbo.npz")
```

## Core Algorithms
1. **Custom 2nd-Order Objective** (`HybridQuadLogCoshObjective`):
   - Gradient: $g_i = \alpha r_i + (1 - \alpha)\gamma \tanh(r_i / \gamma)$
   - Strictly positive Hessian: $h_i = \alpha + (1 - \alpha)\operatorname{sech}^2(r_i / \gamma) \ge \alpha > 0$
2. **Histogram Split Finder**: Quantile binning with exact 2nd-order Newton gain and L2 leaf regularization (`np.bincount`).
3. **Physics & Bayesian Encoders**: 3D unit-sphere chord `cKDTree` Yukawa potential fields (`YukawaSpatialEncoder`) and vectorized Out-Of-Fold James-Stein Empirical Bayes shrinkage (`HierarchicalEBEncoder`).
