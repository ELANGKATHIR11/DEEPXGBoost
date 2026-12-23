"""Standalone DEEPXGBoost estimators: Regressor, Classifier, Turbo, and Micro-CPU presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._cpp_backend import (
    HAS_CPP,
    fit_ensemble_cpp,
    fit_mlp_cpp,
    fit_multiclass_cpp,
    predict_contributions_cpp,
    predict_ensemble_cpp,
    predict_mlp_cpp,
    predict_multiclass_cpp,
    set_grow_policy_cpp,
)
from .objectives import (
    BaseObjective,
    BinaryLogLossObjective,
    HybridQuadLogCoshObjective,
    MSEObjective,
)
from .tree import MAX_ALLOWED_BIN, CompactHistTree, compute_bin_edges, quantize_features


def _validate_tree_structure(tree: CompactHistTree, n_features: int) -> None:
    """Validates a loaded tree for bounds safety and acyclicity (prevents DoS/crashes)."""
    n_nodes = tree.n_nodes
    if n_nodes < 1:
        raise ValueError("Loaded tree has 0 nodes.")
    if not (
        len(tree.feature)
        == len(tree.threshold)
        == len(tree.left)
        == len(tree.right)
        == len(tree.value)
        == len(tree.default_left)
        == len(tree.gain)
        == n_nodes
    ):
        raise ValueError("Mismatched array lengths in loaded tree.")

    internal = tree.feature >= 0
    if np.any(internal):
        f_int = tree.feature[internal]
        l_int = tree.left[internal]
        r_int = tree.right[internal]
        if np.any(f_int >= n_features):
            raise ValueError(f"Tree references out-of-bounds feature index (n_features={n_features}).")
        if np.any((l_int < 0) | (l_int >= n_nodes)) or np.any((r_int < 0) | (r_int >= n_nodes)):
            raise ValueError("Tree contains out-of-bounds child node index.")

    # Iterative DFS from root (0) to verify no cycles exist
    state = np.zeros(n_nodes, dtype=np.uint8)
    stack: list[tuple[int, bool]] = [(0, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            state[node] = 2
            continue
        if state[node] == 1:
            raise ValueError("Cycle detected in loaded tree.")
        if state[node] == 2:
            continue
        state[node] = 1
        stack.append((node, True))
        if tree.feature[node] >= 0:
            left_c = int(tree.left[node])
            right_c = int(tree.right[node])
            if state[left_c] == 1 or state[right_c] == 1:
                raise ValueError("Cycle detected in loaded tree.")
            if state[right_c] == 0:
                stack.append((right_c, False))
            if state[left_c] == 0:
                stack.append((left_c, False))


def _eval_loss(y_true: np.ndarray, raw_pred: np.ndarray, is_binary: bool) -> float:
    if is_binary:
        z = np.clip(raw_pred, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    return float(np.sqrt(np.mean((y_true - raw_pred) ** 2)))


class DeepXGBoostRegressor:
    """
    Standalone Physics-Informed, 2nd-Order Histogram Gradient Boosted Regressor.
    Zero dependency on `xgboost` or `scikit-learn` — runs purely on NumPy + SciPy.
    """

    _PARAM_NAMES = (
        "n_estimators",
        "learning_rate",
        "max_depth",
        "max_bin",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "objective",
        "alpha",
        "logcosh_gamma",
        "use_nn",
        "nn_hidden",
        "nn_epochs",
        "nn_lr",
        "nn_weight_decay",
        "nn_scale",
        "use_goss",
        "goss_top_rate",
        "goss_other_rate",
        "monotone_constraints",
        "grow_policy",
        "max_leaves",
        "random_state",
    )

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.09,
        max_depth: int = 5,
        max_bin: int = 128,
        min_child_weight: float = 6.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.80,
        reg_lambda: float = 3.0,
        reg_alpha: float = 0.5,
        gamma: float = 0.0,
        objective: Literal["quad_logcosh", "mse", "binary_logloss"] | BaseObjective = "quad_logcosh",
        alpha: float = 0.74,
        logcosh_gamma: float = 0.32,
        use_nn: bool | Literal["auto"] = False,
        nn_hidden: int = 32,
        nn_epochs: int = 25,
        nn_lr: float = 0.01,
        nn_weight_decay: float = 0.02,
        nn_scale: float = 0.35,
        use_goss: bool = False,
        goss_top_rate: float = 0.2,
        goss_other_rate: float = 0.1,
        monotone_constraints: tuple[int, ...] | list[int] | None = None,
        grow_policy: Literal["depthwise", "symmetric", "lossguide"] = "depthwise",
        max_leaves: int = 31,
        random_state: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.max_bin = int(max_bin)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.objective = objective
        self.alpha = float(alpha)
        self.logcosh_gamma = float(logcosh_gamma)
        self.use_nn: bool | Literal["auto"] = use_nn if use_nn == "auto" else bool(use_nn)
        self.nn_hidden = int(nn_hidden)
        self.nn_epochs = int(nn_epochs)
        self.nn_lr = float(nn_lr)
        self.nn_weight_decay = float(nn_weight_decay)
        self.nn_scale = float(nn_scale)
        self.use_goss = bool(use_goss)
        self.goss_top_rate = float(goss_top_rate)
        self.goss_other_rate = float(goss_other_rate)
        self.monotone_constraints = monotone_constraints
        self.grow_policy = grow_policy
        self.max_leaves = int(max_leaves)
        self.random_state = int(random_state)
        self._validate_params()

        self.base_score_: float = 0.0
        self.trees_: list[CompactHistTree] = []
        self.n_features_in_: int = 0
        self.best_iteration_: int = 0
        self.evals_result_: list[float] = []
        self._is_fitted: bool = False
        self._flat_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._nn_weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _validate_params(self) -> None:
        if self.n_estimators < 0:
            raise ValueError(f"n_estimators must be >= 0, got {self.n_estimators}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {self.max_depth}")
        if not (2 <= self.max_bin <= MAX_ALLOWED_BIN):
            raise ValueError(f"max_bin must be between 2 and {MAX_ALLOWED_BIN}, got {self.max_bin}")
        if self.min_child_weight < 0.0:
            raise ValueError(f"min_child_weight must be >= 0, got {self.min_child_weight}")
        if not (0.0 < self.subsample <= 1.0):
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample}")
        if not (0.0 < self.colsample_bytree <= 1.0):
            raise ValueError(f"colsample_bytree must be in (0, 1], got {self.colsample_bytree}")
        if self.reg_lambda < 0.0:
            raise ValueError(f"reg_lambda must be >= 0, got {self.reg_lambda}")
        if self.reg_alpha < 0.0:
            raise ValueError(f"reg_alpha must be >= 0, got {self.reg_alpha}")
        if self.gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {self.gamma}")
        if not isinstance(self.objective, BaseObjective) and self.objective not in (
            "quad_logcosh",
            "mse",
            "binary_logloss",
        ):
            raise ValueError(f"Unknown objective: {self.objective!r}")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Scikit-learn compatible parameter getter."""
        return {name: getattr(self, name) for name in self._PARAM_NAMES}

    def set_params(self, **params: Any) -> DeepXGBoostRegressor:
        """Scikit-learn compatible parameter setter."""
        valid = set(self._PARAM_NAMES)
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}.")
            setattr(self, k, v)
        self._validate_params()
        return self

    def _resolve_objective(self) -> BaseObjective:
        if isinstance(self.objective, BaseObjective):
            return self.objective
        if self.objective == "mse":
            return MSEObjective()
        if self.objective == "binary_logloss":
            return BinaryLogLossObjective()
        return HybridQuadLogCoshObjective(alpha=self.alpha, gamma=self.logcosh_gamma)

    @staticmethod
    def _validate_X(X: np.ndarray, allow_empty: bool = False) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        if X32.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got {X32.ndim}D array with shape {X32.shape}.")
        if not allow_empty and X32.shape[0] == 0:
            raise ValueError("X must contain at least 1 sample.")
        if X32.shape[1] == 0:
            raise ValueError("X must contain at least 1 feature.")
        return X32

    def _fit_core(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        base_margin: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
        is_binary: bool = False,
    ) -> DeepXGBoostRegressor:
        X32 = self._validate_X(X, allow_empty=False)
        y32 = np.asarray(y, dtype=np.float32)
        if y32.ndim != 1:
            raise ValueError(f"Expected 1D array for y, got {y32.ndim}D array.")
        n_samples, n_features = X32.shape
        if len(y32) != n_samples:
            raise ValueError(f"X has {n_samples} samples, but y has {len(y32)}.")
        if not np.all(np.isfinite(y32)):
            raise ValueError("y contains NaN or Inf values.")

        sw32: np.ndarray | None = None
        if sample_weight is not None:
            sw32 = np.asarray(sample_weight, dtype=np.float32)
            if sw32.ndim != 1 or len(sw32) != n_samples:
                raise ValueError(f"sample_weight must be 1D with length {n_samples}, got shape {sw32.shape}.")
            if not np.all(np.isfinite(sw32)) or np.any(sw32 < 0.0):
                raise ValueError("sample_weight must be finite and non-negative.")
            if float(sw32.sum()) <= 0.0:
                raise ValueError("sample_weight must have a positive sum.")

        if early_stopping_rounds is not None:
            if early_stopping_rounds < 1:
                raise ValueError(f"early_stopping_rounds must be >= 1, got {early_stopping_rounds}")
            if eval_set is None:
                raise ValueError("eval_set must be provided when early_stopping_rounds is set.")

        X_val32: np.ndarray | None = None
        y_val32: np.ndarray | None = None
        val_preds: np.ndarray | None = None
        if eval_set is not None:
            X_val32 = self._validate_X(eval_set[0], allow_empty=False)
            if X_val32.shape[1] != n_features:
                raise ValueError(f"eval_set X has {X_val32.shape[1]} features, expected {n_features}.")
            y_val32 = np.asarray(eval_set[1], dtype=np.float32)
            if y_val32.ndim != 1 or len(y_val32) != X_val32.shape[0]:
                raise ValueError("eval_set y must be 1D and match eval_set X length.")
            if not np.all(np.isfinite(y_val32)):
                raise ValueError("eval_set y contains NaN or Inf values.")

        self.n_features_in_ = n_features

        obj = self._resolve_objective()
        if base_margin is None:
            self.base_score_ = obj.init_score(y32, sample_weight=sw32)
            preds = np.full(n_samples, self.base_score_, dtype=np.float32)
        else:
            bm = np.asarray(base_margin, dtype=np.float32)
            if bm.ndim != 1 or len(bm) != n_samples:
                raise ValueError(f"base_margin must be 1D with length {n_samples}, got shape {bm.shape}.")
            if not np.all(np.isfinite(bm)):
                raise ValueError("base_margin contains NaN or Inf values.")
            self.base_score_ = 0.0
            preds = bm.copy()

        if X_val32 is not None:
            val_preds = np.full(X_val32.shape[0], self.base_score_, dtype=np.float32)

        bin_edges = compute_bin_edges(X32, max_bin=self.max_bin)
        X_q = quantize_features(X32, bin_edges)

        mc_arr: np.ndarray | None = None
        if self.monotone_constraints is not None:
            mc_arr = np.asarray(self.monotone_constraints, dtype=np.int32)
            if mc_arr.ndim != 1 or len(mc_arr) != n_features:
                raise ValueError(f"monotone_constraints must have length {n_features}, got {mc_arr.shape}.")
            if not np.all(np.isin(mc_arr, [-1, 0, 1])):
                raise ValueError("monotone_constraints entries must be in {-1, 0, 1}.")

        # Full C++ boosting loop for built-in objectives (zero Python loop overhead)
        if HAS_CPP and not isinstance(self.objective, BaseObjective) and self.max_depth <= 20:
            obj_map = {"quad_logcosh": 0, "mse": 1, "binary_logloss": 2}
            gp_map = {"depthwise": 0, "symmetric": 1, "lossguide": 2}
            set_grow_policy_cpp(gp_map.get(self.grow_policy, 0), self.max_leaves)
            offsets, feat, thresh, left, right, val, dl, gain, evals, best_it = fit_ensemble_cpp(
                X=X32,
                X_q=X_q,
                y=y32,
                sample_weight=sw32,
                bin_edges=bin_edges,
                n_estimators=self.n_estimators,
                lr=self.learning_rate,
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                gamma=self.gamma,
                obj_type=obj_map[self.objective],
                alpha=self.alpha,
                logcosh_gamma=self.logcosh_gamma,
                seed=self.random_state,
                preds=preds,
                X_val=X_val32,
                y_val=y_val32,
                early_stopping_rounds=early_stopping_rounds,
                is_binary=is_binary,
                base_score=self.base_score_,
                use_goss=self.use_goss,
                goss_top_rate=self.goss_top_rate,
                goss_other_rate=self.goss_other_rate,
                monotone_constraints=mc_arr,
            )
            n_trees = len(offsets) - 1
            self.trees_ = [
                CompactHistTree(
                    feature=feat[offsets[i] : offsets[i + 1]],
                    threshold=thresh[offsets[i] : offsets[i + 1]],
                    left=left[offsets[i] : offsets[i + 1]],
                    right=right[offsets[i] : offsets[i + 1]],
                    value=val[offsets[i] : offsets[i + 1]],
                    default_left=dl[offsets[i] : offsets[i + 1]],
                    gain=gain[offsets[i] : offsets[i + 1]],
                )
                for i in range(n_trees)
            ]
            self._flat_cache = (offsets, feat, thresh, left, right, val, dl)
            self.evals_result_ = evals
            self.best_iteration_ = best_it
            if self.use_nn and self.nn_hidden > 0 and self.nn_epochs > 0:
                if self.use_nn == "auto" and n_samples >= 40:
                    # Auto-gate NN on internal 15% slice (or eval_set) so it never hurts on outliers
                    if X_val32 is not None and y_val32 is not None:
                        nn_tr_X, nn_tr_y, nn_tr_base = X32, (y32 if is_binary else (y32 - preds)), preds
                        g_X, g_y = X_val32, y_val32
                        g_base = np.full(X_val32.shape[0], self.base_score_, dtype=np.float32)
                        predict_ensemble_cpp(g_X, offsets, feat, thresh, left, right, val, dl, self.learning_rate, g_base)
                    else:
                        g_rng = np.random.default_rng(self.random_state + 7919)
                        perm = g_rng.permutation(n_samples)
                        cut = max(10, int(0.15 * n_samples))
                        g_idx, t_idx = perm[:cut], perm[cut:]
                        nn_tr_X = X32[t_idx]
                        nn_tr_base = preds[t_idx]
                        nn_tr_y = y32[t_idx] if is_binary else (y32[t_idx] - nn_tr_base)
                        g_X, g_y, g_base = X32[g_idx], y32[g_idx], preds[g_idx]

                    cand_w = fit_mlp_cpp(
                        X=nn_tr_X,
                        target=nn_tr_y,
                        base_pred=nn_tr_base,
                        hidden_dim=self.nn_hidden,
                        epochs=self.nn_epochs,
                        lr=self.nn_lr,
                        weight_decay=self.nn_weight_decay,
                        is_binary=is_binary,
                        seed=self.random_state + 1009,
                    )
                    m, inv_s, W1, b1, W2, b2 = cand_w
                    nn_pred = np.zeros(len(g_y), dtype=np.float32)
                    predict_mlp_cpp(g_X, m, inv_s, W1, b1, W2, b2, 1.0, nn_pred)

                    best_loss = _eval_loss(g_y, g_base, is_binary=is_binary)
                    best_scale = 0.0
                    for s_cand in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                        s_loss = _eval_loss(g_y, g_base + np.float32(s_cand) * nn_pred, is_binary=is_binary)
                        if s_loss < best_loss - 1e-6:
                            best_loss = s_loss
                            best_scale = s_cand

                    if best_scale > 0.0:
                        self._nn_weights = cand_w
                        self.nn_scale = float(best_scale)
                    else:
                        self._nn_weights = None
                        self.nn_scale = 0.0
                else:
                    nn_target = y32 if is_binary else (y32 - preds)
                    self._nn_weights = fit_mlp_cpp(
                        X=X32,
                        target=nn_target,
                        base_pred=preds,
                        hidden_dim=self.nn_hidden,
                        epochs=self.nn_epochs,
                        lr=self.nn_lr,
                        weight_decay=self.nn_weight_decay,
                        is_binary=is_binary,
                        seed=self.random_state + 1009,
                    )
            else:
                self._nn_weights = None
            self._is_fitted = True
            return self

        rng = np.random.default_rng(self.random_state)
        n_sub = max(1, round(self.subsample * n_samples)) if self.subsample < 1.0 else n_samples
        n_col = max(1, round(self.colsample_bytree * n_features)) if self.colsample_bytree < 1.0 else n_features
        all_rows = np.arange(n_samples, dtype=np.int32)
        all_cols = np.arange(n_features, dtype=np.int32)

        self.trees_ = []
        self.evals_result_ = []
        self.best_iteration_ = 0
        best_val_loss = float("inf")
        rounds_no_improve = 0

        lr = np.float32(self.learning_rate)
        leaf_buf = np.empty(n_samples, dtype=np.float32)
        for i in range(self.n_estimators):
            grad, hess = obj.grad_hess(y32, preds)
            if sw32 is not None:
                grad = grad * sw32
                hess = hess * sw32
            if n_sub < n_samples:
                row_idx = rng.choice(all_rows, size=n_sub, replace=False)
            else:
                row_idx = all_rows
            col_idx = rng.choice(all_cols, size=n_col, replace=False) if n_col < n_features else all_cols

            tree = CompactHistTree.fit(
                X_q=X_q,
                grad=grad,
                hess=hess,
                bin_edges=bin_edges,
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                gamma=self.gamma,
                sample_indices=row_idx,
                feat_indices=col_idx,
                train_leaf_out=leaf_buf,
            )
            if n_sub < n_samples:
                # Only traverse out-of-bag rows; in-bag rows already populated by _build()
                in_bag = np.zeros(n_samples, dtype=bool)
                in_bag[row_idx] = True
                oob_idx = np.flatnonzero(~in_bag)
                if len(oob_idx) > 0:
                    leaf_buf[oob_idx] = tree.predict(X32[oob_idx])
            preds += lr * leaf_buf
            self.trees_.append(tree)

            if X_val32 is not None and y_val32 is not None and val_preds is not None:
                val_preds += lr * tree.predict(X_val32)
                v_loss = _eval_loss(y_val32, val_preds, is_binary=is_binary)
                self.evals_result_.append(v_loss)
                if v_loss < best_val_loss - 1e-7:
                    best_val_loss = v_loss
                    self.best_iteration_ = i
                    rounds_no_improve = 0
                else:
                    rounds_no_improve += 1
                    if early_stopping_rounds is not None and rounds_no_improve >= early_stopping_rounds:
                        self.trees_ = self.trees_[: self.best_iteration_ + 1]
                        break
            else:
                self.best_iteration_ = i

        self._is_fitted = True
        return self

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        base_margin: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> DeepXGBoostRegressor:
        return self._fit_core(
            X=X,
            y=y,
            sample_weight=sample_weight,
            base_margin=base_margin,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            is_binary=False,
        )

    def _predict_raw(self, X: np.ndarray, base_margin: np.ndarray | None = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(f"This {self.__class__.__name__} instance is not fitted yet. Call 'fit' first.")
        X32 = self._validate_X(X, allow_empty=True)
        if X32.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X32.shape[1]} features, but model was trained with {self.n_features_in_} features.")

        n_samples = X32.shape[0]
        if base_margin is None:
            out = np.full(n_samples, self.base_score_, dtype=np.float32)
        else:
            bm = np.asarray(base_margin, dtype=np.float32)
            if bm.ndim != 1 or len(bm) != n_samples:
                raise ValueError(f"base_margin must be 1D with length {n_samples}, got shape {bm.shape}.")
            out = bm.copy()

        if n_samples == 0:
            return out

        if HAS_CPP and self._flat_cache is not None:
            offsets, feat, thresh, left, right, val, dl = self._flat_cache
            predict_ensemble_cpp(X32, offsets, feat, thresh, left, right, val, dl, self.learning_rate, out)
            if self._nn_weights is not None:
                m, inv_s, W1, b1, W2, b2 = self._nn_weights
                predict_mlp_cpp(X32, m, inv_s, W1, b1, W2, b2, self.nn_scale, out)
            return out

        lr = np.float32(self.learning_rate)
        for tree in self.trees_:
            out += lr * tree.predict(X32)
        return out

    def predict(self, X: np.ndarray, base_margin: np.ndarray | None = None) -> np.ndarray:
        return self._predict_raw(X, base_margin=base_margin)

    def score(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        """Scikit-learn compatible R^2 coefficient of determination."""
        y_true = np.asarray(y, dtype=np.float64)
        y_pred = self.predict(X).astype(np.float64)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            y_mean = np.average(y_true, weights=w)
            ss_res = float(np.sum(w * (y_true - y_pred) ** 2))
            ss_tot = float(np.sum(w * (y_true - y_mean) ** 2))
        else:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized total gain importance per feature."""
        return self.get_feature_importances("gain")

    def get_feature_importances(self, importance_type: Literal["gain", "weight"] = "gain") -> np.ndarray:
        """Returns normalized per-feature importance ('gain' or split-count 'weight')."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before accessing feature_importances_.")
        if importance_type not in ("gain", "weight"):
            raise ValueError(f"importance_type must be 'gain' or 'weight', got {importance_type!r}")
        imp = np.zeros(self.n_features_in_, dtype=np.float64)
        for t in self.trees_:
            internal = t.feature >= 0
            if np.any(internal):
                vals = t.gain[internal] if importance_type == "gain" else 1.0
                np.add.at(imp, t.feature[internal], vals)
        total = float(imp.sum())
        if total > 0.0:
            imp /= total
        return imp.astype(np.float32)

    def predict_contributions(self, X: np.ndarray) -> np.ndarray:
        """
        Computes exact path-based additive feature contributions (TreeSHAP-style).
        Returns array of shape (n_samples, n_features + 1) where the last column is the
        bias term and each row sums exactly to the raw model prediction.
        """
        if not self._is_fitted:
            raise RuntimeError(f"This {self.__class__.__name__} instance is not fitted yet. Call 'fit' first.")
        X32 = self._validate_X(X, allow_empty=True)
        n_samples, n_features = X32.shape
        if n_features != self.n_features_in_:
            raise ValueError(f"X has {n_features} features, expected {self.n_features_in_}.")
        if n_samples == 0:
            out = np.zeros((0, n_features + 1), dtype=np.float32)
            return out

        if HAS_CPP and self._flat_cache is not None:
            c_off, c_feat, c_th, c_le, c_ri, c_va, c_dl = self._flat_cache
            return predict_contributions_cpp(
                X32, c_off, c_feat, c_th, c_le, c_ri, c_va, c_dl, self.learning_rate, self.base_score_
            )

        out = np.zeros((n_samples, n_features + 1), dtype=np.float32)
        out[:, -1] = np.float32(self.base_score_)

        lr = np.float32(self.learning_rate)
        for t in self.trees_:
            f = t.feature
            th = t.threshold
            le = t.left
            ri = t.right
            va = t.value
            dl = t.default_left
            for i in range(n_samples):
                node = 0
                out[i, -1] += lr * va[0]
                for _ in range(t.n_nodes):
                    feat = int(f[node])
                    if feat < 0:
                        break
                    val = X32[i, feat]
                    go_left = (dl[node] == 1) if np.isnan(val) else (val <= th[node])
                    nxt = int(le[node] if go_left else ri[node])
                    out[i, feat] += lr * (va[nxt] - va[node])
                    node = nxt
        return out

    @property
    def total_nodes_(self) -> int:
        return sum(t.n_nodes for t in self.trees_)

    def save(self, path: str | Path) -> None:
        """Saves model to a compact, pickle-free compressed NumPy .npz archive."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        offsets = [0]
        feats, threshs, lefts, rights, vals, def_lefts, gains = [], [], [], [], [], [], []
        for t in self.trees_:
            feats.append(t.feature)
            threshs.append(t.threshold)
            lefts.append(t.left)
            rights.append(t.right)
            vals.append(t.value)
            def_lefts.append(t.default_left)
            gains.append(t.gain)
            offsets.append(offsets[-1] + t.n_nodes)

        payload: dict[str, Any] = {
            "meta": np.array([self.base_score_, self.learning_rate, self.n_features_in_], dtype=np.float32),
            "offsets": np.asarray(offsets, dtype=np.int32),
            "feature": np.concatenate(feats) if feats else np.empty(0, dtype=np.int32),
            "threshold": np.concatenate(threshs) if threshs else np.empty(0, dtype=np.float32),
            "left": np.concatenate(lefts) if lefts else np.empty(0, dtype=np.int32),
            "right": np.concatenate(rights) if rights else np.empty(0, dtype=np.int32),
            "value": np.concatenate(vals) if vals else np.empty(0, dtype=np.float32),
            "default_left": np.concatenate(def_lefts) if def_lefts else np.empty(0, dtype=np.uint8),
            "gain": np.concatenate(gains) if gains else np.empty(0, dtype=np.float32),
        }
        if self._nn_weights is not None:
            m, inv_s, W1, b1, W2, b2 = self._nn_weights
            payload.update(
                nn_mean=m,
                nn_inv_std=inv_s,
                nn_W1=W1,
                nn_b1=b1,
                nn_W2=W2,
                nn_b2=b2,
                nn_scale=np.array([self.nn_scale], dtype=np.float32),
            )
        np.savez_compressed(str(path), **payload)

    @classmethod
    def load(cls, path: str | Path) -> DeepXGBoostRegressor:
        """Loads and validates a saved .npz model archive (zero pickle)."""
        with np.load(str(path), allow_pickle=False) as data:
            required = {"meta", "offsets", "feature", "threshold", "left", "right", "value"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"Corrupted model archive; missing keys: {sorted(missing)}")

            meta = data["meta"]
            if meta.shape != (3,):
                raise ValueError(f"Invalid meta shape: {meta.shape}")
            base_score, lr, n_feat_f = meta.tolist()
            if not np.isfinite(base_score) or not np.isfinite(lr) or lr <= 0.0:
                raise ValueError(f"Invalid meta values: base_score={base_score}, lr={lr}")
            n_feat = int(n_feat_f)
            if n_feat < 1:
                raise ValueError(f"Invalid n_features_in_: {n_feat}")

            offsets = np.asarray(data["offsets"], dtype=np.int32)
            feat = np.asarray(data["feature"], dtype=np.int32)
            thresh = np.asarray(data["threshold"], dtype=np.float32)
            left = np.asarray(data["left"], dtype=np.int32)
            right = np.asarray(data["right"], dtype=np.int32)
            val = np.asarray(data["value"], dtype=np.float32)
            def_left = (
                np.asarray(data["default_left"], dtype=np.uint8)
                if "default_left" in data.files
                else np.ones(len(val), dtype=np.uint8)
            )
            gain = (
                np.asarray(data["gain"], dtype=np.float32)
                if "gain" in data.files
                else np.zeros(len(val), dtype=np.float32)
            )
            nn_weights = None
            nn_scale = 0.35
            if "nn_W1" in data.files:
                nn_weights = (
                    np.ascontiguousarray(data["nn_mean"], dtype=np.float32),
                    np.ascontiguousarray(data["nn_inv_std"], dtype=np.float32),
                    np.ascontiguousarray(data["nn_W1"], dtype=np.float32),
                    np.ascontiguousarray(data["nn_b1"], dtype=np.float32),
                    np.ascontiguousarray(data["nn_W2"], dtype=np.float32),
                    np.ascontiguousarray(data["nn_b2"], dtype=np.float32),
                )
                nn_scale = float(data["nn_scale"][0]) if "nn_scale" in data.files else 0.35

        if offsets.ndim != 1 or len(offsets) < 1 or offsets[0] != 0:
            raise ValueError("Invalid offsets array in model archive.")
        if np.any(np.diff(offsets) < 0) or int(offsets[-1]) != len(feat):
            raise ValueError("Non-monotonic or out-of-bounds offsets in model archive.")
        if not (len(feat) == len(thresh) == len(left) == len(right) == len(val) == len(def_left) == len(gain)):
            raise ValueError("Mismatched node array lengths in model archive.")

        n_trees = len(offsets) - 1
        trees: list[CompactHistTree] = []
        for i in range(n_trees):
            s, e = int(offsets[i]), int(offsets[i + 1])
            tree = CompactHistTree(
                feature=feat[s:e],
                threshold=thresh[s:e],
                left=left[s:e],
                right=right[s:e],
                value=val[s:e],
                default_left=def_left[s:e],
                gain=gain[s:e],
            )
            _validate_tree_structure(tree, n_features=n_feat)
            trees.append(tree)

        model = cls(n_estimators=n_trees, learning_rate=float(lr), use_nn=nn_weights is not None, nn_scale=nn_scale)
        model.base_score_ = float(base_score)
        model.n_features_in_ = n_feat
        model.trees_ = trees
        model._flat_cache = (offsets, feat, thresh, left, right, val, def_left)
        model._nn_weights = nn_weights
        model._is_fitted = True
        return model


class DeepXGBoostClassifier(DeepXGBoostRegressor):
    """Standalone 2nd-Order Histogram Gradient Boosted Binary & Multiclass Classifier."""

    def __init__(self, random_state: int = 42, scale_pos_weight: float = 1.0, **overrides: Any):
        if scale_pos_weight <= 0.0:
            raise ValueError(f"scale_pos_weight must be > 0, got {scale_pos_weight}")
        self.scale_pos_weight = float(scale_pos_weight)
        params: dict[str, Any] = {
            "n_estimators": 80,
            "learning_rate": 0.09,
            "max_depth": 5,
            "max_bin": 128,
            "min_child_weight": 1.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 3.0,
            "reg_alpha": 0.5,
            "objective": "binary_logloss",
            "random_state": random_state,
        }
        params.update(overrides)
        super().__init__(**params)
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int32)
        self._ovr_models: list[DeepXGBoostRegressor] = []
        self._is_multiclass: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        base_margin: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> DeepXGBoostClassifier:
        y_arr = np.asarray(y)
        uniq = np.unique(y_arr)
        if len(uniq) < 2:
            raise ValueError(f"DeepXGBoostClassifier requires at least 2 classes, got {uniq.tolist()}.")

        self.classes_ = uniq
        if len(uniq) == 2 and np.all(np.isin(uniq, [0, 1])):
            self._is_multiclass = False
            self._ovr_models = []
            y_f32 = y_arr.astype(np.float32)
            sw = sample_weight
            if self.scale_pos_weight != 1.0:
                pos_w = np.where(y_f32 == 1.0, np.float32(self.scale_pos_weight), np.float32(1.0))
                sw = pos_w if sw is None else (np.asarray(sw, dtype=np.float32) * pos_w)
            self._fit_core(
                X=X,
                y=y_f32,
                sample_weight=sw,
                base_margin=base_margin,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                is_binary=True,
            )
            return self

        # Joint K-Class C++ Softmax path (scales to 50-100+ classes in one C++ call)
        self._is_multiclass = True
        self._ovr_models = []
        X32 = self._validate_X(X, allow_empty=False)
        n_samples, n_features = X32.shape
        self.n_features_in_ = n_features
        n_classes = len(uniq)
        y_cls = np.searchsorted(uniq, y_arr).astype(np.int32)

        sw32: np.ndarray | None = None
        if sample_weight is not None:
            sw32 = np.asarray(sample_weight, dtype=np.float32)
            if sw32.ndim != 1 or len(sw32) != n_samples:
                raise ValueError(f"sample_weight must be 1D with length {n_samples}.")

        if HAS_CPP and self.max_depth <= 20:
            bin_edges = compute_bin_edges(X32, max_bin=self.max_bin)
            X_q = quantize_features(X32, bin_edges)
            offsets, feat, thresh, left, right, val, dl, gain = fit_multiclass_cpp(
                X=X32,
                X_q=X_q,
                y_cls=y_cls,
                sample_weight=sw32,
                bin_edges=bin_edges,
                n_classes=n_classes,
                n_estimators=self.n_estimators,
                lr=self.learning_rate,
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                gamma=self.gamma,
                seed=self.random_state,
            )
            n_trees = len(offsets) - 1
            self.trees_ = [
                CompactHistTree(
                    feature=feat[offsets[i] : offsets[i + 1]],
                    threshold=thresh[offsets[i] : offsets[i + 1]],
                    left=left[offsets[i] : offsets[i + 1]],
                    right=right[offsets[i] : offsets[i + 1]],
                    value=val[offsets[i] : offsets[i + 1]],
                    default_left=dl[offsets[i] : offsets[i + 1]],
                    gain=gain[offsets[i] : offsets[i + 1]],
                )
                for i in range(n_trees)
            ]
            self._flat_cache = (offsets, feat, thresh, left, right, val, dl)
            self._is_fitted = True
            return self

        # Pure-NumPy fallback (OvR)
        base_params = self.get_params()
        base_params["objective"] = "binary_logloss"
        for k_idx, cls_val in enumerate(uniq):
            y_bin = (y_arr == cls_val).astype(np.float32)
            p_k = dict(base_params)
            p_k["random_state"] = self.random_state + k_idx * 997
            m_k = DeepXGBoostRegressor(**p_k)
            m_k._fit_core(X=X32, y=y_bin, sample_weight=sw32, is_binary=True)
            self._ovr_models.append(m_k)

        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray, base_margin: np.ndarray | None = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(f"This {self.__class__.__name__} instance is not fitted yet. Call 'fit' first.")
        if self._is_multiclass:
            X32 = self._validate_X(X, allow_empty=True)
            if X32.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {X32.shape[1]} features, but model was trained with {self.n_features_in_} features."
                )
            if X32.shape[0] == 0:
                return np.empty((0, len(self.classes_)), dtype=np.float32)
            if HAS_CPP and self._flat_cache is not None and not self._ovr_models:
                c_off, c_feat, c_th, c_le, c_ri, c_va, c_dl = self._flat_cache
                return predict_multiclass_cpp(
                    X32, len(self.classes_), c_off, c_feat, c_th, c_le, c_ri, c_va, c_dl, self.learning_rate
                )
            logits = np.column_stack([m._predict_raw(X32) for m in self._ovr_models]).astype(np.float32)
            logits -= logits.max(axis=1, keepdims=True)
            exps = np.exp(np.clip(logits, -30.0, 0.0))
            return exps / np.sum(exps, axis=1, keepdims=True)

        raw = self._predict_raw(X, base_margin=base_margin)
        z = np.clip(raw, -30.0, 30.0)
        p1 = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        return np.column_stack([np.float32(1.0) - p1, p1])

    def predict(self, X: np.ndarray, base_margin: np.ndarray | None = None) -> np.ndarray:
        proba = self.predict_proba(X, base_margin=base_margin)
        if self._is_multiclass:
            return self.classes_[np.argmax(proba, axis=1)]
        return (proba[:, 1] >= 0.5).astype(np.int32)

    def score(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        """Scikit-learn compatible mean accuracy."""
        y_true = np.asarray(y)
        y_pred = self.predict(X)
        correct = (y_true == y_pred).astype(np.float64)
        if sample_weight is not None:
            return float(np.average(correct, weights=np.asarray(sample_weight, dtype=np.float64)))
        return float(np.mean(correct))

    def save(self, path: str | Path) -> None:
        """Serialize classifier (including multiclass `classes_` metadata) to `.npz`."""
        p = Path(path)
        super().save(p)
        actual_p = p if (p.exists() and p.stat().st_size > 0) else p.with_suffix(p.suffix + ".npz")
        data = dict(np.load(actual_p, allow_pickle=False))
        data["clf_is_multiclass"] = np.array([1 if self._is_multiclass else 0], dtype=np.int32)
        data["clf_classes"] = np.asarray(self.classes_)
        np.savez_compressed(actual_p, **data)

    @classmethod
    def load(cls, path: str | Path) -> DeepXGBoostClassifier:
        """Load a serialized classifier (binary or multiclass) from `.npz`."""
        base = super().load(path)
        assert isinstance(base, DeepXGBoostClassifier)
        with np.load(path, allow_pickle=False) as d:
            if "clf_is_multiclass" in d:
                base._is_multiclass = bool(int(d["clf_is_multiclass"][0]))
            if "clf_classes" in d:
                base.classes_ = np.array(d["clf_classes"])
        return base


class DeepXGBoostTurbo(DeepXGBoostRegressor):
    """Hardware-tuned balanced accuracy & speed preset (80xD5, max_bin=128, Quad+LogCosh)."""

    def __init__(self, random_state: int = 42, **overrides: Any):
        params: dict[str, Any] = {
            "n_estimators": 80,
            "learning_rate": 0.09,
            "max_depth": 5,
            "max_bin": 128,
            "min_child_weight": 3.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 2.0,
            "reg_alpha": 0.25,
            "objective": "quad_logcosh",
            "use_nn": "auto",
            "nn_hidden": 32,
            "nn_epochs": 25,
            "nn_scale": 0.35,
            "random_state": random_state,
        }
        params.update(overrides)
        super().__init__(**params)


class DeepXGBoostMicroCPU(DeepXGBoostRegressor):
    """Ultra-compact CPU/edge preset (55xD4, max_bin=64, tiny .npz footprint)."""

    def __init__(self, random_state: int = 42, **overrides: Any):
        params: dict[str, Any] = {
            "n_estimators": 55,
            "learning_rate": 0.11,
            "max_depth": 4,
            "max_bin": 64,
            "min_child_weight": 8.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 3.5,
            "reg_alpha": 0.6,
            "objective": "quad_logcosh",
            "random_state": random_state,
        }
        params.update(overrides)
        super().__init__(**params)


class DeepXGBoostAdaptive(DeepXGBoostRegressor):
    """Scale-adaptive, noise-robust preset tuned from 10 rows to 10M+ rows.

    Automatically adapts `max_bin`, `max_depth`, regularization, GOSS sampling,
    and MLP gating to `n_samples` during `fit()` while keeping `quad_logcosh`
    outlier-robust gradients throughout.
    """

    def __init__(self, random_state: int = 42, **overrides: Any):
        params: dict[str, Any] = {
            "n_estimators": 80,
            "learning_rate": 0.06,
            "max_depth": 5,
            "max_bin": 127,
            "min_child_weight": 3.0,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "reg_lambda": 3.0,
            "reg_alpha": 0.5,
            "objective": "quad_logcosh",
            "use_nn": "auto",
            "nn_hidden": 32,
            "nn_epochs": 20,
            "nn_scale": 0.25,
            "use_goss": False,
            "goss_top_rate": 0.2,
            "goss_other_rate": 0.1,
            "random_state": random_state,
        }
        params.update(overrides)
        super().__init__(**params)

    def _fit_core(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        base_margin: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
        is_binary: bool = False,
    ) -> DeepXGBoostRegressor:
        n_samples = int(np.asarray(X).shape[0])
        saved = {
            "max_bin": self.max_bin,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "use_goss": self.use_goss,
            "goss_top_rate": self.goss_top_rate,
            "goss_other_rate": self.goss_other_rate,
            "use_nn": self.use_nn,
        }
        try:
            if n_samples <= 128:
                # Tiny noisy regime (e.g., 10 rows): prevent single-point spikes & over-binning
                self.max_bin = min(self.max_bin, max(4, n_samples // 2 + 1))
                self.max_depth = min(self.max_depth, 3)
                self.min_child_weight = max(self.min_child_weight, 1.0)
                self.reg_lambda = max(self.reg_lambda, 5.0)
                self.reg_alpha = max(self.reg_alpha, 0.5)
                if n_samples <= 64:
                    self.subsample = 1.0
                self.use_goss = False
                self.use_nn = False
            elif n_samples >= 500_000:
                # Huge noisy regime (e.g., 1M-10M rows): smooth bins + GOSS + strong variance control
                self.max_bin = min(self.max_bin, 63)
                self.min_child_weight = max(self.min_child_weight, 20.0)
                self.reg_lambda = max(self.reg_lambda, 10.0)
                self.reg_alpha = max(self.reg_alpha, 1.0)
                self.subsample = min(self.subsample, 0.8)
                self.colsample_bytree = min(self.colsample_bytree, 0.8)
                self.use_goss = True
                self.goss_top_rate = 0.2
                self.goss_other_rate = 0.1
                self.use_nn = False
            elif n_samples >= 50_000:
                self.max_bin = min(self.max_bin, 127)
                if n_samples >= 100_000:
                    self.use_goss = True
            return super()._fit_core(
                X=X,
                y=y,
                sample_weight=sample_weight,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                base_margin=base_margin,
                is_binary=is_binary,
            )
        finally:
            for k, v in saved.items():
                setattr(self, k, v)


class DeepXGBoostCPUMicro(DeepXGBoostRegressor):
    """CPU-Micro variant: ultra-low RAM, tiny .npz footprint, fast on 10 rows to 100k rows."""

    def __init__(self, random_state: int = 42, **overrides: Any):
        params: dict[str, Any] = {
            "n_estimators": 45,
            "learning_rate": 0.10,
            "max_depth": 4,
            "max_bin": 64,
            "min_child_weight": 8.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 4.0,
            "reg_alpha": 0.8,
            "objective": "quad_logcosh",
            "use_nn": False,
            "use_goss": False,
            "random_state": random_state,
        }
        params.update(overrides)
        self.device_used_ = "cpu-micro"
        super().__init__(**params)


class DeepXGBoostCUDATurbo(DeepXGBoostRegressor):
    """CUDA-Turbo variant: high-throughput, noise-robust preset for huge tables (100k-10M+ rows).

    Uses `_core_cuda.so` when available and wired; otherwise falls back cleanly to the
    multi-core C++17 GOSS engine with `device_used_='cpu-turbo-fallback'`.
    """

    def __init__(self, random_state: int = 42, device: str = "auto", **overrides: Any):
        self.device = device
        cuda_so = Path(__file__).resolve().parent / "_core_cuda.so"
        cuda_dll = Path(__file__).resolve().parent / "_core_cuda.dll"
        self.cuda_available_ = cuda_so.exists() or cuda_dll.exists()
        self.device_used_ = "cuda" if (self.cuda_available_ and device in ("auto", "cuda")) else "cpu-turbo-fallback"
        params: dict[str, Any] = {
            "n_estimators": 100,
            "learning_rate": 0.07,
            "max_depth": 6,
            "max_bin": 127,
            "min_child_weight": 16.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 6.0,
            "reg_alpha": 0.5,
            "objective": "quad_logcosh",
            "use_nn": False,
            "use_goss": True,
            "goss_top_rate": 0.25,
            "goss_other_rate": 0.15,
            "random_state": random_state,
        }
        params.update(overrides)
        super().__init__(**params)
