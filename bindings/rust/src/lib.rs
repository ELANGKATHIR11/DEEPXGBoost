//! Safe Rust FFI bindings to D-Boost's C++17 `_core` shared library.

use std::os::raw::c_int;

extern "C" {
    /// Parallel histogram-based ensemble prediction exported by `_core.{dll,so,dylib}`.
    pub fn predict_ensemble_cpp(
        x: *const f32,
        n_samples: c_int,
        n_features: c_int,
        tree_offsets: *const c_int,
        n_trees: c_int,
        feature: *const c_int,
        threshold: *const f32,
        left: *const c_int,
        right: *const c_int,
        value: *const f32,
        default_left: *const u8,
        learning_rate: f32,
        out_preds: *mut f32,
    );

    /// Full C++17 histogram gradient-boosting training entrypoint exported by `_core`.
    pub fn fit_ensemble_cpp(
        x_q: *const u8,
        y: *const f32,
        sample_weight: *const f32,
        n_samples: c_int,
        n_features: c_int,
        bin_edges: *const f32,
        n_bins: c_int,
        n_estimators: c_int,
        lr: f32,
        max_depth: c_int,
        min_child_weight: f32,
        subsample: f32,
        colsample_bytree: f32,
        reg_lambda: f32,
        reg_alpha: f32,
        gamma: f32,
        obj_type: c_int,
        alpha: f32,
        logcosh_gamma: f32,
        seed: c_int,
        preds: *mut f32,
    );
}

/// Safe wrapper around `predict_ensemble_cpp` for row-major `X` matrices.
pub struct DBoostModel {
    pub n_features: usize,
    pub learning_rate: f32,
    pub base_score: f32,
    pub tree_offsets: Vec<i32>,
    pub feature: Vec<i32>,
    pub threshold: Vec<f32>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub value: Vec<f32>,
    pub default_left: Vec<u8>,
}

impl DBoostModel {
    pub fn predict(&self, x: &[f32], n_samples: usize) -> Vec<f32> {
        assert_eq!(x.len(), n_samples * self.n_features, "Input shape mismatch");
        let n_trees = self.tree_offsets.len().saturating_sub(1);
        let mut out = vec![self.base_score; n_samples];
        if n_samples == 0 || n_trees == 0 {
            return out;
        }
        unsafe {
            predict_ensemble_cpp(
                x.as_ptr(),
                n_samples as c_int,
                self.n_features as c_int,
                self.tree_offsets.as_ptr(),
                n_trees as c_int,
                self.feature.as_ptr(),
                self.threshold.as_ptr(),
                self.left.as_ptr(),
                self.right.as_ptr(),
                self.value.as_ptr(),
                self.default_left.as_ptr(),
                self.learning_rate,
                out.as_mut_ptr(),
            );
        }
        out
    }
}
