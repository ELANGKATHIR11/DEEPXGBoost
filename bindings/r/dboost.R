# R bindings for the D-Boost C++17 native core (`_core.so` / `_core.dll`).
# Usage:
#   source("bindings/r/dboost.R")
#   dboost_load("src/deepxgboost/_core.so")

dboost_load <- function(lib_path) {
  if (!file.exists(lib_path)) {
    stop(sprintf("D-Boost native library not found: %s", lib_path))
  }
  dyn.load(lib_path)
  invisible(TRUE)
}

dboost_predict <- function(
  x_mat,
  tree_offsets,
  feature,
  threshold,
  left,
  right,
  value,
  default_left,
  learning_rate = 0.09,
  base_score = 0.0
) {
  if (!is.matrix(x_mat)) {
    stop("x_mat must be a numeric matrix.")
  }
  n_samples <- nrow(x_mat)
  n_features <- ncol(x_mat)
  n_trees <- length(tree_offsets) - 1L
  out_preds <- rep(as.double(base_score), n_samples)

  res <- .C(
    "predict_ensemble_cpp",
    x = as.single(t(x_mat)),
    n_samples = as.integer(n_samples),
    n_features = as.integer(n_features),
    tree_offsets = as.integer(tree_offsets),
    n_trees = as.integer(n_trees),
    feature = as.integer(feature),
    threshold = as.single(threshold),
    left = as.integer(left),
    right = as.integer(right),
    value = as.single(value),
    default_left = as.raw(default_left),
    learning_rate = as.single(learning_rate),
    out_preds = as.single(out_preds)
  )
  as.numeric(res$out_preds)
}

dboost_fit <- function(
  x_q,
  y,
  bin_edges,
  n_bins = 127L,
  n_estimators = 80L,
  lr = 0.09,
  max_depth = 5L,
  min_child_weight = 3.0,
  subsample = 0.85,
  colsample_bytree = 0.80,
  reg_lambda = 2.0,
  reg_alpha = 0.25,
  gamma = 0.0,
  obj_type = 0L,
  alpha = 0.5,
  logcosh_gamma = 1.0,
  seed = 42L
) {
  n_samples <- nrow(x_q)
  n_features <- ncol(x_q)
  preds <- numeric(n_samples)
  .C(
    "fit_ensemble_cpp",
    x_q = as.raw(t(x_q)),
    y = as.single(y),
    sample_weight = as.single(rep(1.0, n_samples)),
    n_samples = as.integer(n_samples),
    n_features = as.integer(n_features),
    bin_edges = as.single(bin_edges),
    n_bins = as.integer(n_bins),
    n_estimators = as.integer(n_estimators),
    lr = as.single(lr),
    max_depth = as.integer(max_depth),
    min_child_weight = as.single(min_child_weight),
    subsample = as.single(subsample),
    colsample_bytree = as.single(colsample_bytree),
    reg_lambda = as.single(reg_lambda),
    reg_alpha = as.single(reg_alpha),
    gamma = as.single(gamma),
    obj_type = as.integer(obj_type),
    alpha = as.single(alpha),
    logcosh_gamma = as.single(logcosh_gamma),
    seed = as.integer(seed),
    preds = as.single(preds)
  )
}
