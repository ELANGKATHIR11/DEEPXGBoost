"""DEEPXGBoost: Standalone physics-informed 2nd-order gradient boosting (zero xgboost dependency)."""

from .estimator import (
    DeepXGBoostAdaptive,
    DeepXGBoostClassifier,
    DeepXGBoostCPUMicro,
    DeepXGBoostCUDATurbo,
    DeepXGBoostMicroCPU,
    DeepXGBoostRegressor,
    DeepXGBoostTurbo,
)

# Public D-Boost aliases
DBoostAdaptive = DeepXGBoostAdaptive
DBoostCPUMicro = DeepXGBoostCPUMicro
DBoostCUDATurbo = DeepXGBoostCUDATurbo
DBoostRegressor = DeepXGBoostRegressor
DBoostClassifier = DeepXGBoostClassifier
DBoostTurbo = DeepXGBoostTurbo
DBoostMicroCPU = DeepXGBoostMicroCPU
from .features import HierarchicalEBEncoder, OrderedTargetEncoder, YukawaSpatialEncoder
from .objectives import (
    BaseObjective,
    BinaryLogLossObjective,
    HybridQuadLogCoshObjective,
    MSEObjective,
)

__version__ = "0.2.1"
__all__ = [
    "BaseObjective",
    "BinaryLogLossObjective",
    "DBoostAdaptive",
    "DBoostCPUMicro",
    "DBoostCUDATurbo",
    "DBoostClassifier",
    "DBoostMicroCPU",
    "DBoostRegressor",
    "DBoostTurbo",
    "DeepXGBoostAdaptive",
    "DeepXGBoostCPUMicro",
    "DeepXGBoostCUDATurbo",
    "DeepXGBoostClassifier",
    "DeepXGBoostMicroCPU",
    "DeepXGBoostRegressor",
    "DeepXGBoostTurbo",
    "HierarchicalEBEncoder",
    "HybridQuadLogCoshObjective",
    "MSEObjective",
    "OrderedTargetEncoder",
    "YukawaSpatialEncoder",
]
