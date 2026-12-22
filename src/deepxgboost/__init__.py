"""DEEPXGBoost: Standalone physics-informed 2nd-order gradient boosting (zero xgboost dependency)."""

from .estimator import (
    DeepXGBoostClassifier,
    DeepXGBoostMicroCPU,
    DeepXGBoostRegressor,
    DeepXGBoostTurbo,
)

# Public D-Boost aliases
DBoostRegressor = DeepXGBoostRegressor
DBoostClassifier = DeepXGBoostClassifier
DBoostTurbo = DeepXGBoostTurbo
DBoostMicroCPU = DeepXGBoostMicroCPU
from .features import HierarchicalEBEncoder, YukawaSpatialEncoder
from .objectives import (
    BaseObjective,
    BinaryLogLossObjective,
    HybridQuadLogCoshObjective,
    MSEObjective,
)

__version__ = "0.1.2"
__all__ = [
    "BaseObjective",
    "BinaryLogLossObjective",
    "DBoostClassifier",
    "DBoostMicroCPU",
    "DBoostRegressor",
    "DBoostTurbo",
    "DeepXGBoostClassifier",
    "DeepXGBoostMicroCPU",
    "DeepXGBoostRegressor",
    "DeepXGBoostTurbo",
    "HierarchicalEBEncoder",
    "HybridQuadLogCoshObjective",
    "MSEObjective",
    "YukawaSpatialEncoder",
]
