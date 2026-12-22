"""DEEPXGBoost: Standalone physics-informed 2nd-order gradient boosting (zero xgboost dependency)."""

from .estimator import (
    DeepXGBoostClassifier,
    DeepXGBoostMicroCPU,
    DeepXGBoostRegressor,
    DeepXGBoostTurbo,
)
from .features import HierarchicalEBEncoder, YukawaSpatialEncoder
from .objectives import (
    BaseObjective,
    BinaryLogLossObjective,
    HybridQuadLogCoshObjective,
    MSEObjective,
)

__version__ = "0.1.1"
__all__ = [
    "BaseObjective",
    "BinaryLogLossObjective",
    "DeepXGBoostClassifier",
    "DeepXGBoostMicroCPU",
    "DeepXGBoostRegressor",
    "DeepXGBoostTurbo",
    "HierarchicalEBEncoder",
    "HybridQuadLogCoshObjective",
    "MSEObjective",
    "YukawaSpatialEncoder",
]
