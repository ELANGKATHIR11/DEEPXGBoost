"""DEEPXGBoost: Standalone physics-informed 2nd-order gradient boosting (zero xgboost dependency)."""

from .estimator import DeepXGBoostMicroCPU, DeepXGBoostRegressor, DeepXGBoostTurbo
from .features import HierarchicalEBEncoder, YukawaSpatialEncoder
from .objectives import BaseObjective, HybridQuadLogCoshObjective, MSEObjective

__version__ = "0.1.0"
__all__ = [
    "DeepXGBoostRegressor",
    "DeepXGBoostTurbo",
    "DeepXGBoostMicroCPU",
    "YukawaSpatialEncoder",
    "HierarchicalEBEncoder",
    "BaseObjective",
    "HybridQuadLogCoshObjective",
    "MSEObjective",
]
