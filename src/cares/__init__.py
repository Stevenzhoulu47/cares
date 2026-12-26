"""CARES: conformal adaptive risk estimation for multivariate telemetry."""
from .calibration import ConformalCalibrator
from .config import CARESConfig
from .detector import CARES, RiskResult
from .forecasting import FARX
from .fusion import (bonferroni_combine, brown_fisher, cauchy_combine, fisher_combine, hmp_combine,
                     stouffer_combine)
from .streaming import StepResult, StreamingMonitor
from ._utils import MinMaxScaler, minmax_scale, segments

__version__ = "1.0.0"

__all__ = [
    "CARES", "CARESConfig", "RiskResult", "StreamingMonitor", "StepResult", "FARX", "ConformalCalibrator",
    "cauchy_combine", "fisher_combine", "stouffer_combine", "bonferroni_combine", "hmp_combine", "brown_fisher",
    "MinMaxScaler", "minmax_scale", "segments", "__version__",
]
