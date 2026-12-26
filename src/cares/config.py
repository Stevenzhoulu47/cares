"""Configuration of the CARES detector."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Optional, Tuple

from .fusion import FUSION_RULES

__all__ = ["CARESConfig"]


@dataclass(frozen=True)
class CARESConfig:
    """All hyper-parameters of :class:`cares.CARES`.

    The defaults are the settings used for every dataset in the accompanying experiments.

    Forecaster
        ``lags``, ``factors``, ``factor_lags``, ``ridge``, ``use_factors``: see :class:`cares.FARX`.
    Data split
        The training series is split chronologically into a fitting part (``fit_frac``), a
        calibration part (``cal_frac``) and a validation part (the remainder).
    Alarm budget
        ``alpha`` is the target fraction of normal time steps that raise an alarm. The alarm threshold
        is the ``1 - alpha`` quantile of the risk on the validation part.
    Residual normalisation
        ``local_scale`` enables a winsorised EWMA volatility estimate with rate ``ewma``.
    Evidence
        ``global_channel`` adds a residual-energy channel (``'l2'`` or ``'mahalanobis'``, ``None`` to
        disable) with weight ``global_weight``; ``evt``/``evt_tail``/``evt_mode`` control the
        generalised Pareto tail, applied to the global channel and, if ``kpi_evt`` is set, to every
        KPI. ``conformal=False`` replaces conformal p-values by Gaussian tail probabilities.
        ``min_support`` is the minimum number of distinct calibration scores a KPI needs to be used.
    Fusion
        ``fusion`` is one of ``'cauchy'``, ``'fisher'``, ``'stouffer'``, ``'bonferroni'``, ``'hmp'``,
        ``'brown'`` and ``'omnibus'``; ``p_trunc`` caps p-values before the Cauchy combination.
    Recalibration
        With ``adaptive`` enabled the stream is processed in blocks of ``block`` steps and, after each
        block, the scores of time steps that are at least ``quarantine`` steps away from any alarm are
        appended to FIFO calibration buffers of size ``max(buffer, n_calibration)``.
    Temporal aggregation
        ``temporal=None`` gives the instantaneous risk ``-log10 p``. ``'scan'`` combines multi-scale
        Stouffer statistics over ``scales``; ``'cusum'`` accumulates log e-values (``e_calibrator``
        ``'mixture'`` or ``'power'`` with ``kappa``) in a CUSUM capped at ``cusum_cap``.
    """

    lags: int = 16
    factors: int = 8
    factor_lags: int = 4
    ridge: float = 1.0
    use_factors: bool = True
    fit_frac: float = 0.6
    cal_frac: float = 0.2
    alpha: float = 0.005
    local_scale: bool = True
    ewma: float = 0.002
    global_channel: Optional[str] = "l2"
    global_weight: float = 0.5
    evt: bool = True
    evt_tail: float = 0.05
    evt_mode: str = "tail"
    kpi_evt: bool = False
    conformal: bool = True
    min_support: int = 20
    fusion: str = "cauchy"
    p_trunc: float = 0.99
    adaptive: bool = True
    block: int = 256
    buffer: int = 4000
    quarantine: int = 32
    temporal: Optional[str] = None
    scales: Tuple[int, ...] = field(default=(1, 2, 4, 8, 16, 32))
    zclip: float = 4.0
    cusum_cap: float = 10.0
    e_calibrator: str = "mixture"
    kappa: float = 0.1
    seed: int = 0

    def replace(self, **changes) -> "CARESConfig":
        """Return a copy with some fields changed."""
        unknown = set(changes) - set(self.__dataclass_fields__)
        if unknown:
            raise TypeError(f"unknown CARES parameter(s): {', '.join(sorted(unknown))}")
        if "scales" in changes:
            changes["scales"] = tuple(int(s) for s in changes["scales"])
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CARESConfig":
        return cls().replace(**d)

    def validate(self) -> "CARESConfig":
        def check(cond, msg):
            if not cond:
                raise ValueError(msg)
        check(self.lags >= 1 and self.factor_lags >= 1 and self.factors >= 1, "lags, factors and factor_lags must be >= 1")
        check(self.ridge > 0, "ridge must be positive")
        check(0 < self.fit_frac < 1 and 0 < self.cal_frac < 1 and self.fit_frac + self.cal_frac < 1,
              "fit_frac and cal_frac must be in (0, 1) and sum to less than 1")
        check(0 < self.alpha < 0.5, "alpha must be in (0, 0.5)")
        check(0 < self.ewma < 1, "ewma must be in (0, 1)")
        check(self.global_channel in (None, "l2", "mahalanobis"), "global_channel must be None, 'l2' or 'mahalanobis'")
        check(0 <= self.global_weight < 1, "global_weight must be in [0, 1)")
        check(0 < self.evt_tail < 0.5, "evt_tail must be in (0, 0.5)")
        check(self.evt_mode in ("tail", "beyond"), "evt_mode must be 'tail' or 'beyond'")
        check(self.fusion in FUSION_RULES, f"fusion must be one of {FUSION_RULES}")
        check(0.5 < self.p_trunc <= 1, "p_trunc must be in (0.5, 1]")
        check(self.block >= 1 and self.buffer >= 1 and self.quarantine >= 0, "block, buffer and quarantine must be positive")
        check(self.temporal in (None, "scan", "cusum"), "temporal must be None, 'scan' or 'cusum'")
        check(len(self.scales) >= 1 and all(s >= 1 for s in self.scales), "scales must be positive integers")
        check(self.e_calibrator in ("mixture", "power"), "e_calibrator must be 'mixture' or 'power'")
        return self
