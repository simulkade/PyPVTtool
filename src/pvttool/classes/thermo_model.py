"""Thermodynamic model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

MixingRule = Literal["vdw", "hv", "mhv1", "mhv2", "ws", "umr", "vtpr"]
Phase = Literal["liquid", "vapor"]

VALID_MIXING_RULES: tuple[MixingRule, ...] = ("vdw", "hv", "mhv1", "mhv2", "ws", "umr", "vtpr")
VALID_PHASES: tuple[Phase, ...] = ("liquid", "vapor")


@dataclass
class ThermoModel:
    """Configuration for the equation of state and mixing rule.

    Attributes
    ----------
    eos : Callable
        EOS function (default: :func:`~pvttool.preos`).  Signature:
        ``(mixture, thermo) -> EOSResult``.
    activity_model : Callable
        Activity coefficient model (default: :func:`~pvttool.nrtl`).  Signature:
        ``(T, x, components, bip) -> (g_ert, gamma)``.
    mixing_rule : {"vdw", "hv", "mhv1", "mhv2", "ws", "umr", "vtpr"}
        Mixing rule for cubic equations of state (default: ``"vdw"``).
        ``"vdw"`` = van der Waals, ``"hv"`` = Huron-Vidal, ``"mhv1"`` = MHV1,
        ``"mhv2"`` = MHV2, ``"ws"`` = Wong-Sandler, ``"umr"`` = UMR, ``"vtpr"`` = VTPR.
    phase : {"liquid", "vapor"}
        Which compressibility root to evaluate: ``"liquid"`` (smallest) or ``"vapor"`` (largest).
    compute_fugacity : bool
        If True (default), compute fugacity coefficients; if False, skip and return zeros.
    compute_residuals : bool
        If True (default), compute residual thermodynamic properties; if False, skip and return NaN.
        Flash, saturation, and stability routines skip them for speed.
    """

    eos: Callable = field(default=None)
    activity_model: Callable = field(default=None)
    mixing_rule: MixingRule = "vdw"
    phase: Phase = "liquid"
    compute_fugacity: bool = True
    compute_residuals: bool = True

    def __post_init__(self):
        # Defer import to avoid circular dependencies at module load time.
        if self.eos is None:
            from pvttool.eos.pr import preos
            self.eos = preos
        if self.activity_model is None:
            from pvttool.activity.nrtl import nrtl
            self.activity_model = nrtl
        if self.mixing_rule not in VALID_MIXING_RULES:
            raise ValueError(
                f"Unknown mixing_rule {self.mixing_rule!r}; expected one of {VALID_MIXING_RULES}"
            )
        if self.phase not in VALID_PHASES:
            raise ValueError(
                f"Unknown phase {self.phase!r}; expected one of {VALID_PHASES}"
            )
        self.compute_fugacity = bool(self.compute_fugacity)
        self.compute_residuals = bool(self.compute_residuals)
