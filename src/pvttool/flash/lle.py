"""Liquid-liquid equilibrium flash calculation."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash._fluid import LIQUID, Fluid
from pvttool.flash._split import split
from pvttool.flash.stability import feed_potential, lle_trials


@dataclass(frozen=True, eq=False)
class LLEResult:
    """Result of :func:`lle_flash`.

    Attributes
    ----------
    x1 : np.ndarray, shape (n,)
        Mole fractions of phase 1 (normalized feed if single-phase).
    x2 : np.ndarray, shape (n,)
        Mole fractions of phase 2 — when two liquids coexist, the one richer in the more
        volatile components (by Wilson's K-values); normalized feed if single-phase.
    beta : float
        Molar fraction of phase 2 in ``[0, 1]`` (``0.0`` if single-phase).
        Mass balance satisfies ``(1 - beta) * x1 + beta * x2 == z``.
    split : bool
        True if the feed splits into two liquid phases.
    converged : bool
        True if the calculation converged to a verified equilibrium state.
    """

    x1: np.ndarray
    x2: np.ndarray
    beta: float
    split: bool
    converged: bool


def lle_flash(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> LLEResult:
    """Liquid-liquid equilibrium flash at fixed T and P.

    Starts from the phases that :func:`~pvttool.stability_lle_test` finds and solves for equal
    fugacities (to ``options.accuracy`` in ``ln f``), with both phases evaluated as liquid
    (``thermo.phase = "liquid"``).

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, components, bip).
    thermo : ThermoModel
        Thermodynamic model configuration.
    options : FlashOptions, optional
        Convergence tolerances and iteration limits.

    Returns
    -------
    LLEResult
        Phase compositions (``x1``, ``x2``), phase-2 fraction (``beta``), ``split``,
        and ``converged``.

    Warns
    -----
    RuntimeWarning
        If the feed is unstable but no split converged, or if the stability test was inconclusive.
    """
    options = options or FlashOptions()
    fluid = Fluid(mixture, thermo)
    d, _, _ = feed_potential(fluid, LIQUID)
    g_feed = float(fluid.z @ d)
    groups = lle_trials(fluid, options)
    trials = sorted(groups[0] + groups[1], key=lambda t: t.tpd)
    unstable = [t for t in trials if t.status == 2]

    # From the feed and a trial phase, and from two trial phases
    best = None
    for a in unstable:
        for ln_Y in [fluid.ln_z] + [t.ln_Y for t in trials if t is not a]:
            s = split(fluid, a.ln_Y - ln_Y, (LIQUID, LIQUID), options)
            if s.inside and s.gibbs < g_feed + 1e-10 and (best is None or s.gibbs < best.gibbs - 1e-10):
                best = s
    if best is None:
        inconclusive = any(t.status == 3 for t in trials)
        converged = not (unstable or inconclusive)
        if not converged:
            why = ("the feed is unstable, but no split converged" if unstable
                   else "the stability test was inconclusive")
            warnings.warn(f"lle_flash: {why} at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa",
                          RuntimeWarning, stacklevel=2)
        z = fluid.full(fluid.z)
        return LLEResult(x1=z, x2=z.copy(), beta=0.0, split=False, converged=converged)

    x, y, V = best.x / best.x.sum(), best.y / best.y.sum(), best.V
    if (y - x) @ fluid.ln_k_wilson() < 0.0:
        x, y, V = y, x, 1.0 - V
    return LLEResult(x1=fluid.full(x), x2=fluid.full(y), beta=float(V), split=True, converged=True)
