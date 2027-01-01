"""Liquid-liquid equilibrium flash calculation."""

from __future__ import annotations

import warnings

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash._fluid import LIQUID, Fluid
from pvttool.flash._split import split
from pvttool.flash.stability import feed_potential, lle_trials


def lle_flash(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Liquid-liquid equilibrium flash at fixed T and P.

    Starts from the phases that :func:`~pvttool.stability_lle_test` finds and solves for equal
    fugacities (to ``options.accuracy`` in ``ln f``), with both phases evaluated as liquid
    (``thermo.phase = 1``).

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
    liquid2_y : np.ndarray, shape (n,)
        Mole fractions of phase 2, the one richer in the more volatile components (by Wilson's
        K-values).
    liquid1_x : np.ndarray, shape (n,)
        Mole fractions of phase 1.
    liquid2_frac : float
        Molar fraction of phase 2 in [0, 1].  If the feed does not split it is 0, and both
        compositions are the feed's.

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
        if unstable or any(t.status == 3 for t in trials):
            why = ("the feed is unstable, but no split converged" if unstable
                   else "the stability test was inconclusive")
            warnings.warn(f"lle_flash: {why} at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa",
                          RuntimeWarning, stacklevel=2)
        z = fluid.full(fluid.z)
        return z, z.copy(), 0.0

    x, y, V = best.x / best.x.sum(), best.y / best.y.sum(), best.V
    if (y - x) @ fluid.ln_k_wilson() < 0.0:
        x, y, V = y, x, 1.0 - V
    return fluid.full(y), fluid.full(x), float(V)
