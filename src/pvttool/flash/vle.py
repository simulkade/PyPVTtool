"""Vapor-liquid equilibrium flash calculations."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Literal

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash._fluid import LIQUID, VAPOR, Fluid
from pvttool.flash._split import Split, split
from pvttool.flash.stability import feed_potential, vle_trials

_PHASES = (LIQUID, VAPOR)


@dataclass(frozen=True, eq=False)
class VLEResult:
    """Result of :func:`vle_flash` or :func:`vle_flash_negative`.

    Attributes
    ----------
    y : np.ndarray, shape (n,)
        Vapor-phase mole fractions (feed composition for a single phase or failed flash).
    x : np.ndarray, shape (n,)
        Liquid-phase mole fractions (feed composition for a single phase or failed flash).
    beta_v : float
        Molar vapor fraction (in ``[0, 1]`` for :func:`vle_flash`; may lie outside ``[0, 1]``
        for :func:`vle_flash_negative`, or ``NaN`` if no two-phase solution was found).
    state : {"L", "V", "VL"}
        Phase state label.
    converged : bool
        True if the flash converged to a verified equilibrium (two-phase or stable single-phase).
    """

    y: np.ndarray
    x: np.ndarray
    beta_v: float
    state: Literal["L", "V", "VL"]
    converged: bool


def _starts(fluid: Fluid, options: FlashOptions) -> tuple[list[np.ndarray], bool]:
    """``ln K`` from each trial phase that makes the feed unstable, the most unstable first, and
    whether the stability test was conclusive."""
    vapor, liquid = vle_trials(fluid, options)
    found = [(t.tpd, t.ln_Y - fluid.ln_z) for t in vapor if t.status == 2]
    found += [(t.tpd, fluid.ln_z - t.ln_Y) for t in liquid if t.status == 2]
    found.sort(key=lambda f: f[0])
    return [ln_K for _, ln_K in found], all(t.status != 3 for t in vapor + liquid)


def _result(fluid: Fluid, s: Split) -> VLEResult:
    return VLEResult(
        y=fluid.full(s.y / s.y.sum()),
        x=fluid.full(s.x / s.x.sum()),
        beta_v=float(s.V),
        state="VL",
        converged=True,
    )


def vle_flash(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> VLEResult:
    """Isothermal vapor-liquid equilibrium flash at fixed T and P.

    Solves for equal fugacities in the two phases (to ``options.accuracy`` in ``ln f``), from
    Wilson's K-values.  If that gives no two phases with a lower Gibbs energy than the feed's, a
    stability test decides: the feed is a single phase, or the flash starts again from the phase that
    the test found.

    The vapor is the phase at the largest root of the equation of state.  At pressures at which its
    composition has no vapor root, both phases can be liquids.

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
    VLEResult
        Vapor/liquid compositions (``y``, ``x``), vapor fraction (``beta_v``),
        ``state`` (``"L"``, ``"V"``, or ``"VL"``), and ``converged`` flag.

    Warns
    -----
    RuntimeWarning
        If the feed is unstable and no vapor-liquid split converged (it may be one into two liquids:
        see :func:`~pvttool.lle_flash`), or if the stability test was inconclusive.
    """
    options = options or FlashOptions()
    fluid = Fluid(mixture, thermo)
    d, _, phase = feed_potential(fluid)
    g_feed = float(fluid.z @ d)
    ln_K = fluid.ln_k_wilson()
    tried = [split(fluid, ln_K, _PHASES, options)] if ln_K.max() > 0.0 > ln_K.min() else []

    conclusive = True
    if not (tried and tried[0].inside and tried[0].gibbs < g_feed + 1e-10):
        starts, conclusive = _starts(fluid, options)
        for ln_K in starts:
            tried.append(split(fluid, ln_K, _PHASES, options))
            if tried[-1].inside and tried[-1].gibbs < g_feed + 1e-10:
                break
        else:
            converged = True
            if starts:
                converged = False
                warnings.warn(
                    f"vle_flash: the feed is unstable at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa, but "
                    "no vapor-liquid split converged; it may split into two liquids (lle_flash)",
                    RuntimeWarning, stacklevel=2)
            elif not conclusive:
                converged = False
                warnings.warn(
                    f"vle_flash: single phase assumed at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa after "
                    "an inconclusive stability test", RuntimeWarning, stacklevel=2)
            z = fluid.full(fluid.z)
            return VLEResult(
                y=z,
                x=z.copy(),
                beta_v=0.0 if phase == LIQUID else 1.0,
                state="L" if phase == LIQUID else "V",
                converged=converged,
            )
    return _result(fluid, tried[-1])


def vle_flash_negative(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> VLEResult:
    """VLE flash allowing vapor fraction outside [0, 1] (negative flash).

    As :func:`vle_flash`, but the two phases may be in equilibrium with the feed outside the tie line
    between them: a vapor fraction below 0 is a subcooled liquid, one above 1 a superheated vapor.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.
    thermo : ThermoModel
        Thermodynamic model configuration.
    options : FlashOptions, optional
        Convergence tolerances and iteration limits.

    Returns
    -------
    VLEResult
        Vapor/liquid compositions (``y``, ``x``), vapor fraction (``beta_v``, possibly outside
        ``[0, 1]``, or ``NaN`` on failure), ``state``, and ``converged`` flag.

    Warns
    -----
    RuntimeWarning
        If no two different phases in equilibrium were found.
    """
    options = options or FlashOptions()
    fluid = Fluid(mixture, thermo)
    s = split(fluid, fluid.ln_k_wilson(), _PHASES, options, negative=True)
    if s.trivial or not s.converged:
        for ln_K in _starts(fluid, options)[0]:
            s = split(fluid, ln_K, _PHASES, options, negative=True)
            if s.converged and not s.trivial:
                break
    if s.trivial or not s.converged:
        _, _, phase = feed_potential(fluid)
        warnings.warn(f"vle_flash_negative: no two phases in equilibrium found at T={fluid.T:.6g} K, "
                      f"P={fluid.P:.6g} Pa", RuntimeWarning, stacklevel=2)
        z = fluid.full(fluid.z)
        return VLEResult(
            y=z,
            x=z.copy(),
            beta_v=float("nan"),
            state="L" if phase == LIQUID else "V",
            converged=False,
        )
    return _result(fluid, s)
