"""Bubble and dew point calculations."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash import _curve
from pvttool.flash._fluid import LIQUID, Fluid
from pvttool.flash.stability import corners, feed_potential, run_trial

_T, _P = -2, -1     # the places of ln T and ln P in a point of the curve


def bubble_pressure(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[float, np.ndarray, bool]:
    """Bubble-point pressure at fixed temperature.

    Newton's method from Wilson's K-values.  If that fails, or finds a point that is not a bubble
    point, the saturation curve is followed from low pressure, through the critical point, to the
    given temperature.  A failure then normally means that there is no bubble point, for example
    because the temperature is above the mixture's critical one.  The liquid is not tested for a split into two
    liquids (see :func:`~pvttool.stability_lle_test`).

    Parameters
    ----------
    mixture : Mixture
        Mixture state.  ``mixture.temperature`` is the fixed T [K];
        ``mixture.pressure`` is not used.
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence settings.

    Returns
    -------
    P_bub : float
        Bubble-point pressure [Pa]; NaN if none was found.
    y_bub : np.ndarray, shape (n,)
        Incipient vapor mole fractions; NaN if none was found.
    converged : bool
        True if a bubble point was found.  A single phase (y equal to z, with the same density) is
        never reported as one.
    """
    return _saturation(mixture, thermo, options, bubble=True, free=_P)


def bubble_temperature(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[float, np.ndarray, bool]:
    """Bubble-point temperature at fixed pressure: the temperature at which the liquid starts to
    boil on heating.  The method is that of :func:`bubble_pressure`.

    Where the bubble pressure falls with temperature (above the cricondenbar temperature, or with a
    gas that dissolves better when hot), a second bubble temperature is that at which vapor forms on
    cooling.  It is returned only if there is no other.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.  ``mixture.pressure`` is the fixed P [Pa];
        ``mixture.temperature`` is not used.
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence settings.

    Returns
    -------
    T_bub : float
        Bubble-point temperature [K]; NaN if none was found.
    y_bub : np.ndarray, shape (n,)
        Incipient vapor mole fractions; NaN if none was found.
    converged : bool
        True if a bubble point was found.
    """
    return _saturation(mixture, thermo, options, bubble=True, free=_T)


def dew_pressure(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[float, np.ndarray, bool]:
    """Dew-point pressure at fixed temperature: the pressure at which the first liquid forms on
    compression.  The method is that of :func:`bubble_pressure`; the vapor at the result is also
    tested for stability, so that of two possible liquids the one that forms first is found.

    Between the critical temperature and the cricondentherm there is a second, higher (retrograde)
    dew pressure, at which the liquid disappears again; :func:`~pvttool.phase_envelope` gives both.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.  ``mixture.temperature`` is the fixed T [K];
        ``mixture.pressure`` is not used.
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence settings.

    Returns
    -------
    P_dew : float
        Dew-point pressure [Pa]; NaN if none was found.
    x_dew : np.ndarray, shape (n,)
        Incipient liquid mole fractions; NaN if none was found.
    converged : bool
        True if a dew point was found.
    """
    return _saturation(mixture, thermo, options, bubble=False, free=_P)


def dew_temperature(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[float, np.ndarray, bool]:
    """Dew-point temperature at fixed pressure: the temperature at which the first liquid forms on
    cooling.  The method is that of :func:`dew_pressure`.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.  ``mixture.pressure`` is the fixed P [Pa];
        ``mixture.temperature`` is not used.
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence settings.

    Returns
    -------
    T_dew : float
        Dew-point temperature [K]; NaN if none was found.
    x_dew : np.ndarray, shape (n,)
        Incipient liquid mole fractions; NaN if none was found.
    converged : bool
        True if a dew point was found.
    """
    return _saturation(mixture, thermo, options, bubble=False, free=_T)


def _saturation(mixture, thermo, options, bubble, free):
    options = options or FlashOptions()
    fluid = Fluid(mixture, thermo)
    if fluid.n == 1:
        value = _pure(fluid, thermo, free)
        return value, fluid.full(np.ones(1) if np.isfinite(value) else np.full(1, np.nan)), bool(
            np.isfinite(value))

    fixed = _T if free == _P else _P
    given = {"T": fluid.T} if free == _P else {"P": fluid.P}
    X = _curve.wilson_point(fluid, bubble, **given)
    X = _curve.substitute(fluid, X, bubble, free)
    point, _ = _curve.solve(fluid, X, bubble, fixed, options.accuracy)
    if point is not None and (point.r > 0.0) != bubble:
        point = None
    if not _forms(point, bubble, free):
        point = _follow(fluid, bubble, free, fixed, options) or point
    if point is not None and not bubble:
        point = _first_liquid(fluid, point, free, fixed, options)
    if point is None:
        return float("nan"), np.full(len(fluid.active), np.nan), False
    w = np.exp(fluid.ln_z + point.X[:-2])
    return (point.P if free == _P else point.T), fluid.full(w / w.sum()), True


def _forms(point, bubble, free) -> bool:
    """Whether the incipient phase starts to form at the point when P falls or T rises, for a bubble
    point, or when P rises or T falls, for a dew point.  At a retrograde point it disappears."""
    if point is None:
        return False
    slope = point.slopes[free]
    return bool(slope < 0.0 if (free == _P) == bubble else slope > 0.0)


def _follow(fluid, bubble, free, fixed, options):
    """The point where the saturation curve has the given T or P: the first at which the incipient
    phase forms, else the first retrograde one, else None."""
    value = np.log(fluid.T if fixed == _T else fluid.P)
    start = _curve.first_point(fluid, False, _curve.low_pressure(fluid))
    if start is None:
        return None
    a, retrograde = start, None
    for b, s, jump in _curve.trace(fluid, start):
        if jump or b.bubble == bubble:
            for X, kind in _curve.crossings(a, b, s, jump, fixed, value):
                if kind == bubble:
                    point, _ = _curve.solve(fluid, X, bubble, fixed, options.accuracy)
                    if _forms(point, bubble, free):
                        return point
                    retrograde = retrograde or point
        if b.bubble and not bubble or b.P > 1e9 or b.bubble and b.P < 0.5 * start.P:
            break
        a = b
    return retrograde


def _first_liquid(fluid, point, free, fixed, options):
    """The dew point of the liquid that forms first, where the vapour can form more than one."""
    for _ in range(fluid.n):
        fluid.T, fluid.P = point.T, point.P
        d, Z, _ = feed_potential(fluid)
        trials = [run_trial(fluid, d, Z, u, LIQUID, options) for u in corners(fluid)]
        best = min(trials, key=lambda t: t.tpd)
        if best.tpd > -1e-6:
            break
        X = np.append(best.ln_Y - fluid.ln_z, point.X[-2:])
        new, _ = _curve.solve(fluid, _curve.substitute(fluid, X, False, free), False, fixed,
                              options.accuracy)
        earlier = _forms(new, False, free) and (new.X[free] < point.X[free]) == (free == _P)
        if not earlier:
            break
        point = new
    return point


def _pure(fluid, thermo, free) -> float:
    """A single component's vapour pressure or boiling temperature, or NaN."""
    from pvttool.eos.psrk import eos_vapor_pressure

    component = fluid.components[0]
    if free == _P:
        try:
            return eos_vapor_pressure(component, fluid.T, thermo)
        except ValueError:
            return float("nan")
    Tc = float(fluid.Tc[0])
    Pc = float(fluid.Pc[0])
    if fluid.P >= Pc:
        return float("nan")

    def excess(T):
        return np.log(eos_vapor_pressure(component, T, thermo) / fluid.P)

    try:
        low = Tc / (1.0 + np.log(Pc / fluid.P) / fluid.wilson[0])
        while excess(low) > 0.0:
            low *= 0.9
        high = 0.5 * (low + Tc)
        while excess(high) < 0.0:
            high = 0.5 * (high + Tc)
            if Tc - high < 1e-5 * Tc:
                return float("nan")
        return float(brentq(excess, low, high, xtol=1e-9 * Tc, rtol=1e-12))
    except ValueError:
        return float("nan")
