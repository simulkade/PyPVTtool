"""The phase envelope: all bubble and dew points of a mixture."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import brentq

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos.gamma_phi import gamma_phi
from pvttool.flash import _curve
from pvttool.flash._fluid import Fluid


@dataclass(eq=False)
class PhaseEnvelope:
    """The saturation curve of a mixture, in the order in which it was traced: from the dew point at
    low pressure, through the critical point, to the bubble point at low pressure.

    Attributes
    ----------
    temperature, pressure : np.ndarray, shape (m,)
        The points [K], [Pa].
    incipient : np.ndarray, shape (m, n)
        Mole fractions of the incipient phase: the first liquid at a dew point, the first vapor at a
        bubble point.
    is_bubble : np.ndarray of bool, shape (m,)
        True for a bubble point, False for a dew point.
    critical_point : (float, float) or None
        Critical temperature [K] and pressure [Pa]; None if the curve does not reach it.
    cricondenbar : (float, float) or None
        Temperature and pressure of the point with the highest pressure; None if the curve has no
        such maximum.
    cricondentherm : (float, float) or None
        Temperature and pressure of the point with the highest temperature.
    complete : bool
        True if the curve came back to the pressure it started from.
    """

    temperature: np.ndarray
    pressure: np.ndarray
    incipient: np.ndarray
    is_bubble: np.ndarray
    critical_point: tuple[float, float] | None
    cricondenbar: tuple[float, float] | None
    cricondentherm: tuple[float, float] | None
    complete: bool


def phase_envelope(
    mixture: Mixture,
    thermo: ThermoModel,
    p_start: float | None = None,
    p_max: float = 1e8,
    max_points: int = 500,
) -> PhaseEnvelope:
    """Trace the phase envelope of a mixture of fixed composition.

    Follows the saturation curve by continuation in ln K, ln T and ln P (Michelsen 1980), so it
    passes the critical point, the cricondenbar and the cricondentherm.  The critical point is
    interpolated between the two points next to it; the two maxima are solved for.

    Only two phases are considered.  If the liquid can split in two (gas-rich mixtures of light and
    heavy components at low temperature, for example), part of the curve can be metastable, and the
    curve can end where one of its phases becomes unstable, or rise to ``p_max``; ``complete`` is
    then False.

    Parameters
    ----------
    mixture : Mixture
        The composition, components and interaction parameters; its temperature and pressure are
        not used.
    thermo : ThermoModel
        EOS configuration.
    p_start : float, optional
        Pressure [Pa] of the first dew point and the last bubble point (default 1 bar, or 2 % of the
        lowest critical pressure if that is less).
    p_max : float, optional
        Pressure [Pa] at which to give up on a curve that does not close (default 100 MPa).
    max_points : int, optional
        Largest number of points.

    Returns
    -------
    PhaseEnvelope

    Warns
    -----
    RuntimeWarning
        If the curve does not close (``complete`` is False).

    Raises
    ------
    ValueError
        If ``thermo.eos`` is :func:`~pvttool.gamma_phi`, the mixture has a single component, or no dew point
        is found at ``p_start``.
    """
    if thermo.eos is gamma_phi:
        raise ValueError("phase_envelope does not apply to gamma_phi (no critical point); "
                         "use an equation of state such as preos or psrkeos")
    fluid = Fluid(mixture, thermo)
    if fluid.n < 2:
        raise ValueError("the phase envelope of a single component is its vapour-pressure curve: "
                         "use eos_vapor_pressure")
    p_start = p_start or _curve.low_pressure(fluid)
    a = _curve.first_point(fluid, False, p_start)
    if a is None:
        raise ValueError(f"no dew point found at {p_start:.4g} Pa")

    points, critical, complete = [a], None, False
    maxima = {-1: [], -2: []}
    for b, s, jump in _curve.trace(fluid, a, max_points=max_points - 1):
        if jump and critical is None:
            critical = _curve.critical_point(fluid, a, b, s)
        for k in maxima:
            point = _maximum(fluid, a, b, s, jump, k)
            if point is not None:
                maxima[k].append(point)
        if b.bubble and b.P < p_start:
            complete = True
            # The end of the curve at p_start itself
            for X, kind in _curve.crossings(a, b, s, jump, -1, np.log(p_start)):
                end, _ = _curve.solve(fluid, X, kind, -1, 1e-9)
                if end is not None:
                    points.append(end)
                    break
            break
        points.append(b)
        if b.P > p_max:
            break
        a = b

    if not complete:
        end = points[-1]
        warnings.warn(
            f"phase_envelope: the curve ends at T={end.T:.6g} K, P={end.P:.6g} Pa without closing (complete=False). "
            "With this model the liquid may split in two there, or the pressure or the number of points has "
            "reached its limit", RuntimeWarning, stacklevel=2)

    def highest(k):
        found = [(float(np.exp(X[-2])), float(np.exp(X[-1]))) for X in maxima[k]]
        return max(found, key=lambda tp: tp[k]) if found else None

    X = np.array([p.X for p in points])
    w = np.exp(X[:, :-2]) * fluid.z
    full = np.zeros((len(points), len(fluid.active)))
    full[:, fluid.active] = w / w.sum(axis=1, keepdims=True)
    return PhaseEnvelope(
        temperature=np.exp(X[:, -2]), pressure=np.exp(X[:, -1]), incipient=full,
        is_bubble=np.array([p.bubble for p in points]), critical_point=critical,
        cricondenbar=highest(-1), cricondentherm=highest(-2), complete=complete)


def _maximum(fluid, a, b, s, jump, k):
    """``X`` at a maximum of ``X_k`` between two points, or None."""
    sign = np.sign(b.X[s] - a.X[s])
    if not (sign * a.tangent(s)[k] > 0.0 >= sign * b.tangent(s)[k]):
        return None

    def interpolated(u, h=1e-4):
        return (_curve.hermite(a, b, s, u + h)[k] - _curve.hermite(a, b, s, u - h)[k]) * sign

    def slope(u):
        X = _curve.hermite(a, b, s, u)
        point, _ = _curve.solve(fluid, X, a.bubble, s, 1e-9)
        if point is None:
            raise ArithmeticError
        slope.X = point.X
        return point.tangent(s)[k]

    if not jump:
        try:
            brentq(slope, 0.0, 1.0, xtol=1e-5)
            return slope.X
        except (ArithmeticError, ValueError):
            pass
    # Next to the critical point the equations cannot be solved; the interpolation is good there
    try:
        return _curve.hermite(a, b, s, brentq(interpolated, 0.0, 1.0))
    except ValueError:
        return None
