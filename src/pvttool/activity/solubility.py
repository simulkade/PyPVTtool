"""Mutual solubility of a solute and a solvent from an activity-coefficient model.

For a binary of a solute (1) and a solvent (2) at temperature T, with the pure (subcooled)
liquid as each component's reference state:

* **a solid solute** saturates where its activity equals the solid/liquid fugacity ratio,
  ``x1 γ1(x1) = F`` (solid–liquid equilibrium, the solid phase pure);
* **a liquid solute** that splits from the solvent does so where both components'
  activities are equal in the two liquid phases (liquid–liquid equilibrium):
  ``x1' γ1' = x1'' γ1''`` and ``x2' γ2' = x2'' γ2''``;
* a liquid that does not split is **miscible**: no solubility exists.

A solid whose activity would reach the binodal before reaching F oils out first: its
solubility is the LLE's solvent-rich composition.  A model that predicts three liquids (NRTL with
a large alpha can) has two gaps; the one nearest to the pure solvent is taken.

The activity coefficients come from a UNIFAC table and the two components' subgroups, or from
any activity model and two components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping
import warnings

import numpy as np
from scipy.optimize import brentq, minimize_scalar, root
from scipy.special import expit

from pvttool._constants import R

from .unifac import _ln_gamma, _setup, component_groups

#: The composition grid the binary is scanned on: log-spaced in x1 up to 0.5 and in
#: x2 = 1 − x1 beyond, so both dilute ends are resolved, and every 0.01 between, where the
#: gap near a consolute point is narrow.
_GRID = np.unique(np.concatenate([np.logspace(-16, np.log10(0.5), 161),
                                  np.linspace(0.105, 0.895, 80),
                                  1.0 - np.logspace(np.log10(0.5), -12, 121)]))


@dataclass(frozen=True)
class BinarySolubility:
    """The result of :func:`binary_solubility`.

    ``x1``: the solute's mole fraction in the solvent-rich phase at saturation (NaN when
    ``state`` is ``miscible`` or ``fail``).  ``x1_rich``: in the solute-rich liquid (LLE
    only).  ``state``: ``sle``, ``lle``, ``miscible`` or ``fail``."""

    x1: float
    x1_rich: float
    state: str


def solid_fugacity_ratio(T, Tm, dH_fus, dCp: float | str = 0.0) -> np.ndarray:
    """ln of the solid/liquid fugacity ratio of a pure component, ``ln(f_S / f_L)`` [-]: the
    ``ln_f`` of :func:`binary_solubility`.  It is the logarithm, not the ratio itself.

    For numeric ``dCp``:
    ``-(dH_fus/R) (1/T - 1/Tm) + (dCp/R) (Tm/T - 1 - ln(Tm/T))`` below the melting point, and 0
    at and above it, where the component is a liquid.  The effect of pressure and solid-solid
    transitions are left out.

    For ``dCp="entropy"`` (Yalkowsky / Walden approximation ``dCp = dS_fus = dH_fus / Tm``):
    ``-(dH_fus / (R Tm)) ln(Tm / T)``, which is strictly ``<= 0`` for all ``0 < T < Tm``.

    Parameters
    ----------
    T, Tm : array_like
        Temperature and melting temperature [K].  All arguments are broadcast together.
    dH_fus : array_like
        Enthalpy of fusion at ``Tm`` [J/mol].  If it is not known, Walden's rule estimates it
        for rigid organic molecules: ``56.5 * Tm``.
    dCp : array_like or {"entropy"}, optional
        Heat capacity of the liquid less that of the solid [J/(mol K)], taken as constant, or
        ``"entropy"`` to set ``dCp = dH_fus / Tm``.  A very large constant numeric ``dCp``
        (e.g. ``dCp > dH_fus / Tm``) can yield an unphysical positive ``ln(f_S / f_L)`` below
        ``Tm``; a ``RuntimeWarning`` is emitted in that case.

    Returns
    -------
    np.ndarray
        NaN where ``Tm``, or below the melting point another value, is NaN.

    Raises
    ------
    ValueError
        If a temperature is not positive, ``dH_fus`` is negative, or ``dCp`` is an unknown string.
    """
    if isinstance(dCp, str):
        if dCp != "entropy":
            raise ValueError(
                f"solid_fugacity_ratio: unknown dCp option {dCp!r}; expected a number or 'entropy'"
            )
        T, Tm, dH_fus = (np.asarray(v, dtype=float) for v in (T, Tm, dH_fus))
        if np.any(T <= 0) or np.any(Tm <= 0):
            raise ValueError("solid_fugacity_ratio: temperatures must be positive [K]")
        if np.any(dH_fus < 0):
            raise ValueError("solid_fugacity_ratio: dH_fus must not be negative")
        with np.errstate(invalid="ignore", divide="ignore"):
            ln_f = -(dH_fus / (R * Tm)) * np.log(Tm / T)
        return np.where(T >= Tm, 0.0, ln_f)

    T, Tm, dH_fus, dCp = (np.asarray(v, dtype=float) for v in (T, Tm, dH_fus, dCp))
    if np.any(T <= 0) or np.any(Tm <= 0):
        raise ValueError("solid_fugacity_ratio: temperatures must be positive [K]")
    if np.any(dH_fus < 0):
        raise ValueError("solid_fugacity_ratio: dH_fus must not be negative")
    r = Tm / T
    ln_f = -dH_fus / (R * Tm) * (r - 1.0) + dCp / R * (r - 1.0 - np.log(r))
    out = np.where(T >= Tm, 0.0, ln_f)
    if np.any((T < Tm) & (out > 0.0)):
        warnings.warn(
            "solid_fugacity_ratio: constant-dCp extrapolation gave ln(f_S/f_L) > 0 below Tm "
            "(dCp is too large for this temperature; e.g. dCp > dH_fus / Tm)",
            RuntimeWarning,
            stacklevel=2,
        )
    return out


def solid_vapor_pressure(T, p_liquid, Tm, dH_fus, dCp: float | str = 0.0) -> np.ndarray:
    """Sublimation (solid) vapor pressure [Pa] from subcooled liquid vapor pressure.

    ``P_sat,S(T) = P_sat,L(T) * (f_S / f_L)`` below ``Tm``, and ``P_sat,L(T)`` at and above ``Tm``.

    Parameters
    ----------
    T : array_like
        Temperature [K].
    p_liquid : array_like
        Pure (subcooled) liquid vapor pressure [Pa] at ``T``.
    Tm, dH_fus : array_like
        Melting temperature [K] and enthalpy of fusion [J/mol].
    dCp : array_like or {"entropy"}, optional
        Passed to :func:`solid_fugacity_ratio`.

    Returns
    -------
    np.ndarray
        Solid vapor pressure [Pa].

    Raises
    ------
    ValueError
        If any ``p_liquid`` is negative, or arguments to :func:`solid_fugacity_ratio` are invalid.
    """
    p_liq = np.asarray(p_liquid, dtype=float)
    if np.any(p_liq < 0):
        raise ValueError("solid_vapor_pressure: p_liquid must not be negative")
    return p_liq * np.exp(solid_fugacity_ratio(T, Tm, dH_fus, dCp=dCp))


def _ln_a(ln_gamma, x1, x2=None):
    """ln of both components' activities at ``x1``, a number or an array.  Give ``x2`` where
    1 − x1 would lose it to rounding.  ``ln_gamma`` takes compositions, shape (..., 2)."""
    x1 = np.asarray(x1, dtype=float)
    ln_x2 = np.log1p(-x1) if x2 is None else np.log(x2)
    ln_g = ln_gamma(np.stack([x1, 1.0 - x1 if x2 is None else x2], axis=-1))
    return np.log(x1) + ln_g[..., 0], ln_x2 + ln_g[..., 1]


def _lle_bracketed(ln_gamma, i0, i1):
    """The two liquid phases by bracketing, for a narrow gap near the consolute point, where
    Newton's method falls into the trivial solution; None if there is no bracket.

    a1 rises with x1 up to the lean spinodal and again from the rich one.  At a level L of
    ln a1 between its two extremes there is one composition on each branch, and by
    Gibbs-Duhem the difference of ln a2 between them is monotone in L."""
    last = len(_GRID) - 1
    a1 = lambda x: float(_ln_a(ln_gamma, x)[0])  # noqa: E731
    spinodal = [minimize_scalar(lambda x: sign * a1(x), method="bounded",
                                bounds=(_GRID[max(i - 1, 0)], _GRID[min(i + 1, last)]),
                                options={"xatol": 1e-12}).x
                for sign, i in ((-1, i0), (1, i1 + 1))]
    low, high = a1(spinodal[1]), min(a1(spinodal[0]), a1(_GRID[-1]))
    if not a1(_GRID[0]) < low < high:
        return None

    def phases(level):
        f = lambda x: a1(x) - level  # noqa: E731
        ends = []
        for lo, hi in ((_GRID[0], spinodal[0]), (spinodal[1], _GRID[-1])):
            f_lo, f_hi = f(lo), f(hi)
            # at an extreme level one phase is the spinodal itself, to rounding
            ends.append(lo if f_lo >= 0 else hi if f_hi <= 0
                        else brentq(f, lo, hi, xtol=1e-16, rtol=1e-14))
        return ends

    def gap(level):
        lean, rich = phases(level)
        return float(_ln_a(ln_gamma, lean)[1] - _ln_a(ln_gamma, rich)[1])

    if gap(low) * gap(high) >= 0:
        return None
    lean, rich = phases(brentq(gap, low, high, xtol=1e-15, rtol=1e-14))
    return (float(lean), float(rich)) if rich - lean > 1e-6 else None


def _solve_split(ln_gamma, xl, yr):
    """The two liquid phases by Newton's method from the lean phase's x1 and the rich phase's
    x2; None if it does not converge to two phases.

    The rich phase is carried by its x2, which can be far below the spacing of numbers
    near 1 (water saturated with a wax)."""
    def residual(v):                              # v: each phase's ln(x1/x2)
        a1l, a2l = _ln_a(ln_gamma, expit(v[0]), expit(-v[0]))
        a1r, a2r = _ln_a(ln_gamma, expit(v[1]), expit(-v[1]))
        return [a1l - a1r, a2l - a2r]

    sol = root(residual, [np.log(xl) - np.log1p(-xl), np.log1p(-yr) - np.log(yr)],
               method="hybr", tol=1e-13)
    if not sol.success or np.max(np.abs(sol.fun)) > 1e-8:
        return None
    lean, rich = expit(sol.x)
    return (float(lean), float(rich)) if rich - lean > 1e-6 else None


def _lle(ln_gamma, ln_a1, ln_a2, unstable):
    """The two liquid phases around all of the grid's unstable compositions; None if not
    found."""
    i0, i1 = unstable[0], unstable[-1]

    # successive substitution from the dilute ends, the usual start for a strongly
    # immiscible pair; then the grid's spinodal points as a second start
    xl = np.clip(np.exp(ln_a1[-1] - (ln_a1[0] - np.log(_GRID[0]))), 1e-300, 0.5)
    yr = np.clip(np.exp(ln_a2[0] - (ln_a2[-1] - np.log1p(-_GRID[-1]))), 1e-300, 0.5)
    for _ in range(200):
        a1r, a2r = _ln_a(ln_gamma, 1.0 - yr, yr)
        g1l = _ln_a(ln_gamma, xl)[0] - np.log(xl)
        xl_new = float(np.clip(np.exp(a1r - g1l), 1e-300, 1 - 1e-15))
        a2l = _ln_a(ln_gamma, xl_new)[1]
        yr_new = float(np.clip(np.exp(a2l - (a2r - np.log(yr))), 1e-300, 1 - 1e-15))
        done = abs(np.log(xl_new / xl)) < 1e-12 and abs(np.log(yr_new / yr)) < 1e-12
        xl, yr = xl_new, yr_new
        if done:
            break
    starts = [(xl, yr), (_GRID[max(i0 - 1, 0)] / 2.0,
                         (1.0 - _GRID[min(i1 + 1, len(_GRID) - 1)]) / 2.0)]
    for xl, yr in starts:
        split = _solve_split(ln_gamma, xl, yr) if xl + yr < 1 else None
        if split and split[0] < _GRID[i0] and split[1] > _GRID[i1]:
            return split
    return _lle_bracketed(ln_gamma, i0, i1)


def _is_global(ln_gamma, ln_a1, ln_a2, split):
    """Whether no composition of the grid lies below the two phases' common tangent."""
    l1, l2 = _ln_a(ln_gamma, split[0])
    return np.min(_GRID * (ln_a1 - l1) + (1.0 - _GRID) * (ln_a2 - l2)) > -1e-7


def _first_gap(ln_gamma, ln_a1, ln_a2, unstable):
    """The gap nearest to the pure solvent where there are several (three liquids), from the
    lower convex hull of the Gibbs energy of mixing; None if not found."""
    g = _GRID * ln_a1 + (1.0 - _GRID) * ln_a2
    hull = []
    for k in range(len(_GRID)):
        while len(hull) > 1:
            i, j = hull[-2:]
            if (g[j] - g[i]) * (_GRID[k] - _GRID[i]) < (g[k] - g[i]) * (_GRID[j] - _GRID[i]):
                break
            hull.pop()
        hull.append(k)
    for i, j in zip(hull, hull[1:]):
        inside = unstable[(unstable >= i) & (unstable < j)]
        if j - i > 1 and len(inside):
            return (_solve_split(ln_gamma, _GRID[i], 1.0 - _GRID[j])
                    or _lle_bracketed(ln_gamma, inside[0], inside[-1]))
    return None


def _sle(ln_gamma, ln_f, x_max):
    """The composition below ``x_max`` at which the solute's activity is exp(ln_f).

    Solved in v = ln x1, where ln a1 = v + ln gamma1 is nearly linear at the dilute end,
    so that it holds for any solubility, however small."""
    def f(v):
        x = np.exp(v)
        return float(v + ln_gamma(np.array([x, 1.0 - x]))[0] - ln_f)

    hi = float(np.log(x_max))
    if f(hi) <= 0:                       # F = 1 to rounding, in a miscible solvent
        return x_max
    step = 1.0
    lo = min(hi, ln_f - float(ln_gamma(np.array([0.0, 1.0]))[0])) - step
    while f(lo) > 0:                     # ends: ln gamma1 is bounded
        step *= 2.0
        lo -= step
    return float(np.exp(brentq(f, lo, hi, xtol=1e-14)))


def _of_model(model: Callable, T: float, components: list, bip):
    """ln gamma of an activity model, which takes one composition at a time, for many."""
    def ln_gamma(x):
        gamma = [model(T, row, components, bip)[1] for row in x.reshape(-1, 2)]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.reshape(gamma, x.shape))
    return ln_gamma


def binary_solubility(T: float, solute, solvent, variant="UNIFAC", ln_f: float = 0.0,
                      bip=None) -> BinarySolubility:
    """The solute's solubility in the solvent (mole fraction in the solvent-rich phase).

    Parameters
    ----------
    T : float
        Temperature [K].
    solute, solvent : mapping or Component
        Components, or for a UNIFAC table also subgroups ``{number: count}`` in its numbering.
    variant : str, UnifacParameters or callable
        The UNIFAC table, or an activity model ``(T, x, components, bip) -> (g_ert, gamma)``
        such as :func:`~pvttool.nrtl`, :func:`~pvttool.uniquac` or a function of your own.
    ln_f : float
        ln of the solute's solid/liquid fugacity ratio at T: 0 for a liquid, < 0 for a
        solid (:func:`solid_fugacity_ratio`).
    bip : BIP, optional
        An activity model's parameters, with the solute as component 1 (index 0) and the
        solvent as component 2.  Not used with a UNIFAC table.

    Raises
    ------
    ValueError
        If ``ln_f`` is positive or not finite: above its melting point the solute is a
        liquid, ``ln_f = 0``.
    UnknownSubgroup, MissingInteraction
        If the table cannot describe the pair.
    """
    if not (np.isfinite(ln_f) and ln_f <= 0):
        raise ValueError(f"binary_solubility: ln_f = {ln_f} must be finite and <= 0 "
                         "(0 for a liquid solute)")
    T = float(T)
    if callable(variant):
        ln_gamma = _of_model(variant, T, [solute, solvent], bip)
    else:
        s = _setup(component_groups([solute, solvent], variant), variant)
        ln_gamma = lambda x: _ln_gamma(s, T, x)  # noqa: E731
    ln_a1, ln_a2 = _ln_a(ln_gamma, _GRID)
    if not (np.all(np.isfinite(ln_a1)) and np.all(np.isfinite(ln_a2))):
        return BinarySolubility(np.nan, np.nan, "fail")
    unstable = np.flatnonzero(np.diff(ln_a1) < 0)
    lle = None
    if len(unstable):
        for method in (_lle, _first_gap):
            lle = method(ln_gamma, ln_a1, ln_a2, unstable)
            if lle and _is_global(ln_gamma, ln_a1, ln_a2, lle):
                break
        else:
            return BinarySolubility(np.nan, np.nan, "fail")
    if ln_f < 0:
        if lle and _ln_a(ln_gamma, lle[0])[0] < ln_f:  # the solute oils out before it crystallises
            return BinarySolubility(lle[0], lle[1], "lle")
        x1 = _sle(ln_gamma, ln_f, lle[0] if lle else 1.0 - 1e-15)
        return BinarySolubility(x1, np.nan, "sle")
    if lle is None:
        return BinarySolubility(np.nan, np.nan, "miscible")
    return BinarySolubility(lle[0], lle[1], "lle")
