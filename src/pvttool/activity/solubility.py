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
solubility is the LLE's solvent-rich composition.

The functions take a UNIFAC table (a variant name or a ``UnifacParameters``) and the two
components' subgroups, as :func:`pvttool.activity.unifac.unifac_gammas` does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import brentq, root

from .unifac import _ln_gamma, _setup

#: The composition grid the binary is scanned on: log-spaced in x1 up to 0.5 and in
#: x2 = 1 − x1 beyond, so both dilute ends are resolved.
_GRID = np.unique(np.concatenate([np.logspace(-16, np.log10(0.5), 161),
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


def _ln_a(s, T, x1):
    ln_g = _ln_gamma(s, T, np.array([x1, 1.0 - x1]))
    return np.log(x1) + ln_g[0], np.log1p(-x1) + ln_g[1]


def _lle(s, T, ln_a1, ln_a2, unstable):
    """The two liquid phases, from the grid's unstable region; None if not found."""
    i0, i1 = unstable[0], unstable[-1]

    def residual(v):
        x_lean = 1.0 / (1.0 + np.exp(-v[0]))
        x_rich = 1.0 / (1.0 + np.exp(-v[1]))
        a1l, a2l = _ln_a(s, T, x_lean)
        a1r, a2r = _ln_a(s, T, x_rich)
        return [a1l - a1r, a2l - a2r]

    logit = lambda x: np.log(x) - np.log1p(-x)  # noqa: E731
    # successive substitution from the dilute ends, the usual start for a strongly
    # immiscible pair; then the grid's spinodal points as a second start
    x_lean, x_rich = np.exp(ln_a1[-1] - (ln_a1[0] - np.log(_GRID[0]))), 1.0 - np.exp(
        ln_a2[0] - (ln_a2[-1] - np.log1p(-_GRID[-1])))
    starts = []
    xl, xr = np.clip(x_lean, 1e-300, 0.5), np.clip(x_rich, 0.5, 1 - 1e-15)
    for _ in range(200):
        a1r, a2r = _ln_a(s, T, xr)
        g1l = _ln_a(s, T, xl)[0] - np.log(xl)
        xl_new = float(np.clip(np.exp(a1r - g1l), 1e-300, 1 - 1e-15))
        a2l = _ln_a(s, T, xl_new)[1]
        g2r = a2r - np.log1p(-xr)
        xr_new = float(np.clip(1.0 - np.exp(a2l - g2r), 1e-15, 1 - 1e-15))
        done = abs(np.log(xl_new / xl)) < 1e-12 and abs(np.log1p(-xr_new) - np.log1p(-xr)) < 1e-12
        xl, xr = xl_new, xr_new
        if done:
            break
    starts.append((xl, xr))
    starts.append((_GRID[max(i0 - 1, 0)] / 2.0, (_GRID[min(i1 + 1, len(_GRID) - 1)] + 1.0) / 2.0))
    for xl, xr in starts:
        if not (0 < xl < xr < 1):
            continue
        sol = root(residual, [logit(xl), logit(xr)], method="hybr", tol=1e-13)
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-8:
            continue
        x_lean = 1.0 / (1.0 + np.exp(-sol.x[0]))
        x_rich = 1.0 / (1.0 + np.exp(-sol.x[1]))
        if x_lean < _GRID[i0] and x_rich > _GRID[i1] and x_rich - x_lean > 1e-6:
            return float(x_lean), float(x_rich)
    return None


def binary_solubility(T: float, solute: Mapping[int, int], solvent: Mapping[int, int],
                      variant="UNIFAC", ln_f: float = 0.0) -> BinarySolubility:
    """The solute's solubility in the solvent (mole fraction in the solvent-rich phase).

    Parameters
    ----------
    T : float
        Temperature [K].
    solute, solvent : mapping
        Subgroups ``{number: count}`` in the table's numbering.
    variant : str or UnifacParameters
        The UNIFAC table.
    ln_f : float
        ln of the solute's solid/liquid fugacity ratio at T: 0 for a liquid, < 0 for a
        solid.

    Raises
    ------
    UnknownSubgroup, MissingInteraction
        If the table cannot describe the pair.
    """
    s = _setup([solute, solvent], variant)
    T = float(T)
    a = np.array([_ln_a(s, T, x) for x in _GRID])
    ln_a1, ln_a2 = a[:, 0], a[:, 1]
    if not np.all(np.isfinite(a)):
        return BinarySolubility(np.nan, np.nan, "fail")
    unstable = np.flatnonzero(np.diff(ln_a1) < 0)
    lle = _lle(s, T, ln_a1, ln_a2, unstable) if len(unstable) else None
    if len(unstable) and lle is None:
        return BinarySolubility(np.nan, np.nan, "fail")
    if ln_f < 0:
        upper = lle[0] if lle else 1.0 - 1e-15
        if _ln_a(s, T, upper)[0] < ln_f:      # the solute oils out before it crystallises
            return BinarySolubility(lle[0], lle[1], "lle")
        u = np.log(_GRID[_GRID < upper])
        f = np.array([_ln_a(s, T, np.exp(v))[0] - ln_f for v in u])
        above = np.flatnonzero(f >= 0)
        hi = np.log(upper) if not len(above) else u[above[0]]
        lo = u[0] if not len(above) or above[0] == 0 else u[above[0] - 1]
        if _ln_a(s, T, np.exp(lo))[0] - ln_f > 0:
            return BinarySolubility(np.nan, np.nan, "fail")
        v = brentq(lambda v: _ln_a(s, T, np.exp(v))[0] - ln_f, lo, hi, xtol=1e-14)
        return BinarySolubility(float(np.exp(v)), np.nan, "sle")
    if lle is None:
        return BinarySolubility(np.nan, np.nan, "miscible")
    return BinarySolubility(lle[0], lle[1], "lle")
