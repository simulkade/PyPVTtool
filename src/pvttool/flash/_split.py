"""The two-phase split that the VLE and LLE flashes share."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.flash._fluid import Fluid
from pvttool.flash._rachford_rice import rachford_rice_nr, xy_calc


@dataclass
class Split:
    """Two phases, ``x`` and ``y``, with a fraction ``V`` of ``y``."""

    x: np.ndarray
    y: np.ndarray
    V: float
    ln_K: np.ndarray
    error: float       # the largest |ln(f_x / f_y)|
    gibbs: float       # G / RT of the split, up to a function of T, P and the feed
    converged: bool
    trivial: bool      # both phases are the feed

    @property
    def inside(self) -> bool:
        return self.converged and not self.trivial and 0.0 < self.V < 1.0


def _straddle(ln_K):
    """``ln K`` shifted, if all its values have the same sign, to lie on both sides of 0."""
    if ln_K.max() > 0.0 > ln_K.min():
        return ln_K
    return ln_K - 0.5 * (ln_K.max() + ln_K.min())


def split(fluid: Fluid, ln_K: np.ndarray, phases: tuple[int, int], options: FlashOptions,
          negative: bool = False) -> Split:
    """Solve for equal fugacities from the K-values ``ln_K`` (y over x).

    With ``negative``, the phase fraction can have any value for which the mole fractions are
    positive (Whitson and Michelsen 1989, Fluid Phase Equilib. 53, 51-71).  Without it, the search
    ends when the fraction stays outside [0, 1].

    The Rachford-Rice equation is solved at every step.  The K-values follow by successive
    substitution, accelerated every five steps (the dominant-eigenvalue method), and from the 15th
    step by Newton's method where that halves the error.  Between two phases (0 < V < 1) neither
    may raise the Gibbs energy: near a spinodal the error is small far from the solution."""
    z = fluid.z
    V = 0.5

    def downhill(new, s):
        return not 0.0 < s.V < 1.0 or (0.0 < new.V < 1.0 and new.gibbs <= s.gibbs + 1e-13)

    def evaluate(u, V):
        u = _straddle(u)
        K = np.exp(u)
        V, _ = rachford_rice_nr(z, K, V)
        x, y = xy_calc(z, V, K)
        ln_phi_x, Zx, _ = fluid.ln_phi(x, phases[0])
        ln_phi_y, Zy, _ = fluid.ln_phi(y, phases[1])
        r = ln_phi_x - ln_phi_y - u
        with np.errstate(divide="ignore", invalid="ignore"):
            g = ((1.0 - V) * (x @ (np.log(x) + ln_phi_x)) + V * (y @ (np.log(y) + ln_phi_y)))
        return Split(x, y, V, u, float(np.abs(r).max()), float(g), False,
                     bool(u @ u < options.trivial_solution_max_error
                          and abs(np.log(Zx / Zy)) < 1e-2)), r

    if fluid.n < 2 or np.ptp(ln_K) == 0.0:
        return Split(z, z, np.nan, np.zeros(fluid.n), np.inf, np.inf, False, True)

    s, r = evaluate(ln_K, V)
    r_old, outside = None, 0
    for j in range(1, options.iteration + 1):
        if not np.isfinite(s.error) or s.trivial:
            break
        if s.error < options.accuracy:
            s.converged = True
            break
        if not negative:
            outside = 0 if 0.0 < s.V < 1.0 else outside + 1
            u = s.ln_K + r
            if outside >= 5 or not u.max() > 0.0 > u.min():
                break
        if j >= 15 and s.error < 1.0:
            step = _newton_step(fluid, s, r, phases)
            if step is not None:
                new, r_new = evaluate(s.ln_K + step, s.V)
                if new.error < 0.5 * s.error and downhill(new, s):
                    s, r, r_old = new, r_new, None
                    continue
        if j % 5 == 0 and r_old is not None:
            lam = (r @ r_old) / (r_old @ r_old)
            if 0.01 < lam < 0.99:
                new, r_new = evaluate(s.ln_K + r / (1.0 - lam), s.V)
                if downhill(new, s):
                    s, r, r_old = new, r_new, r
                    continue
        r_old = r
        s, r = evaluate(s.ln_K + r, s.V)
    return s


def _newton_step(fluid, s, r, phases):
    """The Newton step in ``ln K``, with the phase fraction following from Rachford-Rice."""
    K, z = np.exp(s.ln_K), fluid.z
    D = 1.0 + s.V * (K - 1.0)
    dV = (z * K / D**2) / (z @ ((K - 1.0) / D) ** 2)
    dx = -(np.diag(s.V * K) + np.outer(K - 1.0, dV)) / D[:, None]     # d ln x / d ln K
    Jx = fluid.derivatives(s.x, phases[0])[0]
    Jy = fluid.derivatives(s.y, phases[1])[0]
    eye = np.eye(fluid.n)
    try:
        step = np.linalg.solve(eye - Jx @ dx + Jy @ (dx + eye), r)
    except np.linalg.LinAlgError:
        return None
    return step if np.all(np.isfinite(step)) and np.abs(step).max() < 2.0 else None
