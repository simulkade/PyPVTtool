"""The saturation curve of a mixture: its equations, and its continuation through the critical point
(Michelsen 1980, Fluid Phase Equilib. 4, 1-10).

A point is ``X = (ln K_1 ... ln K_n, ln T, ln P)``.  The feed z is in equilibrium with a first amount
of an incipient phase of composition ``w_i = K_i z_i``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.optimize import brentq

from pvttool.flash._fluid import LIQUID, VAPOR, Fluid

#: Largest change of ln K, ln T and ln P in one step of the continuation.
_MAX_STEP = (0.5, 0.03, 0.3)
#: A step may go across the critical point from |ln(Z_w / Z_z)| below the first value if all |ln K| are
#: below the second, or from |ln(Z_w / Z_z)| below the third.
_NEAR_CRITICAL = (0.3, 0.15, 0.1)
#: ln(Z_w / Z_z) below which two phases with the same composition are the same phase.
_SAME_PHASE = 1e-3


@dataclass
class Point:
    """A solution of the saturation equations."""

    X: np.ndarray
    bubble: bool          # the feed is the liquid, and the incipient phase the vapour
    r: float              # ln(Z_w / Z_z)
    jacobian: np.ndarray  # without the row of the specification
    slopes: np.ndarray    # d ln(sum w) / d ln T and / d ln P at fixed w

    @property
    def T(self) -> float:
        return float(np.exp(self.X[-2]))

    @property
    def P(self) -> float:
        return float(np.exp(self.X[-1]))

    def tangent(self, s: int) -> np.ndarray:
        """``dX / dX_s`` along the curve."""
        J = np.vstack([self.jacobian, np.eye(len(self.X))[s]])
        return np.linalg.solve(J, np.eye(len(self.X))[-1])


def wilson_point(fluid: Fluid, bubble: bool, T: float | None = None, P: float | None = None):
    """A first estimate of ``X`` from Wilson's K-values, at the given T or P."""
    sign = 1.0 if bubble else -1.0

    def excess(lnT, lnP):
        return np.logaddexp.reduce(fluid.ln_z + sign * fluid.ln_k_wilson(np.exp(lnT), np.exp(lnP)))

    if T is not None:
        ln_T = np.log(T)
        ln_P = sign * excess(ln_T, 0.0)
    else:
        ln_P = np.log(P)
        denominator = 1.0 + np.log(fluid.Pc / P) / fluid.wilson
        ln_Ts = np.log(fluid.Tc / np.maximum(denominator, 0.1))   # each component's boiling point
        low, high = ln_Ts.min() - 1e-3, ln_Ts.max() + 1e-3
        f = excess(low, ln_P), excess(high, ln_P)
        ln_T = (brentq(excess, low, high, args=(ln_P,), xtol=1e-6) if f[0] * f[1] < 0
                else 0.5 * (low + high))
    return np.append(sign * fluid.ln_k_wilson(np.exp(ln_T), np.exp(ln_P)), [ln_T, ln_P])


def substitute(fluid: Fluid, X: np.ndarray, bubble: bool, free: int, steps: int = 8) -> np.ndarray:
    """``X`` improved by successive substitution in ``ln K``, with Newton's method in the free
    variable, ``ln T`` (``free = -2``) or ``ln P`` (-1)."""
    pz, pw = (LIQUID, VAPOR) if bubble else (VAPOR, LIQUID)
    X = X.copy()
    for _ in range(steps):
        T, P = np.exp(X[-2:])
        w = np.exp(fluid.ln_z + X[:-2] - np.logaddexp.reduce(fluid.ln_z + X[:-2]))
        a, _, _ = fluid.ln_phi(fluid.z, pz, T, P)
        b, _, _ = fluid.ln_phi(w, pw, T, P)
        ln_K = a - b
        ln_S = np.logaddexp.reduce(fluid.ln_z + ln_K)
        w = np.exp(fluid.ln_z + ln_K - ln_S)
        h = 1e-5
        T1, P1 = (T * np.exp(h), P) if free == -2 else (T, P * np.exp(h))
        slope = float(w @ ((fluid.ln_phi(fluid.z, pz, T1, P1)[0] - a)
                           - (fluid.ln_phi(w, pw, T1, P1)[0]
                              - fluid.ln_phi(w, pw, T, P)[0]))) / h
        limit = 0.05 if free == -2 else 2.0
        if slope == 0.0 or not np.isfinite(slope):
            break
        error = np.abs(ln_K - X[:-2]).max()
        X[:-2] = ln_K
        X[free] -= np.clip(ln_S / slope, -limit, limit)
        if error < 1e-3 and abs(ln_S) < 1e-3:
            break
    return X


def solve(fluid: Fluid, X: np.ndarray, bubble: bool, s: int, tol: float,
          max_iter: int = 25, r_min: float = 0.0) -> tuple[Point | None, int]:
    """Newton's method for the saturation equations with ``X[s]`` fixed: the point and the number of
    iterations, or None if it fails or finds the trivial solution.

    With ``r_min``, steps are shortened to keep ``|ln(Z_w / Z_z)|`` above it: near a critical point
    the two roots of the equation of state exist only in a narrow region, and a full step can leave
    it."""
    n, z = fluid.n, fluid.z
    pz, pw = (LIQUID, VAPOR) if bubble else (VAPOR, LIQUID)
    limits = np.append(np.full(n, 3.0), [0.1, 1.5])
    X = X.copy()
    free = np.delete(np.arange(n + 2), s % (n + 2))
    last = np.inf
    for k in range(1, max_iter + 1):
        T, P = np.exp(X[-2:])
        ln_w = fluid.ln_z + X[:-2]
        ln_S = np.logaddexp.reduce(ln_w)
        w = np.exp(ln_w - ln_S)
        a, Zz, _ = fluid.ln_phi(z, pz, T, P)
        b, Zw, _ = fluid.ln_phi(w, pw, T, P)
        F = np.append(X[:-2] + b - a, ln_S)
        error = np.abs(F).max()
        if not np.isfinite(error) or (k > 8 and error > 10.0 * last):
            return None, k
        last = min(last, error)
        Jw, wT, wP = fluid.derivatives(w, pw, T, P)
        _, zT, zP = fluid.derivatives(z, pz, T, P, composition=False)
        J = np.zeros((n + 1, n + 2))
        J[:n, :n] = np.eye(n) + Jw
        J[:n, n], J[:n, n + 1] = wT - zT, wP - zP
        J[n, :n] = w
        if error < tol:
            r = float(np.log(Zw / Zz))
            if abs(r) < _SAME_PHASE and np.abs(X[:-2]).max() < 0.01:
                return None, k
            return Point(X, bubble, r, J, np.array([w @ (zT - wT), w @ (zP - wP)])), k
        try:
            step = np.linalg.solve(J[:, free], -F)
        except np.linalg.LinAlgError:
            return None, k
        step *= min(1.0, 1.0 / max(np.abs(step / limits[free]).max(), 1e-300))
        new = X.copy()
        new[free] += step
        if r_min > 0.0:
            for _ in range(10):
                if abs(_ln_z_ratio(fluid, new, bubble)) > r_min:
                    break
                step *= 0.5
                new[free] = X[free] + step
        X = new
    return None, max_iter


def hermite(a: Point, b: Point, s: int, u: float) -> np.ndarray:
    """``X`` between two points, at the fraction ``u`` of the change in ``X_s``, by cubic
    interpolation with the tangents."""
    h = b.X[s] - a.X[s]
    return ((1 + 2 * u) * (1 - u) ** 2 * a.X + u**2 * (3 - 2 * u) * b.X
            + h * u * (1 - u) * ((1 - u) * a.tangent(s) - u * b.tangent(s)))


def trace(fluid: Fluid, start: Point, tol: float = 1e-9, max_points: int = 1000
          ) -> Iterator[tuple[Point, int, bool]]:
    """The points of the curve after ``start``, each with the variable that was specified to reach
    it and whether the step went across the critical point.

    The specified variable is the one that changes fastest along the curve.  The curve is first
    followed towards larger P.  It ends where no further point is found; the caller stops it
    earlier."""
    n = fluid.n
    scale = np.append(np.full(n, _MAX_STEP[0]), _MAX_STEP[1:])
    a, passed = start, []
    t = a.tangent(-1) / scale
    t /= np.abs(t).max()          # per step, as a fraction of the largest step
    size, slow = 0.3, 0
    for _ in range(max_points):
        s = int(np.argmax(np.abs(t)))
        found, across = None, True
        main, distance = _to_critical(fluid, a, t * scale)
        near = (abs(a.r) < _NEAR_CRITICAL[0] and np.abs(a.X[:n]).max() < _NEAR_CRITICAL[1]
                or abs(a.r) < _NEAR_CRITICAL[2])
        for _ in range(25):
            # A point too close to the critical one cannot be told from the trivial solution: step
            # across from some distance, or come closer if that fails
            close = distance < 1.5 * size
            jump = close and near and across
            k = main if close else s
            part = 2.0 * distance if jump else min(size, 0.4 * distance)
            X, step = _predict(passed, a, k, t * scale * part)
            r_min = 0.25 * abs(a.r) if close else 0.0
            b, iterations = solve(fluid, X, a.bubble ^ jump, k, tol, 15, r_min)
            if b is not None and _continues(a, b, step, scale, jump):
                found = b
                break
            if jump:
                mirror_X = _mirror(fluid, a)
                for spec in (-1, main):
                    b, iterations = solve(fluid, mirror_X, not a.bubble, spec, tol, 15, r_min)
                    if (b is not None and a.r * b.r < 0.0
                            and np.abs(a.X[:n] + b.X[:n]).max() < 0.5 * np.abs(a.X[:n]).max()):
                        found = b
                        break
                if found is not None:
                    break
                across = False
                continue
            size = 0.4 * min(size, part)
            if size < 1e-4:
                return
        slow = slow + 1 if (close or size < 1e-2) and not jump else 0
        if found is None or slow > 20:
            return
        yield found, k, jump
        b = found
        moved = (b.X - a.X) / scale
        t_new = b.tangent(k) / scale
        t_new /= np.abs(t_new).max()
        part = slice(n) if jump else slice(None)
        t = t_new if t_new[part] @ moved[part] > 0 else -t_new
        if jump:
            size = min(size, 0.3)
        elif iterations <= 3:
            size = min(1.0, 1.5 * size)
        else:
            size = min(1.0, 1.2 * size) if iterations <= 5 else 0.6 * size
        passed.append(a)
        a = b


def _predict(passed, a, k, step):
    """An estimate of the point ``step`` away from ``a`` along the tangent, and the step to it: by
    cubic extrapolation in ``X_k`` from ``a`` and the last point at least half as far back."""
    for old in reversed(passed[-8:]):
        interval = a.X[k] - old.X[k]
        if interval * step[k] <= 0.0:
            break
        if abs(step[k]) <= 2.0 * abs(interval):
            X = hermite(old, a, k, 1.0 + step[k] / interval)
            if np.abs(X - a.X - step).max() < 0.5 * np.abs(step).max():
                return X, X - a.X
            break
    return a.X + step, step


def _mirror(fluid, a):
    """An estimate of the point across the critical point at the same P.  For a nearly pure fluid the
    curve is a hairpin: there ln K has the opposite sign, and T differs only so much that the feed
    has both roots, about as far apart as the two phases are at ``a``."""
    sign = 1.0 if a.bubble else -1.0
    for shift in np.append(0.0, np.geomspace(1e-7, 1e-2, 51)):
        _, z_liq, z_vap = fluid._call(fluid.z, LIQUID, a.T * np.exp(sign * shift), a.P)
        if np.log(z_vap / z_liq) > 0.8 * abs(a.r):
            break
    else:
        shift = 0.0
    return np.append(-a.X[:-2], [a.X[-2] + sign * shift, a.X[-1]])


def _to_critical(fluid, a, direction):
    """The component with the largest |ln K|, and how many times ``direction`` the critical point is
    away, or infinity.  There all ln K and ln(Z_w / Z_z) go through zero together; at an azeotrope
    the densities stay different, and in a dense mixture they can be equal elsewhere."""
    main = int(np.argmax(np.abs(a.X[:-2])))
    if direction[main] == 0.0 or a.X[main] / direction[main] >= 0.0:
        return main, np.inf
    distance = -a.X[main] / direction[main]
    h = 1e-4 * min(1.0, distance)
    slope = (_ln_z_ratio(fluid, a.X + h * direction, a.bubble) - a.r) / h
    left = a.X[:-2] + distance * direction[:-2]
    # While the critical point is far away, its direction is only roughly that of the tangent
    if np.abs(left).max() > 0.5 * abs(a.X[main]) or abs(a.r + distance * slope) > 0.5 * abs(a.r):
        return main, np.inf
    return main, distance


def _ln_z_ratio(fluid, X, bubble):
    pz, pw = (LIQUID, VAPOR) if bubble else (VAPOR, LIQUID)
    T, P = np.exp(X[-2:])
    w = np.exp(fluid.ln_z + X[:-2])
    return float(np.log(fluid.ln_phi(w, pw, T, P)[1] / fluid.ln_phi(fluid.z, pz, T, P)[1]))


def _continues(a, b, step, scale, jump):
    """Whether ``b`` is the next point of the curve, and not one of another branch."""
    far = np.abs((b.X - a.X - step) / scale).max() / np.abs(step / scale).max()
    flipped = a.X[:-2] @ b.X[:-2] < 0.0 and a.r * b.r < 0.0
    return far < 0.5 and flipped == jump


def critical_point(fluid: Fluid, a: Point, b: Point, s: int) -> tuple[float, float]:
    """T and P of the critical point between two points, one on each side: by interpolation to
    ``ln K = 0``, after moving the points closer.  Closer than about 0.01 in ln K the equations are
    nearly singular, and rounding outweighs the gain."""
    for _ in range(4):
        new = [solve(fluid, hermite(a, b, s, u), p.bubble, s, 1e-10, 12)[0]
               for u, p in ((0.25, a), (0.75, b))]
        if None in new or np.abs(new[0].X[:-2]).max() < 0.01:
            break
        a, b = new
    X = hermite(a, b, s, a.X[s] / (a.X[s] - b.X[s]))
    return float(np.exp(X[-2])), float(np.exp(X[-1]))


def crossings(a: Point, b: Point, s: int, jump: bool, k: int, value: float
              ) -> Iterator[tuple[np.ndarray, bool]]:
    """Estimates of ``X``, and the type of point, where ``X_k`` takes ``value`` between two points.
    They are looked for along the interpolated curve, which may turn back between the points."""
    u = np.linspace(0.0, 1.0, 21)
    X = np.array([hermite(a, b, s, v) for v in u])
    f = X[:, k] - value
    for i in np.nonzero(f[:-1] * f[1:] <= 0.0)[0]:
        v = u[i] + (u[1] - u[0]) * (f[i] / (f[i] - f[i + 1]) if f[i] != f[i + 1] else 0.0)
        guess = hermite(a, b, s, v)
        guess[k] = value
        yield guess, (a.bubble if not jump or v < 0.5 else b.bubble)


def first_point(fluid: Fluid, bubble: bool, P: float, tol: float = 1e-9) -> Point | None:
    """The bubble or dew point at the low pressure ``P``, from Wilson's K-values."""
    X = substitute(fluid, wilson_point(fluid, bubble, P=P), bubble, -2, 15)
    return solve(fluid, X, bubble, -1, tol)[0]


def low_pressure(fluid: Fluid) -> float:
    """A pressure [Pa] to start the curve from: 1 bar, or 2 % of the lowest critical pressure."""
    return min(1e5, 0.02 * float(fluid.Pc.min()))
