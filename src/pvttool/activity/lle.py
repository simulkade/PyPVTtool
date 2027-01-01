"""Multicomponent liquid-liquid equilibrium flash and co-solvent solid solubility from activity models."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from pvttool.activity.unifac import UnifacError, UnifacParameters, _ln_gamma, _setup, unifac_parameters
from pvttool.classes.component import Component
from pvttool.flash._rachford_rice import rachford_rice_nr, xy_calc

#: A trial phase this far (in G / RT) below the feed's tangent plane makes the feed unstable.
_TPD_MIN = -1e-9
#: Mole fractions of the main component used for near-pure corner trial starts.
_CORNERS = (0.99, 0.9999)
#: Finite-difference step in ln n for the stability and split Newton Jacobians.
_H = 1e-5


@dataclass(frozen=True)
class ActivityLLEResult:
    """Result of :func:`activity_lle_flash`.

    Attributes
    ----------
    x1, x2 : np.ndarray, shape (n,)
        Equilibrium phase mole fractions (equal to the normalized feed if single-phase).
    beta : float
        Molar fraction of phase 2 in [0, 1] (0.0 if single-phase).
    split : bool
        True if the feed splits into two liquid phases.
    converged : bool
        True if the calculation converged cleanly (False if unstable and no split converged).
    gamma1, gamma2 : np.ndarray, shape (n,)
        Activity coefficients in phases 1 and 2 (evaluated at full length, so inactive
        trace components receive their infinite-dilution activity coefficients).
    """

    x1: np.ndarray
    x2: np.ndarray
    beta: float
    split: bool
    converged: bool
    gamma1: np.ndarray
    gamma2: np.ndarray


@dataclass(frozen=True)
class SolidSolubility:
    """Result of :func:`solid_solubility`.

    Attributes
    ----------
    x1 : float
        Solute mole fraction in the saturated liquid (or solvent-rich phase for LLE; NaN if miscible).
    liquid : np.ndarray, shape (1 + n_solvents,)
        Saturated liquid composition.
    state : str
        One of ``"sle"``, ``"slle"``, ``"lle"``, ``"miscible"``.
    lle : ActivityLLEResult or None
        Two-phase liquid-liquid equilibrium result when ``state`` is ``"slle"`` or ``"lle"``.
    """

    x1: float
    liquid: np.ndarray
    state: str
    lle: ActivityLLEResult | None


def _make_ln_gamma(
    T: float,
    components: Sequence,
    model: "str | UnifacParameters | Callable",
    bip=None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``ln_gamma(x)`` taking a normalized full-length mole-fraction vector ``x``."""
    T = float(T)
    if callable(model):
        def ln_gamma_callable(x: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                gamma = np.asarray(model(T, x, components, bip)[1], dtype=float)
                out = np.log(gamma)
            return out

        return ln_gamma_callable

    p = unifac_parameters(model)
    if all(isinstance(c, Mapping) for c in components):
        groups = components
    else:
        groups = []
        for c in components:
            g = (getattr(c, "unifac_groups", None) or {}).get(p.variant)
            if not g:
                name = getattr(c, "name", repr(c))
                raise UnifacError(
                    f"{p.variant}: component {name!r} has no groups for it "
                    f"(Component.unifac_groups[{p.variant!r}])"
                )
            groups.append(g)
    setup = _setup(groups, p)

    def ln_gamma_unifac(x: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return _ln_gamma(setup, T, x)

    return ln_gamma_unifac


def _jacobian(ln_gamma_act: Callable[[np.ndarray], np.ndarray], n: np.ndarray) -> np.ndarray:
    """Finite-difference Jacobian ``d ln_gamma_i / d ln n_j``."""
    k = len(n)
    J = np.zeros((k, k))
    if k <= 1:
        return J
    up, down = math.exp(_H), math.exp(-_H)
    for j in range(k):
        a, b = n.copy(), n.copy()
        a[j] *= up
        b[j] *= down
        J[:, j] = (ln_gamma_act(a / a.sum()) - ln_gamma_act(b / b.sum())) / (2.0 * _H)
    return J


def _run_trial(
    ln_gamma_act: Callable[[np.ndarray], np.ndarray],
    d: np.ndarray,
    ln_z: np.ndarray,
    ln_Y: np.ndarray,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float, bool]:
    """Michelsen tangent-plane distance minimization for an activity model."""
    conv_sq = max(tol * tol, 1e-20)
    triv_sq = 1e-8

    def residual(u: np.ndarray) -> np.ndarray:
        u_clip = np.clip(u, -700.0, 700.0)
        w = np.exp(u_clip)
        s = float(w.sum())
        if not (math.isfinite(s) and s > 0.0):
            return np.full_like(u, np.nan)
        return d - ln_gamma_act(w / s) - u

    def distance(u: np.ndarray, r: np.ndarray) -> float:
        w = np.exp(np.clip(u, -700.0, 700.0))
        return 1.0 - float(w @ (r + 1.0))

    r = residual(ln_Y)
    converged = False
    for j in range(max_iter):
        if not np.all(np.isfinite(r)):
            break
        r_sq = float(r @ r)
        trivial = float(np.sum((ln_Y - ln_z) ** 2)) <= triv_sq
        if r_sq <= conv_sq or trivial:
            converged = True
            break
        if j >= 10:
            root_y = np.exp(0.5 * np.clip(ln_Y, -600.0, 600.0))
            w = np.exp(np.clip(ln_Y, -700.0, 700.0))
            J = np.eye(len(ln_Y)) + _jacobian(ln_gamma_act, w / w.sum())
            H = J * np.outer(root_y, 1.0 / np.maximum(root_y, 1e-150))
            if np.all(np.isfinite(H)):
                val, vec = np.linalg.eigh(0.5 * (H + H.T))
                step = vec @ (vec.T @ (root_y * r) / np.maximum(np.abs(val), 1e-4))
                step = step / np.maximum(root_y, 1e-150)
                max_s = float(np.abs(step).max())
                if max_s > 0.0 and math.isfinite(max_s):
                    step *= min(1.0, 1.0 / max_s)
                    old_d = distance(ln_Y, r)
                    accepted = False
                    for _ in range(8):
                        cand = ln_Y + step
                        r_new = residual(cand)
                        if np.all(np.isfinite(r_new)) and (
                            distance(cand, r_new) < old_d or float(r_new @ r_new) < 0.25 * r_sq
                        ):
                            ln_Y, r = cand, r_new
                            accepted = True
                            break
                        step *= 0.3
                    if accepted:
                        continue
        ln_Y = ln_Y + np.clip(r, -10.0, 10.0)
        r = residual(ln_Y)

    if not np.all(np.isfinite(r)):
        return ln_Y, 0.0, False
    u_clip = np.clip(ln_Y, -700.0, 700.0)
    w = np.exp(u_clip)
    S = float(w.sum())
    if not (math.isfinite(S) and S > 0.0):
        return ln_Y, 0.0, False
    x_norm = w / S
    tpd = float(x_norm @ (-r)) - math.log(S)
    return ln_Y, tpd, converged


def _straddle(ln_K: np.ndarray) -> np.ndarray:
    if ln_K.max() > 0.0 > ln_K.min():
        return ln_K
    return ln_K - 0.5 * (ln_K.max() + ln_K.min())


def _split_activity(
    ln_gamma_act: Callable[[np.ndarray], np.ndarray],
    z: np.ndarray,
    ln_K0: np.ndarray,
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Two-phase liquid-liquid split solver in ``ln K`` using an activity model."""
    n = len(z)
    if n < 2 or np.ptp(ln_K0) == 0.0:
        return z, z, math.nan, math.inf, False

    def evaluate(u: np.ndarray, beta_guess: float):
        u = np.clip(_straddle(u), -650.0, 650.0)
        K = np.exp(u)
        beta, _ = rachford_rice_nr(z, K, beta_guess)
        x1, x2 = xy_calc(z, beta, K)
        x1 = x1 / x1.sum()
        x2 = x2 / x2.sum()
        lg1 = ln_gamma_act(x1)
        lg2 = ln_gamma_act(x2)
        r = lg1 - lg2 - u
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (1.0 - beta) * float(x1 @ (np.log(x1) + lg1)) + beta * float(x2 @ (np.log(x2) + lg2))
        err = float(np.abs(r).max()) if np.all(np.isfinite(r)) else math.inf
        trivial = bool(u @ u < 1e-8)
        return x1, x2, beta, u, err, g, trivial, r

    def downhill(new_beta, new_g, old_beta, old_g):
        return not (0.0 < old_beta < 1.0) or (0.0 < new_beta < 1.0 and new_g <= old_g + 1e-13)

    x1, x2, beta, u, err, g, trivial, r = evaluate(ln_K0, 0.5)
    r_old = None
    outside = 0
    for j in range(1, max_iter + 1):
        if not math.isfinite(err) or trivial:
            return x1, x2, beta, g, False
        if err < tol:
            inside = 0.0 < beta < 1.0 and not trivial and float(np.abs(x1 - x2).max()) > 1e-7
            return x1, x2, beta, g, inside
        outside = 0 if 0.0 < beta < 1.0 else outside + 1
        u_next = u + r
        if outside >= 5 or not (u_next.max() > 0.0 > u_next.min()):
            return x1, x2, beta, g, False
        if j >= 15 and err < 1.0 and 0.0 < beta < 1.0:
            K = np.exp(u)
            D = 1.0 + beta * (K - 1.0)
            denom = float(z @ ((K - 1.0) / D) ** 2)
            if denom > 0.0:
                dbeta = (z * K / D**2) / denom
                dx = -(np.diag(beta * K) + np.outer(K - 1.0, dbeta)) / D[:, None]
                Jx = _jacobian(ln_gamma_act, x1)
                Jy = _jacobian(ln_gamma_act, x2)
                eye = np.eye(n)
                try:
                    step = np.linalg.solve(eye - Jx @ dx + Jy @ (dx + eye), r)
                except np.linalg.LinAlgError:
                    step = None
                if step is not None and np.all(np.isfinite(step)) and np.abs(step).max() < 2.0:
                    cand = evaluate(u + step, beta)
                    if cand[4] < 0.5 * err and downhill(cand[2], cand[5], beta, g):
                        x1, x2, beta, u, err, g, trivial, r = cand
                        r_old = None
                        continue
        if j % 5 == 0 and r_old is not None and float(r_old @ r_old) > 0.0:
            lam = float((r @ r_old) / (r_old @ r_old))
            if 0.01 < lam < 0.99:
                cand = evaluate(u + r / (1.0 - lam), beta)
                if downhill(cand[2], cand[5], beta, g):
                    r_old = r
                    x1, x2, beta, u, err, g, trivial, r = cand
                    continue
        r_old = r
        x1, x2, beta, u, err, g, trivial, r = evaluate(u + r, beta)
    return x1, x2, beta, g, False


def activity_lle_flash(
    T: float,
    z: Sequence[float],
    components: Sequence,
    model: "str | UnifacParameters | Callable" = "UNIFAC",
    bip=None,
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> ActivityLLEResult:
    """Multicomponent liquid-liquid equilibrium flash from an activity model.

    Runs Michelsen's tangent-plane stability test from near-pure corner trial phases and, if
    unstable, solves the two-phase isoactivity split ``x1_i gamma1_i = x2_i gamma2_i`` with
    Rachford-Rice, dominant-eigenvalue acceleration and Gibbs-monotone Newton steps.

    Trace components with ``z[i] == 0`` are excluded from the equilibrium solver and returned
    with mole fraction 0, while ``gamma1[i]`` and ``gamma2[i]`` still report their infinite-dilution
    activity coefficients in each phase.

    Parameters
    ----------
    T : float
        Temperature [K].
    z : sequence of float, shape (n,)
        Overall feed mole fractions (normalized internally).
    components : sequence
        Component objects or UNIFAC subgroup dicts matching ``model``.
    model : str, UnifacParameters or callable
        UNIFAC variant/table, or an activity model ``(T, x, components, bip) -> (g_ert, gamma)``.
    bip : BIP, optional
        Binary interaction parameters passed to callable activity models.
    tol : float
        Convergence tolerance on ``max |ln(x1 * gamma1 / (x2 * gamma2))|``.
    max_iter : int
        Maximum number of iterations per trial / split solve.

    Returns
    -------
    ActivityLLEResult
    """
    T = float(T)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"activity_lle_flash: T must be positive and finite [K] (got {T!r})")
    z_arr = np.asarray(z, dtype=float)
    if z_arr.ndim != 1 or len(z_arr) != len(components):
        raise ValueError("activity_lle_flash: z must be a 1-D sequence matching components")
    if len(z_arr) < 2:
        raise ValueError("activity_lle_flash: at least 2 components are required")
    if not np.all(np.isfinite(z_arr) & (z_arr >= 0.0)) or float(z_arr.sum()) <= 0.0:
        raise ValueError("activity_lle_flash: z must be non-negative, finite, and have positive sum")
    z_norm = z_arr / float(z_arr.sum())

    ln_gamma_full = _make_ln_gamma(T, components, model, bip)
    active = z_norm > 0.0
    n_act = int(np.count_nonzero(active))
    if n_act < 2:
        g = np.exp(ln_gamma_full(z_norm))
        return ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, True, g, g.copy())

    z_act = z_norm[active]
    ln_z = np.log(z_act)

    def full(vec: np.ndarray) -> np.ndarray:
        out = np.zeros(len(z_norm))
        out[active] = vec
        return out

    def ln_gamma_act(w: np.ndarray) -> np.ndarray:
        return ln_gamma_full(full(w))[active]

    lg_feed = ln_gamma_act(z_act)
    if not np.all(np.isfinite(lg_feed)):
        g = np.exp(ln_gamma_full(z_norm))
        warnings.warn(
            f"activity_lle_flash: non-finite ln(gamma) at feed composition (T={T:.6g} K)",
            RuntimeWarning,
            stacklevel=2,
        )
        return ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, False, g, g.copy())

    d = ln_z + lg_feed
    g_feed = float(z_act @ d)

    trials: list[tuple[np.ndarray, float, bool]] = []
    for corner in _CORNERS:
        for i in range(n_act):
            w = z_act * (1.0 - corner) / max(1.0 - float(z_act[i]), 1e-300)
            w[i] = corner
            ln_Y0 = np.log(w / w.sum())
            trials.append(_run_trial(ln_gamma_act, d, ln_z, ln_Y0, max_iter, tol))

    trials.sort(key=lambda t: t[1])
    unstable = [t for t in trials if t[1] < _TPD_MIN]
    inconclusive = any(not t[2] for t in trials)

    best = None
    for a in unstable:
        starts = [ln_z] + [t[0] for t in trials if t is not a]
        for ln_Y in starts:
            res = _split_activity(ln_gamma_act, z_act, a[0] - ln_Y, tol, max_iter)
            x1_a, x2_a, beta, g_split, ok = res
            if ok and g_split < g_feed + 1e-10:
                if best is None or g_split < best[3] - 1e-10:
                    best = res

    if best is None:
        if unstable or inconclusive:
            why = ("the feed is unstable, but no split converged"
                   if unstable else "the stability test was inconclusive")
            warnings.warn(f"activity_lle_flash: {why} at T={T:.6g} K", RuntimeWarning, stacklevel=2)
            conv = False
        else:
            conv = True
        g = np.exp(ln_gamma_full(z_norm))
        return ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, conv, g, g.copy())

    x1_a, x2_a, beta, _, _ = best
    x1 = full(x1_a / x1_a.sum())
    x2 = full(x2_a / x2_a.sum())

    # Canonical deterministic phase ordering.
    diff = np.abs(x1 - x2)
    idx = int(np.flatnonzero(diff > 1e-9)[0]) if np.any(diff > 1e-9) else 0
    if x1[idx] < x2[idx]:
        x1, x2, beta = x2, x1, 1.0 - beta

    gamma1 = np.exp(ln_gamma_full(x1))
    gamma2 = np.exp(ln_gamma_full(x2))
    return ActivityLLEResult(x1, x2, float(beta), True, True, gamma1, gamma2)


def solid_solubility(
    T: float,
    solute,
    solvents,
    x_solvent: Sequence[float] | None = None,
    *,
    ln_f: float | None = None,
    dCp: float = 0.0,
    model: "str | UnifacParameters | Callable" = "UNIFAC",
    bip=None,
    tol: float = 1e-10,
) -> SolidSolubility:
    """Solubility of a solid (or liquid when ``ln_f = 0``) solute in a pure or mixed solvent.

    Solves ``ln(x1) + ln(gamma1(x)) = ln_f`` in log-space along the solvent ratio
    ``x_solvent``, then checks the resulting liquid with :func:`activity_lle_flash` for
    liquid-liquid phase splitting (``state = "slle"``).

    Parameters
    ----------
    T : float
        Temperature [K].
    solute : Component or mapping
        Solute component (or UNIFAC subgroup dict).
    solvents : Component, mapping, or sequence thereof
        A single solvent or a sequence of co-solvents.
    x_solvent : sequence of float, optional
        Solvent composition (normalized; default ``[1.0]`` for a single solvent).
    ln_f : float, optional
        ``ln(f_S / f_L)`` of the solute at ``T`` (<= 0).  If omitted and ``solute`` is a
        :class:`~pvttool.Component` with finite ``Tm`` and ``dH_fus``, computed via
        :meth:`Component.solid_fugacity_ratio`.
    dCp : float, optional
        Constant ``Cp_L - Cp_S`` [J/(mol K)] passed to ``solid_fugacity_ratio``.
    model : str, UnifacParameters or callable
        Activity model (passed to :func:`activity_lle_flash`).
    bip : BIP, optional
        Binary interaction parameters for callable activity models.
    tol : float
        Tolerance for the solubility and LLE solvers.

    Returns
    -------
    SolidSolubility
    """
    T = float(T)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"solid_solubility: T must be positive and finite [K] (got {T!r})")

    if isinstance(solvents, (Mapping, Component)) or not isinstance(solvents, Sequence):
        solv_list = [solvents]
    else:
        solv_list = list(solvents)
    if not solv_list:
        raise ValueError("solid_solubility: at least one solvent is required")

    if x_solvent is None:
        if len(solv_list) != 1:
            raise ValueError("solid_solubility: provide x_solvent for a mixed solvent")
        s = np.array([1.0])
    else:
        s = np.asarray(x_solvent, dtype=float)
        if s.ndim != 1 or len(s) != len(solv_list):
            raise ValueError("solid_solubility: x_solvent must match the number of solvents")
        if not np.all(np.isfinite(s) & (s >= 0.0)) or float(s.sum()) <= 0.0:
            raise ValueError("solid_solubility: x_solvent must be non-negative and have positive sum")
        s = s / float(s.sum())

    if ln_f is None:
        if isinstance(solute, Component) and math.isfinite(solute.Tm) and math.isfinite(solute.dH_fus):
            ln_f = solute.solid_fugacity_ratio(T, dCp=dCp)
        else:
            raise ValueError(
                "solid_solubility: provide ln_f (or a Component with finite Tm and dH_fus)"
            )
    ln_f = float(ln_f)
    if not (math.isfinite(ln_f) and ln_f <= 0.0):
        raise ValueError(f"solid_solubility: ln_f = {ln_f} must be finite and <= 0")

    comps = [solute, *solv_list]
    ln_gamma_full = _make_ln_gamma(T, comps, model, bip)

    if ln_f == 0.0:
        x_eq = np.concatenate([[0.5], 0.5 * s])
        lle = activity_lle_flash(T, x_eq, comps, model, bip, tol=tol)
        if lle.split:
            lean = lle.x1 if lle.x1[0] <= lle.x2[0] else lle.x2
            return SolidSolubility(x1=float(lean[0]), liquid=lean, state="lle", lle=lle)
        return SolidSolubility(x1=math.nan, liquid=x_eq, state="miscible", lle=None)

    def f(v: float) -> float:
        x1 = math.exp(v)
        x = np.concatenate([[x1], (1.0 - x1) * s])
        return float(v + ln_gamma_full(x)[0] - ln_f)

    x_max = 1.0 - 1e-15
    hi = math.log(x_max)
    if f(hi) <= 0.0:
        x1 = x_max
    else:
        lg_inf = float(ln_gamma_full(np.concatenate([[0.0], s]))[0])
        step = 1.0
        lo = min(hi, ln_f - lg_inf) - step
        while f(lo) > 0.0:
            step *= 2.0
            lo -= step
        x1 = math.exp(brentq(f, lo, hi, xtol=min(tol, 1e-12)))

    x = np.concatenate([[x1], (1.0 - x1) * s])
    lle = activity_lle_flash(T, x, comps, model, bip, tol=tol)
    if lle.split:
        return SolidSolubility(x1=x1, liquid=x, state="slle", lle=lle)
    return SolidSolubility(x1=x1, liquid=x, state="sle", lle=None)
