"""Multicomponent liquid-liquid equilibrium flash and co-solvent solid solubility from activity models."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from pvttool.activity.solubility import binary_solubility
from pvttool.activity.unifac import UnifacParameters, _ln_gamma, _setup, component_groups
from pvttool.classes.component import Component
from pvttool.flash._rachford_rice import rachford_rice_nr, xy_calc

#: A trial phase this far (in G / RT) below the feed's tangent plane makes the feed unstable.
_TPD_MIN = -1e-9
#: Mole fractions of the main component used for near-pure corner trial starts.
_CORNERS = (0.99, 0.9999)
#: Finite-difference step in ln n for the stability and split Newton Jacobians.
_H = 1e-5
#: The solute's mole fractions at which a mixed solvent's liquid is tested on the way to saturation.
_LINE = np.concatenate([np.logspace(-6, -1, 16)[:-1], np.linspace(0.1, 0.9, 41)[:-1],
                        1.0 - np.logspace(-1, -12, 12)])


@dataclass(frozen=True, eq=False)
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
        True if the calculation converged, to a state that is stable against a further liquid.  False
        with ``split`` if the two phases are in equilibrium, but a third liquid would form; False
        without it if the feed is unstable and no split converged.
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


@dataclass(frozen=True, eq=False)
class SolidSolubility:
    """Result of :func:`solid_solubility`.

    Attributes
    ----------
    x1 : float
        Solute mole fraction of ``liquid`` (NaN if ``"miscible"`` or ``"fail"``).
    liquid : np.ndarray, shape (1 + n_solvents,)
        Composition of the saturated liquid, solute first; for ``"slle"`` the two liquids together.
    state : str
        What limits the solubility:

        * ``"sle"``: the solid;
        * ``"lle"``: a second, solute-rich liquid, which appears before the solid does;
        * ``"slle"``: the solid, in a mixed solvent that is itself two liquids;
        * ``"miscible"``: nothing, a liquid solute mixes in all proportions;
        * ``"fail"``: no solution was found (a ``RuntimeWarning`` gives the reason).
    lle : ActivityLLEResult or None
        The two liquids.  For ``"lle"``, ``x1`` is ``liquid`` and ``x2`` the second liquid at the point
        where it appears (``beta = 0``).
    """

    x1: float
    liquid: np.ndarray
    state: str
    lle: ActivityLLEResult | None = None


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

    setup = _setup(component_groups(components, model), model)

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


def _stability_trials(
    ln_gamma_act: Callable[[np.ndarray], np.ndarray],
    z: np.ndarray,
    max_iter: int,
    tol: float,
    x: np.ndarray | None = None,
    starts: Sequence[np.ndarray] = (),
) -> list[tuple[np.ndarray, float, bool]]:
    """:func:`_run_trial` of the liquid ``x`` (default ``z``; all fractions > 0) from each near-pure
    corner of the feed ``z`` and from the ``ln Y`` in ``starts``, the lowest tangent-plane distance first."""
    ln_z = np.log(z if x is None else x)
    d = ln_z + ln_gamma_act(z if x is None else x)
    trials = [_run_trial(ln_gamma_act, d, ln_z, u, max_iter, tol) for u in starts]
    for corner in _CORNERS:
        for i in range(len(z)):
            w = z * (1.0 - corner) / max(1.0 - float(z[i]), 1e-300)
            w[i] = corner
            trials.append(_run_trial(ln_gamma_act, d, ln_z, np.log(w / w.sum()), max_iter, tol))
    return sorted(trials, key=lambda t: t[1])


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
    Rachford-Rice, dominant-eigenvalue acceleration and Gibbs-monotone Newton steps.  The two phases
    are then tested for stability in the same way.  Three liquids are not solved for: where a third
    would form, the result is the best two-phase split found, with ``converged = False``.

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

    Warns
    -----
    RuntimeWarning
        If the result is not converged: a third liquid would form, the feed is unstable but no split
        converged, or a stability test was inconclusive.
    """
    result, why = _lle_flash(T, z, components, model, bip, tol, max_iter)
    if why:
        warnings.warn(f"activity_lle_flash: {why} at T={float(T):.6g} K", RuntimeWarning, stacklevel=2)
    return result


def _lle_flash(T, z, components, model, bip, tol: float = 1e-10,
               max_iter: int = 200) -> tuple[ActivityLLEResult, str]:
    """:func:`activity_lle_flash`, and why the result is not converged (``""`` if it is)."""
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
        return ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, True, g, g.copy()), ""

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
        return (ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, False, g, g.copy()),
                "non-finite ln(gamma) at feed composition")

    g_feed = float(z_act @ (ln_z + lg_feed))

    trials = _stability_trials(ln_gamma_act, z_act, max_iter, tol)
    inconclusive = any(not t[2] for t in trials)
    found: list[np.ndarray] = []                    # the distinct trial phases, the feed among them
    for ln_Y, _, _ in [(ln_z, 0.0, True), *trials]:
        if all(np.abs(np.exp(ln_Y) - np.exp(u)).max() > 1e-6 for u in found):
            found.append(ln_Y)
    unstable = [t[0] for t in trials if t[1] < _TPD_MIN and any(t[0] is u for u in found)]

    best = None
    for a in unstable:
        for ln_Y in found:
            if ln_Y is a:
                continue
            res = _split_activity(ln_gamma_act, z_act, a - ln_Y, tol, max_iter)
            if res[4] and res[3] < g_feed + 1e-10 and (best is None or res[3] < best[3] - 1e-10):
                best = res

    if best is None:
        why = ("the feed is unstable, but no split converged" if unstable
               else "the stability test was inconclusive" if inconclusive else "")
        g = np.exp(ln_gamma_full(z_norm))
        return ActivityLLEResult(z_norm.copy(), z_norm.copy(), 0.0, False, not why, g, g.copy()), why

    x1_a, x2_a, beta, _, _ = best
    x1 = full(x1_a / x1_a.sum())
    x2 = full(x2_a / x2_a.sum())

    # Would a third liquid form?  The two are off each other's tangent plane by up to tol.
    trials = _stability_trials(ln_gamma_act, z_act, max_iter, tol, np.maximum(x1[active], 1e-300), found)
    why = ("the two liquids are unstable against a third, and only two are solved for"
           if trials[0][1] < min(_TPD_MIN, -2.0 * tol)
           else "the stability test of the two liquids was inconclusive" if any(not t[2] for t in trials) else "")

    # Canonical deterministic phase ordering.
    diff = np.abs(x1 - x2)
    idx = int(np.flatnonzero(diff > 1e-9)[0]) if np.any(diff > 1e-9) else 0
    if x1[idx] < x2[idx]:
        x1, x2, beta = x2, x1, 1.0 - beta

    gamma1 = np.exp(ln_gamma_full(x1))
    gamma2 = np.exp(ln_gamma_full(x2))
    return ActivityLLEResult(x1, x2, float(beta), True, not why, gamma1, gamma2), why


def _ln_fugacity_ratio(solute, T: float, dCp, caller: str) -> float:
    """``ln(f_S / f_L)`` of the solute from its melting data; an error where they do not give it."""
    if isinstance(solute, Component):
        ln_f = solute.solid_fugacity_ratio(T, dCp=dCp)
        if math.isfinite(ln_f):  # 0 above Tm, where dH_fus is not needed
            return ln_f
    raise ValueError(
        f"{caller}: provide ln_f (0 for a liquid), or a Component with finite Tm and dH_fus"
    )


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

    The solute is added to the solvent, at the fixed solvent ratio ``x_solvent``, until a second phase
    appears: the solid, where ``ln(x1) + ln(gamma1(x)) = ln_f``, or a second liquid.  That first
    composition is the solubility.  The same equation can have further solutions at higher ``x1``,
    in unstable liquids or in a solute-rich one; they are not returned.

    One solvent is solved by :func:`binary_solubility`.  Solvents that do not mix with each other in
    the ratio ``x_solvent`` are two liquids from the start: the result is then the overall
    composition at which both are saturated with the solid (``"slle"``), and a liquid solute has none.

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
    dCp : float or {"entropy"}, optional
        Constant ``Cp_L - Cp_S`` [J/(mol K)] or ``"entropy"`` passed to ``solid_fugacity_ratio``.
    model : str, UnifacParameters or callable
        Activity model (passed to :func:`activity_lle_flash`).
    bip : BIP, optional
        Binary interaction parameters for callable activity models.
    tol : float
        Tolerance for the stability and LLE solvers of a mixed solvent.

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
        ln_f = _ln_fugacity_ratio(solute, T, dCp, "solid_solubility")
    ln_f = float(ln_f)
    if not (math.isfinite(ln_f) and ln_f <= 0.0):
        raise ValueError(f"solid_solubility: ln_f = {ln_f} must be finite and <= 0")

    comps = [solute, *solv_list]
    try:
        if len(solv_list) == 1:
            return _in_one_solvent(T, comps, ln_f, model, bip)
        return _in_mixed_solvent(T, comps, s, ln_f, model, bip, tol)
    except _NotSolved as exc:
        warnings.warn(f"solid_solubility: {exc} at T={T:.6g} K", RuntimeWarning, stacklevel=2)
        return SolidSolubility(math.nan, np.full(len(comps), math.nan), "fail")


class _NotSolved(Exception):
    """Why :func:`solid_solubility` has no result."""


def _cloud_point(ln_gamma, liquid: np.ndarray, second: np.ndarray) -> SolidSolubility:
    """The result where ``second`` appears in ``liquid`` before the solid does."""
    lle = ActivityLLEResult(liquid, second, 0.0, True, True,
                            np.exp(ln_gamma(liquid)), np.exp(ln_gamma(second)))
    return SolidSolubility(float(liquid[0]), liquid, "lle", lle)


def _in_one_solvent(T: float, comps: list, ln_f: float, model, bip) -> SolidSolubility:
    r = binary_solubility(T, *comps, model, ln_f, bip)
    if r.state == "fail":
        raise _NotSolved("binary_solubility found no solution")
    liquid = np.array([r.x1, 1.0 - r.x1])
    if r.state == "lle":
        return _cloud_point(_make_ln_gamma(T, comps, model, bip), liquid,
                            np.array([r.x1_rich, 1.0 - r.x1_rich]))
    return SolidSolubility(r.x1, liquid, r.state)


def _in_mixed_solvent(T: float, comps: list, s: np.ndarray, ln_f: float, model, bip,
                      tol: float) -> SolidSolubility:
    ln_gamma_full = _make_ln_gamma(T, comps, model, bip)

    def full(w: np.ndarray, where: np.ndarray) -> np.ndarray:
        out = np.zeros(len(comps))
        out[where] = w
        return out

    def line(v: float) -> np.ndarray:               # the liquid with x1 = exp(v)
        return np.concatenate([[math.exp(v)], -math.expm1(v) * s])

    def excess(v: float) -> float:                  # ln of the solute's activity, less the solid's
        return float(v + ln_gamma_full(line(v))[0] - ln_f)

    def second_liquid(x: np.ndarray) -> np.ndarray | None:
        """The liquid that forms most readily from ``x``; None if ``x`` is stable."""
        where = x > 0.0
        ln_Y, tpd, _ = _stability_trials(lambda w: ln_gamma_full(full(w, where))[where],
                                         x[where], 200, tol)[0]
        if tpd >= _TPD_MIN:
            return None
        w = np.exp(ln_Y - ln_Y.max())
        return full(w / w.sum(), where)

    solvent = np.concatenate([[0.0], s])
    ln_gamma_inf = float(ln_gamma_full(solvent)[0])
    if not math.isfinite(ln_gamma_inf):
        raise _NotSolved("the activity model gives no finite value in the solvent")
    lo = min(ln_f - ln_gamma_inf, math.log(_LINE[0])) - 1.0
    while ln_f < 0.0 and excess(lo) > 0.0:
        lo -= 1.0

    if second_liquid(solvent) is not None:
        if ln_f > -1e-9:                            # a liquid, or a solid at its melting point
            raise _NotSolved("the solvents do not mix, and a liquid solute has no solubility in two "
                             "liquids (use activity_lle_flash)")
        return _in_two_liquids(T, comps, line, lo, ln_f, model, bip, tol)

    # Add solute until the liquid is unstable, or its activity reaches the solid's.
    a, second = lo, None
    for b in [*np.arange(lo, math.log(_LINE[0]), 2.0)[1:], *np.log(_LINE)]:
        over = excess(b)
        if not math.isfinite(over):
            raise _NotSolved("the activity model gives no finite value")
        second = second_liquid(line(b))
        if second is not None or (over >= 0.0 and ln_f < 0.0):
            break
        a = b
    unstable = second is not None
    while unstable and b - a > 1e-10:               # bisect for the point where it appears
        m = 0.5 * (a + b)
        w = second_liquid(line(m))
        if w is None:
            a = m
        else:
            b, second = m, w
    if unstable:
        b = a                                       # the last stable liquid

    if ln_f < 0.0 and excess(b) >= 0.0:
        v = brentq(excess, lo, b, xtol=1e-14)
        return SolidSolubility(math.exp(v), line(v), "sle")
    if unstable:
        return _cloud_point(ln_gamma_full, line(b), second)
    if ln_f == 0.0:
        return SolidSolubility(math.nan, np.full(len(comps), math.nan), "miscible")
    return SolidSolubility(math.exp(b), line(b), "sle")       # the solid is at its melting point


def _in_two_liquids(T: float, comps: list, line, lo: float, ln_f: float, model, bip,
                    tol: float) -> SolidSolubility:
    """Solvents that do not mix: the overall composition on ``line`` at which the liquids in
    equilibrium are saturated with the solid.  The solute's activity rises with its amount."""
    def flash(v: float) -> ActivityLLEResult:
        r, why = _lle_flash(T, line(v), comps, model, bip, tol)
        if why and not r.split:                     # a third liquid matters only at the solution
            raise _NotSolved(why)
        return r

    def excess(v: float) -> float:
        r = flash(v)
        x0, g0 = (r.x2[0], r.gamma2[0]) if r.split and r.x2[0] > r.x1[0] else (r.x1[0], r.gamma1[0])
        return math.log(x0 * g0) - ln_f

    while excess(lo) > 0.0:
        lo -= 1.0
    v = brentq(excess, lo, -1e-12, xtol=1e-10)
    r = flash(v)
    if not r.converged:
        raise _NotSolved("more than two liquids form")
    if r.split:
        return SolidSolubility(math.exp(v), line(v), "slle", r)
    return SolidSolubility(math.exp(v), line(v), "sle")
