"""Three-phase vapor-liquid-liquid equilibrium (VLLE) flash calculations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash._fluid import LIQUID, VAPOR, Fluid
from pvttool.flash._split import Split, split
from pvttool.flash.stability import TPD_MIN, corners, feed_potential, lle_trials, run_trial, vle_trials

#: Phase flags for the three fixed slots in ``_split3``: (liquid 1, liquid 2, vapor).
_PHASES3 = (LIQUID, LIQUID, VAPOR)
#: Extra tighter near-pure corner fraction for detecting very insoluble liquid phases (e.g. water).
_TIGHT_CORNER = 0.9999


@dataclass(frozen=True)
class VLLEResult:
    """Result of :func:`vlle_flash`.

    Attributes
    ----------
    vapor : np.ndarray or None
        Full-length vapor mole fractions, or ``None`` if ``beta_v == 0.0``.
    liquid1 : np.ndarray or None
        Full-length liquid phase 1 mole fractions, or ``None`` if ``beta_l1 == 0.0``.
    liquid2 : np.ndarray or None
        Full-length liquid phase 2 mole fractions (when two liquids coexist, the one richer in the
        more volatile components by Wilson's K-values), or ``None`` if ``beta_l2 == 0.0``.
    beta_v, beta_l1, beta_l2 : float
        Molar phase fractions in ``[0, 1]``, summing to ``1.0``.
    n_phases : int
        Number of equilibrium phases present (1, 2, or 3).
    state : str
        One of ``"V"``, ``"L"``, ``"VL"``, ``"LL"``, or ``"VLL"``.
    converged : bool
        True if the calculation converged cleanly.
    gibbs : float
        Dimensionless Gibbs energy ``G / RT`` of the equilibrium state over the active components.
    """

    vapor: np.ndarray | None
    liquid1: np.ndarray | None
    liquid2: np.ndarray | None
    beta_v: float
    beta_l1: float
    beta_l2: float
    n_phases: int
    state: str
    converged: bool
    gibbs: float


def _is_vapor_phase(fluid: Fluid, x: np.ndarray, phase_flag: int, Z: float,
                    z_liq: float, z_vap: float) -> bool:
    """Determine whether a phase with composition ``x`` is vapor-like.

    When the EOS has two distinct compressibility roots, the requested root determines the phase.
    When there is only a single root (e.g. supercritical methane-rich vapor), classify by volume
    relative to the pseudo-critical volume via ``fluid.is_liquid``."""
    if not np.isfinite(Z):
        return phase_flag == VAPOR
    if np.isfinite(z_liq) and np.isfinite(z_vap) and z_liq < z_vap:
        return phase_flag == VAPOR
    return not fluid.is_liquid(x, Z, fluid.T, fluid.P)


def _solve_rr3(z: np.ndarray, u: np.ndarray,
               beta_init: np.ndarray | None = None,
               max_iter: int = 80,
               tol: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """Minimize Michelsen's strictly convex dual ``Q(beta) = -sum_i z_i ln(sum_k beta_k exp(u_ik))``
    on the 2D simplex ``{beta >= 0, sum(beta) = 1}`` in log space.

    Parameters
    ----------
    z : np.ndarray, shape (n,)
        Normalized positive feed mole fractions.
    u : np.ndarray, shape (n, 3)
        Log equilibrium factor matrix (e.g. ``-ln phi_k`` or ``ln K_k``).
    beta_init : np.ndarray, shape (3,), optional
        Initial phase fractions.

    Returns
    -------
    beta : np.ndarray, shape (3,)
        Optimal phase fractions summing to ``1.0``.
    x : np.ndarray, shape (n, 3)
        Phase mole fractions (for inactive phases, the equilibrium trial ratios ``z_i exp(u_ik) / E_i``).
    """
    z = np.asarray(z, dtype=float)
    u = np.asarray(u, dtype=float)
    ln_z = np.log(z)
    m_all = u.max(axis=1)
    # Shift u by row maximum so exp(u - m_all) is in (0, 1] and never overflows
    w_all = np.exp(u - m_all[:, None])

    def _eval(b: np.ndarray) -> tuple[float, np.ndarray]:
        E = w_all @ b
        E = np.maximum(E, 1e-300)
        Q = -float(z @ (m_all + np.log(E)))
        return Q, E

    def _trial_sums(b: np.ndarray) -> np.ndarray:
        _, E = _eval(b)
        log_E = m_all + np.log(E)
        log_x = ln_z[:, None] + u - log_E[:, None]
        with np.errstate(over="ignore"):
            x_exp = np.exp(np.minimum(log_x, 500.0))
        return x_exp.sum(axis=0)

    if beta_init is not None and np.all(np.isfinite(beta_init)) and np.sum(beta_init) > 0.0:
        beta = np.maximum(np.asarray(beta_init, dtype=float), 0.0)
        beta = beta / beta.sum()
    else:
        beta = np.full(3, 1.0 / 3.0)

    active = [k for k in range(3) if beta[k] > 0.0]
    if not active:
        beta = np.full(3, 1.0 / 3.0)
        active = [0, 1, 2]

    for _ in range(max_iter):
        # Inner minimization on the current active face
        for _ in range(30):
            if len(active) == 1:
                beta = np.zeros(3)
                beta[active[0]] = 1.0
                break
            Q0, E = _eval(beta)
            # Ratios r_ik = w_ik / E_i
            r = w_all[:, active] / E[:, None]
            if len(active) == 2:
                i0, i1 = active
                diff = r[:, 0] - r[:, 1]
                g = -float(z @ diff)
                h = float(z @ (diff * diff))
                if abs(g) <= tol or h <= 0.0:
                    break
                step = -g / h
                if step < -beta[i0]:
                    alpha = -beta[i0] / step
                    if alpha < 1e-12:
                        beta[i0] = 0.0
                        beta[i1] = 1.0
                        active = [i1]
                        break
                    step = -beta[i0]
                    hit = i0
                elif step > beta[i1]:
                    alpha = beta[i1] / step
                    if alpha < 1e-12:
                        beta[i1] = 0.0
                        beta[i0] = 1.0
                        active = [i0]
                        break
                    step = beta[i1]
                    hit = i1
                else:
                    hit = None
                # Backtracking line search on Q
                accepted = False
                for _ in range(25):
                    bn = beta.copy()
                    bn[i0] = max(0.0, beta[i0] + step)
                    bn[i1] = max(0.0, beta[i1] - step)
                    s_bn = bn.sum()
                    if s_bn <= 0.0:
                        step *= 0.5
                        continue
                    bn /= s_bn
                    Qn, _ = _eval(bn)
                    if Qn <= Q0 + 1e-14 * (1.0 + abs(Q0)):
                        beta = bn
                        accepted = True
                        break
                    step *= 0.5
                    hit = None
                if not accepted:
                    break
                if hit is not None and beta[hit] <= 1e-15:
                    beta[hit] = 0.0
                    other = i1 if hit == i0 else i0
                    beta[other] = 1.0
                    active = [other]
                    break
                if abs(step) <= tol:
                    break
            else:
                # 3 active phases: independent variables (beta[0], beta[1]), beta[2] = 1 - b0 - b1
                d0 = r[:, 0] - r[:, 2]
                d1 = r[:, 1] - r[:, 2]
                g = np.array([-float(z @ d0), -float(z @ d1)])
                if float(np.abs(g).max()) <= tol:
                    break
                H = np.array([
                    [float(z @ (d0 * d0)), float(z @ (d0 * d1))],
                    [float(z @ (d0 * d1)), float(z @ (d1 * d1))],
                ])
                # Regularize slightly if nearly singular (coincident phases)
                diag_scale = max(float(np.abs(np.diag(H)).max()), 1.0)
                H_reg = H + (1e-14 * diag_scale) * np.eye(2)
                try:
                    p = -np.linalg.solve(H_reg, g)
                except np.linalg.LinAlgError:
                    p = -g / diag_scale
                if not np.all(np.isfinite(p)):
                    break
                dp = np.array([p[0], p[1], -(p[0] + p[1])])
                # Max feasible step alpha_max in (0, 1] hitting a simplex boundary
                alpha_max = 1.0
                hit = None
                for k in range(3):
                    if dp[k] < 0.0:
                        ak = -beta[k] / dp[k]
                        if ak < alpha_max:
                            alpha_max = ak
                            hit = k
                alpha = alpha_max
                accepted = False
                for _ in range(30):
                    bn = beta + alpha * dp
                    bn = np.maximum(bn, 0.0)
                    s_bn = bn.sum()
                    if s_bn <= 0.0:
                        alpha *= 0.5
                        continue
                    bn /= s_bn
                    Qn, _ = _eval(bn)
                    if Qn <= Q0 + 1e-14 * (1.0 + abs(Q0)):
                        beta = bn
                        accepted = True
                        break
                    alpha *= 0.5
                    hit = None
                if not accepted:
                    break
                if hit is not None and alpha == alpha_max and beta[hit] <= 1e-15:
                    beta[hit] = 0.0
                    beta /= beta.sum()
                    active = [k for k in range(3) if k != hit]
                    continue
                if alpha * float(np.abs(dp).max()) <= tol:
                    break

        # Check KKT optimality for inactive phases
        sums = _trial_sums(beta)
        inactive = [k for k in range(3) if k not in active]
        if not inactive:
            break
        best_inact = max(inactive, key=lambda k: sums[k])
        if sums[best_inact] <= 1.0 + 1e-13:
            break
        active.append(best_inact)
        active.sort()
        # Small positive perturbation strictly along the entering direction
        beta[best_inact] = 1e-8
        beta /= beta.sum()

    # Final exact log-space compositions
    _, E = _eval(beta)
    log_E = m_all + np.log(E)
    log_x = ln_z[:, None] + u - log_E[:, None]
    with np.errstate(over="ignore"):
        x = np.exp(np.minimum(log_x, 500.0))
    return beta, x


def _extra_corners(fluid: Fluid, frac: float = _TIGHT_CORNER) -> list[np.ndarray]:
    """``ln Y`` of very tight near-pure trial phases (useful for water / very immiscible liquids)."""
    out = []
    for i in range(fluid.n):
        w = fluid.z * (1.0 - frac) / max(1.0 - fluid.z[i], 1e-300)
        w[i] = frac
        out.append(np.log(w / w.sum()))
    return out


def _eval_phase(fluid: Fluid, x: np.ndarray, phase_flag: int) -> tuple[np.ndarray, float, float, float]:
    """Evaluate ``(ln_phi, Z, z_liq, z_vap)`` at normalized composition ``x``."""
    x_norm = np.maximum(x, 1e-300)
    x_norm = x_norm / x_norm.sum()
    ln_phi, z_liq, z_vap = fluid._call(x_norm, phase_flag, fluid.T, fluid.P)
    Z = z_liq if phase_flag == LIQUID else z_vap
    return ln_phi, Z, z_liq, z_vap


def _modified_newton_step3(fluid: Fluid, x: np.ndarray, beta: np.ndarray,
                           ln_phi: np.ndarray, g_cur: float,
                           ref: int) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Scaled modified-Newton Gibbs-energy minimization step for 3 active phases."""
    n = fluid.n
    others = [k for k in range(3) if k != ref]
    ka, kb = others

    n_mat = x * beta[None, :]
    if np.any(n_mat <= 0.0) or not np.all(np.isfinite(n_mat)):
        return None

    mu = np.log(np.maximum(x, 1e-300)) + ln_phi
    grad = np.concatenate([mu[:, ka] - mu[:, ref], mu[:, kb] - mu[:, ref]])

    # Phase Hessian blocks A^(k)_ij = (1/beta_k) * (delta_ij / x_ik - 1 + J^(k)_ij / x_jk)
    A = []
    for k in range(3):
        Jk = fluid.derivatives(x[:, k], _PHASES3[k])[0]
        if Jk is None or not np.all(np.isfinite(Jk)):
            return None
        xk = np.maximum(x[:, k], 1e-300)
        Ak = (np.diag(1.0 / xk) - 1.0 + Jk / xk[None, :]) / beta[k]
        Ak = 0.5 * (Ak + Ak.T)
        A.append(Ak)

    H = np.block([
        [A[ka] + A[ref], A[ref]],
        [A[ref], A[kb] + A[ref]],
    ])
    if not np.all(np.isfinite(H)):
        return None

    # Diagonal scaling keeps SHS well-conditioned even when x_ik ~ 1e-15
    nr = n_mat[:, ref]
    sa = np.sqrt(n_mat[:, ka] * nr / (n_mat[:, ka] + nr))
    sb = np.sqrt(n_mat[:, kb] * nr / (n_mat[:, kb] + nr))
    s = np.concatenate([sa, sb])
    if np.any(s <= 0.0) or not np.all(np.isfinite(s)):
        return None

    H_s = 0.5 * (H * np.outer(s, s) + (H * np.outer(s, s)).T)
    try:
        vals, vecs = np.linalg.eigh(H_s)
    except np.linalg.LinAlgError:
        return None
    step_s = -vecs @ ((vecs.T @ (s * grad)) / np.maximum(np.abs(vals), 1e-4))
    dn = s * step_s
    if not np.all(np.isfinite(dn)):
        return None

    dn_a, dn_b = dn[:n], dn[n:]
    dn_r = -(dn_a + dn_b)

    # Limit step so no mole number drops below 5% of its current value
    alpha = 1.0
    for dnk, nk in ((dn_a, n_mat[:, ka]), (dn_b, n_mat[:, kb]), (dn_r, n_mat[:, ref])):
        neg = dnk < 0.0
        if np.any(neg):
            a_lim = float(np.min(-0.95 * nk[neg] / dnk[neg]))
            alpha = min(alpha, a_lim)
    if alpha <= 0.0:
        return None

    for _ in range(10):
        n_new = n_mat.copy()
        n_new[:, ka] = n_mat[:, ka] + alpha * dn_a
        n_new[:, kb] = n_mat[:, kb] + alpha * dn_b
        n_new[:, ref] = fluid.z - n_new[:, ka] - n_new[:, kb]
        if np.any(n_new <= 0.0):
            alpha *= 0.5
            continue
        b_new = n_new.sum(axis=0)
        if np.any(b_new <= 0.0):
            alpha *= 0.5
            continue
        x_new = n_new / b_new[None, :]
        g_new = 0.0
        ok = True
        for k in range(3):
            lp_k, _, _, _ = _eval_phase(fluid, x_new[:, k], _PHASES3[k])
            if not np.all(np.isfinite(lp_k)):
                ok = False
                break
            with np.errstate(divide="ignore", invalid="ignore"):
                g_new += float(b_new[k] * (x_new[:, k] @ (np.log(x_new[:, k]) + lp_k)))
        if ok and np.isfinite(g_new) and g_new <= g_cur + 1e-13:
            return b_new, x_new, float(g_new)
        alpha *= 0.5
    return None


@dataclass
class _Candidate:
    """Internal representation of a 1-, 2-, or 3-phase equilibrium candidate over active components."""

    state: str
    beta: np.ndarray        # shape (3,): (L1, L2, V)
    x: np.ndarray           # shape (n, 3)
    ln_phi: np.ndarray      # shape (n, 3)
    Z: np.ndarray           # shape (3,)
    z_liq: np.ndarray       # shape (3,)
    z_vap: np.ndarray       # shape (3,)
    gibbs: float
    error: float
    converged: bool


def _candidate_from_split2(fluid: Fluid, s: Split, phases: tuple[int, int]) -> _Candidate | None:
    """Convert a converged 2-phase ``Split`` into a classified ``_Candidate``."""
    if not s.inside:
        return None
    z = fluid.z
    n = fluid.n
    beta = np.zeros(3)
    x = np.zeros((n, 3))
    ln_phi = np.zeros((n, 3))
    Z = np.full(3, np.nan)
    z_liq = np.full(3, np.nan)
    z_vap = np.full(3, np.nan)

    xp = np.maximum(s.x / s.x.sum(), 1e-300)
    yp = np.maximum(s.y / s.y.sum(), 1e-300)
    lp_x, Zx, zlx, zvx = _eval_phase(fluid, xp, phases[0])
    lp_y, Zy, zly, zvy = _eval_phase(fluid, yp, phases[1])
    if not (np.all(np.isfinite(lp_x)) and np.all(np.isfinite(lp_y))):
        return None

    is_v_x = _is_vapor_phase(fluid, xp, phases[0], Zx, zlx, zvx)
    is_v_y = _is_vapor_phase(fluid, yp, phases[1], Zy, zly, zvy)

    # Reject identical phases
    if float(np.sum((np.log(xp) - np.log(yp)) ** 2)) < 1e-5 and abs(np.log(Zx / Zy)) < 1e-2:
        return None

    if is_v_x and is_v_y:
        return None
    if is_v_x or is_v_y:
        # VL state
        if is_v_y:
            li_x, li_lp, li_Z, li_zl, li_zv, li_b = xp, lp_x, Zx, zlx, zvx, 1.0 - s.V
            va_x, va_lp, va_Z, va_zl, va_zv, va_b = yp, lp_y, Zy, zly, zvy, s.V
        else:
            li_x, li_lp, li_Z, li_zl, li_zv, li_b = yp, lp_y, Zy, zly, zvy, s.V
            va_x, va_lp, va_Z, va_zl, va_zv, va_b = xp, lp_x, Zx, zlx, zvx, 1.0 - s.V
        beta[0], x[:, 0], ln_phi[:, 0] = li_b, li_x, li_lp
        Z[0], z_liq[0], z_vap[0] = li_Z, li_zl, li_zv
        beta[2], x[:, 2], ln_phi[:, 2] = va_b, va_x, va_lp
        Z[2], z_liq[2], z_vap[2] = va_Z, va_zl, va_zv
        state = "VL"
    else:
        # LL state
        beta[0], x[:, 0], ln_phi[:, 0] = 1.0 - s.V, xp, lp_x
        Z[0], z_liq[0], z_vap[0] = Zx, zlx, zvx
        beta[1], x[:, 1], ln_phi[:, 1] = s.V, yp, lp_y
        Z[1], z_liq[1], z_vap[1] = Zy, zly, zvy
        state = "LL"

    with np.errstate(divide="ignore", invalid="ignore"):
        g = float(sum(beta[k] * (x[:, k] @ (np.log(x[:, k]) + ln_phi[:, k]))
                      for k in range(3) if beta[k] > 0.0))
    return _Candidate(state, beta, x, ln_phi, Z, z_liq, z_vap, g, s.error, True)


def _split3(fluid: Fluid, init_compositions: tuple[np.ndarray, np.ndarray, np.ndarray],
            options: FlashOptions) -> _Candidate | None:
    """Solve for a 3-phase (L1, L2, V) equilibrium starting from three compositions."""
    n = fluid.n
    z = fluid.z
    u = np.zeros((n, 3))
    for k in range(3):
        xk = np.maximum(np.asarray(init_compositions[k], dtype=float), 1e-300)
        xk = xk / xk.sum()
        lp_k, _, _, _ = _eval_phase(fluid, xk, _PHASES3[k])
        if not np.all(np.isfinite(lp_k)):
            return None
        u[:, k] = -lp_k
    u = u - u[:, 2:3]

    beta = np.full(3, 1.0 / 3.0)
    r_old = None
    ref_old = None
    max_iter = max(options.iteration, 150)

    def _eval_state(u_in: np.ndarray, b_in: np.ndarray):
        b_new, x_raw = _solve_rr3(z, u_in, b_in)
        x_norm = np.zeros((n, 3))
        lp_mat = np.zeros((n, 3))
        Zs = np.full(3, np.nan)
        zls = np.full(3, np.nan)
        zvs = np.full(3, np.nan)
        for k in range(3):
            xk = np.maximum(x_raw[:, k], 1e-300)
            xk = xk / xk.sum()
            x_norm[:, k] = xk
            lp_k, Zk, zlk, zvk = _eval_phase(fluid, xk, _PHASES3[k])
            if not np.all(np.isfinite(lp_k)):
                return None
            lp_mat[:, k] = lp_k
            Zs[k], zls[k], zvs[k] = Zk, zlk, zvk
        present = [k for k in range(3) if b_new[k] > 0.0]
        ref = max(present, key=lambda k: b_new[k])
        others = [k for k in present if k != ref]
        err = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            g = float(sum(b_new[k] * (x_norm[:, k] @ (np.log(x_norm[:, k]) + lp_mat[:, k]))
                          for k in present))
        u_ss = lp_mat[:, ref:ref + 1] - lp_mat
        u_rel = u_in - u_in[:, ref:ref + 1]
        for k in others:
            rk = u_ss[:, k] - u_rel[:, k]
            err = max(err, float(np.abs(rk).max()))
        # Absent phases want to enter if sum_i x_raw_ik_new > 1
        absent_enter = False
        absent = [k for k in range(3) if b_new[k] == 0.0]
        if absent:
            log_E = np.log(z) + u_in[:, ref] - np.log(np.maximum(x_raw[:, ref], 1e-300))
            for k in absent:
                log_xk_new = np.log(z) + u_ss[:, k] - log_E
                with np.errstate(over="ignore"):
                    if float(np.exp(np.minimum(log_xk_new, 500.0)).sum()) > 1.0 + 1e-8:
                        absent_enter = True
        return b_new, x_norm, lp_mat, Zs, zls, zvs, g, err, ref, u_ss, u_rel, absent_enter

    def _finish_2phase(pair: tuple[int, int], x_norm: np.ndarray, lp_mat: np.ndarray) -> _Candidate | None:
        a, b = pair
        ln_K = np.log(np.maximum(x_norm[:, b], 1e-300)) - np.log(np.maximum(x_norm[:, a], 1e-300))
        s2 = split(fluid, ln_K, (_PHASES3[a], _PHASES3[b]), options)
        return _candidate_from_split2(fluid, s2, (_PHASES3[a], _PHASES3[b]))

    state = _eval_state(u, beta)
    if state is None:
        return None
    b, x_n, lp, Zs, zls, zvs, g, err, ref, u_ss, u_rel, absent_enter = state

    for j in range(1, max_iter + 1):
        if not np.isfinite(err) or not np.isfinite(g):
            return None

        present = [k for k in range(3) if b[k] > 0.0]
        if len(present) == 1:
            return None

        # Detect phase coalescence among present phases
        if len(present) >= 2:
            for idx_a in range(len(present)):
                for idx_b in range(idx_a + 1, len(present)):
                    pa, pb = present[idx_a], present[idx_b]
                    if (float(np.sum((np.log(x_n[:, pa]) - np.log(x_n[:, pb])) ** 2))
                            < options.trivial_solution_max_error
                            and abs(np.log(Zs[pa] / Zs[pb])) < 1e-2):
                        if len(present) == 2:
                            return None
                        # Merge pa and pb; keep the remaining phase and slot of higher-index phase
                        keep = [k for k in present if k not in (pa, pb)][0]
                        winner = pa if b[pa] >= b[pb] else pb
                        return _finish_2phase((min(keep, winner), max(keep, winner)), x_n, lp)

        if err < options.accuracy and not absent_enter:
            if len(present) == 2:
                return _finish_2phase((present[0], present[1]), x_n, lp)
            # Verify phase classification of all 3 phases: must be 2 liquids + 1 vapor
            v_flags = [_is_vapor_phase(fluid, x_n[:, k], _PHASES3[k], Zs[k], zls[k], zvs[k])
                       for k in range(3)]
            if v_flags == [False, False, True]:
                return _Candidate("VLL", b, x_n, lp, Zs, zls, zvs, g, err, True)
            # Phase root type swapped: return None so Stage 2 tries another start or stays 2-phase
            return None

        # Try modified Newton step when all 3 phases are active and reasonably close
        if j >= 10 and len(present) == 3 and float(b.min()) > 1e-9 and err < 1.0:
            step = _modified_newton_step3(fluid, x_n, b, lp, g, ref)
            if step is not None:
                b_m, x_m, _ = step
                lp_m = np.zeros((n, 3))
                ok_m = True
                for k in range(3):
                    lp_k, _, _, _ = _eval_phase(fluid, x_m[:, k], _PHASES3[k])
                    if not np.all(np.isfinite(lp_k)):
                        ok_m = False
                        break
                    lp_m[:, k] = lp_k
                if ok_m:
                    u_m = lp_m[:, ref:ref + 1] - lp_m
                    trial_m = _eval_state(u_m, b_m)
                    if trial_m is not None and trial_m[6] <= g + 1e-13:
                        u, beta = u_m, b_m
                        b, x_n, lp, Zs, zls, zvs, g, err, ref, u_ss, u_rel, absent_enter = trial_m
                        r_old = None
                        ref_old = None
                        continue

        # Dominant-eigenvalue acceleration every 5 SS steps on the 2n residual vector
        others = [k for k in range(3) if k != ref]
        r_vec = np.concatenate([u_ss[:, k] - u_rel[:, k] for k in others])
        if j % 5 == 0 and r_old is not None and ref_old == ref and float(r_old @ r_old) > 0.0:
            lam = float((r_vec @ r_old) / (r_old @ r_old))
            if 0.01 < lam < 0.99:
                u_acc = u_rel.copy()
                for k in others:
                    u_acc[:, k] = u_rel[:, k] + (u_ss[:, k] - u_rel[:, k]) / (1.0 - lam)
                trial_acc = _eval_state(u_acc, b)
                if trial_acc is not None and trial_acc[6] <= g + 1e-13:
                    u, beta = u_acc, b
                    b, x_n, lp, Zs, zls, zvs, g, err, ref, u_ss, u_rel, absent_enter = trial_acc
                    r_old = r_vec
                    ref_old = ref
                    continue

        # Standard successive substitution step
        r_old = r_vec
        ref_old = ref
        trial_ss = _eval_state(u_ss, b)
        if trial_ss is None:
            return None
        u, beta = u_ss, b
        b, x_n, lp, Zs, zls, zvs, g, err, ref, u_ss, u_rel, absent_enter = trial_ss

    return None


def _pack_result(fluid: Fluid, cand: _Candidate, converged: bool | None = None) -> VLLEResult:
    """Convert an internal ``_Candidate`` into a public, canonically ordered ``VLLEResult``."""
    conv = cand.converged if converged is None else converged
    l1_x = fluid.full(cand.x[:, 0] / cand.x[:, 0].sum()) if cand.beta[0] > 0.0 else None
    l2_x = fluid.full(cand.x[:, 1] / cand.x[:, 1].sum()) if cand.beta[1] > 0.0 else None
    v_x = fluid.full(cand.x[:, 2] / cand.x[:, 2].sum()) if cand.beta[2] > 0.0 else None
    b_l1 = float(cand.beta[0]) if l1_x is not None else 0.0
    b_l2 = float(cand.beta[1]) if l2_x is not None else 0.0
    b_v = float(cand.beta[2]) if v_x is not None else 0.0

    # Canonical ordering when both liquid phases are present: liquid2 is richer in the more
    # volatile components (by Wilson's K-values), matching lle_flash.
    if l1_x is not None and l2_x is not None:
        w_full = fluid.full(fluid.ln_k_wilson())
        dot = float((l2_x - l1_x) @ w_full)
        if dot < 0.0 or (dot == 0.0 and tuple(l2_x) < tuple(l1_x)):
            l1_x, l2_x = l2_x, l1_x
            b_l1, b_l2 = b_l2, b_l1
    elif l2_x is not None and l1_x is None:
        l1_x, b_l1 = l2_x, b_l2
        l2_x, b_l2 = None, 0.0

    n_phases = int(l1_x is not None) + int(l2_x is not None) + int(v_x is not None)
    return VLLEResult(
        vapor=v_x,
        liquid1=l1_x,
        liquid2=l2_x,
        beta_v=b_v,
        beta_l1=b_l1,
        beta_l2=b_l2,
        n_phases=n_phases,
        state=cand.state,
        converged=conv,
        gibbs=float(cand.gibbs),
    )


def _single_phase_candidate(fluid: Fluid, d: np.ndarray, Z: float, phase: int,
                            g: float, converged: bool = True) -> _Candidate:
    n = fluid.n
    beta = np.zeros(3)
    x = np.zeros((n, 3))
    ln_phi = np.zeros((n, 3))
    Zs = np.full(3, np.nan)
    zls = np.full(3, np.nan)
    zvs = np.full(3, np.nan)
    slot = 2 if phase == VAPOR else 0
    beta[slot] = 1.0
    x[:, slot] = fluid.z
    ln_phi[:, slot] = d - fluid.ln_z
    Zs[slot] = Z
    state = "V" if phase == VAPOR else "L"
    return _Candidate(state, beta, x, ln_phi, Zs, zls, zvs, g, 0.0, converged)


def vlle_flash(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> VLLEResult:
    """Isothermal three-phase vapor-liquid-liquid equilibrium (VLLE) flash at fixed T and P.

    Uses sequential Michelsen (1982) stability testing and Gibbs-monotone multiphase splitting:
    first finds the lowest-Gibbs one- or two-phase state (``"L"``, ``"V"``, ``"VL"``, or ``"LL"``),
    then tests it against a third phase and solves the three-phase equilibrium (``"VLL"``) in log
    space using an active-set damped Newton Rachford-Rice solver with modified-Newton Gibbs
    minimization.

    Components with a mole fraction of zero are excluded from the internal calculation and restored
    with mole fraction ``0.0`` in every present phase.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, components, bip).
    thermo : ThermoModel
        Thermodynamic model configuration (any EOS, including ``gamma_phi``, ``psrkeos``,
        ``umrprueos``, ``vtpreos``, ``cpaeos``, ``pcsafteos``, and ``gcpcsafteos``).
    options : FlashOptions, optional
        Convergence tolerances and iteration limits.

    Returns
    -------
    VLLEResult
        Phase compositions, molar phase fractions, phase count, state label, convergence flag, and
        dimensionless Gibbs energy ``G / RT``.

    Warns
    -----
    RuntimeWarning
        If an equilibrium state is unstable and no lower-Gibbs split converged, or if stability
        testing was inconclusive.
    """
    options = options or FlashOptions()
    fluid = Fluid(mixture, thermo)
    d_1, Z_1, phase_1 = feed_potential(fluid)
    g_1 = float(fluid.z @ d_1)
    single = _single_phase_candidate(fluid, d_1, Z_1, phase_1, g_1)

    if fluid.n == 1:
        return _pack_result(fluid, single, converged=True)

    best: _Candidate = single

    # ── Stage 1: Best 2-phase split (VLE and LLE) ─────────────────────────────────
    candidates_2: list[_Candidate] = []
    ln_K_w = fluid.ln_k_wilson()
    if ln_K_w.max() > 0.0 > ln_K_w.min():
        s = split(fluid, ln_K_w, (LIQUID, VAPOR), options)
        c = _candidate_from_split2(fluid, s, (LIQUID, VAPOR))
        if c is not None and c.gibbs < g_1 + 1e-10:
            candidates_2.append(c)

    vapor_trials, liquid_trials = vle_trials(fluid, options)
    extra_c = _extra_corners(fluid)
    extra_l_trials = [run_trial(fluid, d_1, Z_1, u, LIQUID, options) for u in extra_c]
    all_vle_trials = vapor_trials + liquid_trials + extra_l_trials

    vle_starts = [(t.tpd, t.ln_Y - fluid.ln_z) for t in vapor_trials if t.status == 2]
    vle_starts += [(t.tpd, fluid.ln_z - t.ln_Y) for t in (liquid_trials + extra_l_trials) if t.status == 2]
    vle_starts.sort(key=lambda f: f[0])
    for _, ln_K in vle_starts:
        s = split(fluid, ln_K, (LIQUID, VAPOR), options)
        c = _candidate_from_split2(fluid, s, (LIQUID, VAPOR))
        if c is not None and c.gibbs < g_1 + 1e-10:
            candidates_2.append(c)

    # LLE stability and splits (only meaningful when the feed's stable root is liquid; when the
    # feed is vapor, vle_trials already tests liquid-like phases against the true vapor plane)
    all_lle_trials = []
    if phase_1 == LIQUID:
        lle_g0, lle_g1 = lle_trials(fluid, options)
        d_l, Z_l, _ = feed_potential(fluid, LIQUID)
        extra_ll_trials = [run_trial(fluid, d_l, Z_l, u, LIQUID, options) for u in extra_c]
        all_lle_trials = sorted(lle_g0 + lle_g1 + extra_ll_trials, key=lambda t: t.tpd)
        lle_unstable = [t for t in all_lle_trials if t.status == 2]
        for a in lle_unstable:
            for ln_Y in [fluid.ln_z] + [t.ln_Y for t in all_lle_trials if t is not a]:
                s = split(fluid, a.ln_Y - ln_Y, (LIQUID, LIQUID), options)
                c = _candidate_from_split2(fluid, s, (LIQUID, LIQUID))
                if c is not None and c.gibbs < g_1 + 1e-10:
                    candidates_2.append(c)

    for c in candidates_2:
        if c.gibbs < best.gibbs - 1e-10:
            best = c

    stage1_unstable = any(t.status == 2 for t in all_vle_trials + all_lle_trials)
    stage1_inconclusive = any(t.status == 3 for t in all_vle_trials + all_lle_trials)

    if best.state in ("L", "V") and not stage1_unstable:
        if stage1_inconclusive:
            warnings.warn(
                f"vlle_flash: single phase assumed at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa after "
                "an inconclusive stability test", RuntimeWarning, stacklevel=2,
            )
            return _pack_result(fluid, best, converged=False)
        return _pack_result(fluid, best, converged=True)

    # ── Stage 2: Test best 2-phase split for a 3rd phase ──────────────────────────
    def _try_stage2(base: _Candidate) -> tuple[_Candidate, bool, bool]:
        present = [k for k in range(3) if base.beta[k] > 0.0]
        ref_k = present[0]
        d_2 = np.log(np.maximum(base.x[:, ref_k], 1e-300)) + base.ln_phi[:, ref_k]
        refs_2 = [(np.log(np.maximum(base.x[:, k], 1e-300)), float(base.Z[k])) for k in present]
        trials_3 = []

        if base.state == "VL":
            x_L, x_V = base.x[:, 0], base.x[:, 2]
            starts_l = corners(fluid) + _extra_corners(fluid)
            starts_l += [t.ln_Y for t in liquid_trials + extra_l_trials if t.status == 2]
            for u in starts_l:
                tr = run_trial(fluid, d_2, float(base.Z[ref_k]), u, LIQUID, options, refs=refs_2)
                trials_3.append(tr)
            unstable_3 = sorted([t for t in trials_3 if t.status == 2], key=lambda t: t.tpd)
            winner = base
            for tr in unstable_3:
                w_tr = np.exp(tr.ln_Y)
                c3 = _split3(fluid, (x_L, w_tr, x_V), options)
                if c3 is not None and c3.gibbs < winner.gibbs - 1e-10:
                    winner = c3
            return winner, bool(unstable_3), any(t.status == 3 for t in trials_3)

        # base.state == "LL"
        x_L1, x_L2 = base.x[:, 0], base.x[:, 1]
        starts_v = [
            fluid.ln_z + ln_K_w,
            np.log(np.maximum(x_L1, 1e-300)) + ln_K_w,
            np.log(np.maximum(x_L2, 1e-300)) + ln_K_w,
        ] + corners(fluid)
        for u in starts_v:
            tr = run_trial(fluid, d_2, float(base.Z[ref_k]), u, VAPOR, options, refs=refs_2)
            trials_3.append(tr)
        unstable_3 = sorted([t for t in trials_3 if t.status == 2], key=lambda t: t.tpd)
        winner = base
        for tr in unstable_3:
            w_tr = np.exp(tr.ln_Y)
            c3 = _split3(fluid, (x_L1, x_L2, w_tr), options)
            if c3 is not None and c3.gibbs < winner.gibbs - 1e-10:
                winner = c3
        return winner, bool(unstable_3), any(t.status == 3 for t in trials_3)

    best_s2 = best
    s2_unstable = False
    s2_inconclusive = False

    if best.state in ("VL", "LL"):
        # Deduplicate distinct 2-phase states (try best, and also best of the other type if found)
        best_vl = min((c for c in candidates_2 if c.state == "VL"), key=lambda c: c.gibbs, default=None)
        best_ll = min((c for c in candidates_2 if c.state == "LL"), key=lambda c: c.gibbs, default=None)
        bases = [best]
        for alt in (best_vl, best_ll):
            if alt is not None and alt is not best and alt.state != best.state:
                bases.append(alt)
        for base in bases:
            cand, unst, inconc = _try_stage2(base)
            if cand.gibbs < best_s2.gibbs - 1e-10:
                best_s2 = cand
            if base is best:
                s2_unstable = unst
                s2_inconclusive = inconc
    elif stage1_unstable:
        # Direct 3-phase fallback if no 2-phase split converged
        cs = corners(fluid)
        if len(cs) >= 2:
            w0 = np.exp(cs[0])
            w1 = np.exp(cs[-1])
            wv = np.exp(fluid.ln_z + ln_K_w)
            c3 = _split3(fluid, (w0, w1, wv), options)
            if c3 is not None and c3.gibbs < best_s2.gibbs - 1e-10:
                best_s2 = c3

    best = best_s2

    # ── Stage 3: Final stability warning check ────────────────────────────────────
    if best.state in ("L", "V") and stage1_unstable:
        warnings.warn(
            f"vlle_flash: the feed is unstable at T={fluid.T:.6g} K, P={fluid.P:.6g} Pa, "
            "but no multiphase split converged", RuntimeWarning, stacklevel=2,
        )
        return _pack_result(fluid, best, converged=False)

    if best.state in ("VL", "LL") and s2_unstable:
        # Re-check whether the final best 2-phase state is actually unstable against a 3rd phase
        present = [k for k in range(3) if best.beta[k] > 0.0]
        ref_k = present[0]
        d_f = np.log(np.maximum(best.x[:, ref_k], 1e-300)) + best.ln_phi[:, ref_k]
        refs_f = [(np.log(np.maximum(best.x[:, k], 1e-300)), float(best.Z[k])) for k in present]
        phase_chk = LIQUID if best.state == "VL" else VAPOR
        starts_chk = (corners(fluid) + _extra_corners(fluid)) if best.state == "VL" else (
            [fluid.ln_z + ln_K_w] + corners(fluid)
        )
        still_unstable = any(
            run_trial(fluid, d_f, float(best.Z[ref_k]), u, phase_chk, options, refs=refs_f).status == 2
            for u in starts_chk
        )
        if still_unstable:
            warnings.warn(
                f"vlle_flash: {best.state} equilibrium is unstable against a third phase at "
                f"T={fluid.T:.6g} K, P={fluid.P:.6g} Pa, but no three-phase split converged",
                RuntimeWarning, stacklevel=2,
            )
            return _pack_result(fluid, best, converged=False)

    if best.state in ("VL", "LL") and s2_inconclusive:
        warnings.warn(
            f"vlle_flash: {best.state} equilibrium returned at T={fluid.T:.6g} K, "
            f"P={fluid.P:.6g} Pa after an inconclusive third-phase stability test",
            RuntimeWarning, stacklevel=2,
        )
        return _pack_result(fluid, best, converged=False)

    return _pack_result(fluid, best, converged=True)
