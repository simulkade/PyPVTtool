"""Pure-component saturation by a cubic equation of state, vectorised over
components.

The functions here take arrays of critical constants and an acentric factor
(one entry per component) and solve every component at once:

* :func:`saturation_pressure`: the pressure at which the liquid and vapour
  fugacity coefficients are equal, by Newton's method on ``ln P``, where the
  slope of ``ln(phi_L / phi_V)`` is ``Z_L - Z_V`` (the same scheme as
  :func:`pvttool.eos.properties.eos_vapor_pressure`, which solves one database
  component through a :class:`~pvttool.ThermoModel`);
* :func:`vaporization_enthalpy`: the enthalpy of vaporisation at saturation,
  the difference of the two phases' residual enthalpies (exact for the EOS,
  equal to Clapeyron's ``T dP/dT (v_V - v_L)``);
* :func:`boiling_temperature`: the temperature at which the saturation
  pressure equals ``P`` (default 1 atm), by Newton's method on ``1/T``.

The cubic is the generic two-parameter form
``P = RT/(v - b) - a(T) / (v^2 + u b v + w b^2)``, with Soave's alpha
function ``alpha = (1 + kappa (1 - sqrt(Tr)))^2``:

=======  ===  ===  ==========================================================
EOS      u    w    kappa(omega)
=======  ===  ===  ==========================================================
PR       2    -1   0.37464 + 1.54226 w - 0.26992 w^2 (Peng & Robinson 1976)
PR78     2    -1   PR's for w <= 0.491; else 0.379642 + 1.48503 w
                   - 0.164423 w^2 + 0.016666 w^3 (Robinson & Peng 1978)
SRK      1    0    0.480 + 1.574 w - 0.176 w^2 (Soave 1972)
=======  ===  ===  ==========================================================

At low reduced temperature (Tr ~ 0.3-0.5) the liquid root is of order B
(1e-10 and smaller); it is polished by Newton's method on the cubic so that
``ln(Z - B)`` keeps its precision.  A component at or above its critical
temperature or at ``T <= 0``, or one that does not converge, gets NaN.
"""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool.eos._cubic import PR, SRK, attraction

P_ATM = 101325.0  # Pa

_PARAMS = {"PR": PR, "PR78": PR, "SRK": SRK}

EOS_NAMES = tuple(_PARAMS)

# 2-piece degree-16 Chebyshev coefficients for the universal cubic saturation
# function f(x) = ln B_sat(x * theta_c) + s1 / (x * theta_c) + ln(x * theta_c)
# on x in [0, 0.5] and [0.5, 1.0], where theta = b R T / a(T) and
# theta_c = omega_b / omega_a (Bell & Deiters 2021 style).
# Max error across x in [1e-4, 1.0]: 2.7e-8 (PR/PR78), 5.3e-8 (SRK).
_SUPERANCILLARY_PR = (
    (
        -0.7808692184171546, -0.0854585371730616, 0.005409329242644247,
        0.004213580506533467, 0.001097888147307058, -9.938507769367231e-05,
        -0.0001593198488024871, -1.2210674852693196e-05, 2.455888089245346e-05,
        3.882694550412548e-06, -4.492352678940956e-06, -7.032202798612989e-07,
        9.489823215442826e-07, 6.680404899989636e-08, -2.1223939543033567e-07,
        1.2853733945948508e-08, 5.133082659513643e-08,
    ),
    (
        -0.7823183020441737, 0.0993816648049971, 0.023399894124798783,
        -0.0024254606626916675, 7.738837536973214e-05, 4.218532733967669e-05,
        -1.2139165942565624e-05, 2.0504614524157623e-06, -2.0069263533826135e-07,
        -8.19609266449489e-09, 9.49533315155238e-09, -2.7149094510421987e-09,
        5.308256805483801e-10, -7.336841970861133e-11, 4.388555512118684e-12,
        1.3187271965540695e-12, -5.859304405039145e-13,
    ),
)

_SUPERANCILLARY_SRK = (
    (
        -0.7689264277103837, -0.07185724028894473, 0.007587655086764486,
        0.004725276600032356, 0.0009834610141471213, -0.00023609544948082026,
        -0.00017382769775276793, 1.254460526400169e-05, 3.0467391208794517e-05,
        -1.2339546746384404e-06, -5.906980836168294e-06, 5.394627678626069e-07,
        1.199150679873229e-06, -2.624822057772381e-07, -2.2417562236142466e-07,
        9.522076254098376e-08, 2.9006423249448143e-08,
    ),
    (
        -0.7436130309987755, 0.10544328701589739, 0.018455997389412164,
        -0.0026245504648696183, 0.00015232695113635906, 2.4291052826724533e-05,
        -9.95494127657676e-06, 2.0025375890189157e-06, -2.698074988398751e-07,
        1.6144999992848044e-08, 4.077767949048633e-09, -1.8557638240656118e-09,
        4.5658628229338016e-10, -8.317502073170298e-11, 1.09647148145032e-11,
        -6.121115098762304e-13, -1.826183834379974e-13,
    ),
)

_SUPERANCILLARY = {"PR": _SUPERANCILLARY_PR, "PR78": _SUPERANCILLARY_PR, "SRK": _SUPERANCILLARY_SRK}


def _chebval(t: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    """Evaluate a Chebyshev series at ``t`` in [-1, 1] via Clenshaw's recurrence."""
    t2 = 2.0 * t
    b1 = np.zeros_like(t, dtype=float)
    b2 = np.zeros_like(t, dtype=float)
    for c in coeffs[-1:0:-1]:
        b0 = t2 * b1 - b2 + c
        b2 = b1
        b1 = b0
    return t * b1 - b2 + coeffs[0]


def _superancillary_ln_b(theta, eos: str = "PR") -> np.ndarray:
    """Universal Chebyshev superancillary for ``ln(P_sat b / (R T))`` as a function of
    ``theta = b R T / a(T)``.

    Returns NaN outside ``0 < theta < theta_c``."""
    cubic = _PARAMS[eos]
    theta = np.asarray(theta, dtype=float)
    tc = cubic.omega_b / cubic.omega_a
    s1 = cubic.s1
    c_lo, c_hi = _SUPERANCILLARY[eos]
    out = np.full(theta.shape, np.nan, dtype=float)
    ok = np.isfinite(theta) & (theta > 0.0) & (theta < tc)
    if not ok.any():
        return out
    th = theta[ok]
    x = th / tc
    f = np.where(
        x <= 0.5,
        _chebval(4.0 * x - 1.0, c_lo),
        _chebval(4.0 * (x - 0.5) - 1.0, c_hi),
    )
    out[ok] = f - s1 / th - np.log(th)
    return out


def _kappa(eos: str, w: np.ndarray) -> np.ndarray:
    if eos == "PR":
        return 0.37464 + 1.54226 * w - 0.26992 * w**2
    if eos == "PR78":
        return np.where(w <= 0.491,
                        0.37464 + 1.54226 * w - 0.26992 * w**2,
                        0.379642 + 1.48503 * w - 0.164423 * w**2 + 0.016666 * w**3)
    if eos == "SRK":
        return 0.480 + 1.574 * w - 0.176 * w**2
    raise KeyError(f"no cubic {eos!r}; one of {EOS_NAMES}")


def _arrays(Tc, Pc, omega, T):
    Tc, Pc, omega, T = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                             for v in (Tc, Pc, omega, T)))
    return Tc.ravel(), Pc.ravel(), omega.ravel(), T.ravel(), Tc.shape


def _ab(eos, Tc, Pc, omega, T):
    """a(T), b, and T da/dT per component."""
    cubic = _PARAMS[eos]
    kappa = _kappa(eos, omega)
    sq = np.sqrt(T / Tc)
    m = 1.0 + kappa * (1.0 - sq)
    ac = cubic.omega_a * R**2 * Tc**2 / Pc
    a = ac * m**2
    T_dadT = -ac * kappa * m * sq          # T da/dT = -ac kappa m sqrt(Tr)
    b = cubic.omega_b * R * Tc / Pc
    return a, b, T_dadT


def _roots_y(A, B, u, w):
    """Cancellation-free closed-form cubic root solver in ``y = Z - B > 0``.

    Returns ``(z_liquid, z_vapour, n_real, y_liquid, y_vapour)``.  Rows whose
    coefficients overflow or are non-finite produce ``(nan, nan, 0, nan, nan)``
    without affecting the rest of the batch."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        k1 = u + 2.0
        k0 = 1.0 + u + w
        d2 = k1 * B - 1.0
        d1 = A - k1 * B + k0 * B * B
        d0 = -k0 * B * B
        p = d1 - d2 * d2 / 3.0
        q = (2.0 * d2 * d2 * d2 / 27.0) - (d2 * d1 / 3.0) + d0
        half_q = 0.5 * q
        p3 = p / 3.0
        disc = half_q * half_q + p3 * p3 * p3
        finite = (np.isfinite(d2) & np.isfinite(d1) & np.isfinite(d0)
                  & np.isfinite(B) & (B > 0.0)
                  & np.isfinite(p) & np.isfinite(q) & np.isfinite(disc))

        y_max = np.full(A.shape, np.nan, dtype=float)
        trig = finite & (disc <= 0.0) & (p < 0.0)
        card = finite & ~trig
        if trig.any():
            p3_t = -p3[trig]
            r = 2.0 * np.sqrt(p3_t)
            cos_arg = np.clip(-half_q[trig] / (p3_t * np.sqrt(p3_t)), -1.0, 1.0)
            phi = np.arccos(cos_arg) / 3.0
            y_max[trig] = r * np.cos(phi) - d2[trig] / 3.0
        if card.any():
            s = np.sqrt(np.maximum(disc[card], 0.0))
            hq = half_q[card]
            y_max[card] = np.cbrt(-hq + s) + np.cbrt(-hq - s) - d2[card] / 3.0

        # Polish largest root in y
        for _ in range(2):
            f = ((y_max + d2) * y_max + d1) * y_max + d0
            df = (3.0 * y_max + 2.0 * d2) * y_max + d1
            y_max = y_max - np.where(df != 0.0, f / df, 0.0)

        # Deflate by y_max using cancellation-free Vieta identities:
        # y^2 - S*y + P = 0 with P = -d0 / y_max > 0
        P_prod = -d0 / y_max
        S_sum = np.where(y_max > 0.1, (d1 - P_prod) / y_max, -(d2 + y_max))
        dq = S_sum * S_sum - 4.0 * P_prod
        three = finite & np.isfinite(y_max) & (y_max > 0.0) & (S_sum > 0.0) & (dq >= 0.0)
        y_mid = np.where(three, 0.5 * (S_sum + np.sqrt(np.maximum(dq, 0.0))), np.nan)
        y_min = np.where(three, P_prod / y_mid, np.nan)
        for _ in range(3):
            f = ((y_min + d2) * y_min + d1) * y_min + d0
            df = (3.0 * y_min + 2.0 * d2) * y_min + d1
            y_min = y_min - np.where(df != 0.0, f / df, 0.0)

        ok_max = finite & np.isfinite(y_max) & (y_max > 0.0)
        ok_three = three & np.isfinite(y_min) & (y_min > 0.0) & (y_min < y_max)
        yl = np.where(ok_three, y_min, np.where(ok_max, y_max, np.nan))
        yv = np.where(ok_max, y_max, np.nan)
        n_real = np.where(ok_three, 3, np.where(ok_max, 1, 0))
        zl = yl + B
        zv = yv + B
    return zl, zv, n_real, yl, yv


def _roots(A, B, u, w):
    """Liquid and vapour compressibility roots (NaN where only one is real).

    Returns (z_liquid, z_vapour, n_real) with z_liquid the smallest real root
    above B and z_vapour the largest."""
    zl, zv, n_real, _, _ = _roots_y(A, B, u, w)
    return zl, zv, n_real


def _h_residual(Z, A, B, a, T_dadT, b, T, u, w):
    """Residual enthalpy over RT."""
    return Z - 1.0 + (T_dadT - a) / (b * R * T) * attraction(Z, B, u, w)


def _solve(eos, Tc, Pc, omega, T, tol, max_iter):
    """P_sat, Z_L, Z_V, a, b, T da/dT per component (flat arrays)."""
    cubic = _PARAMS[eos]
    u, w = cubic.u, cubic.w
    T = np.where(T > 0, T, np.nan)
    a, b, T_dadT = _ab(eos, Tc, Pc, omega, T)
    Tr = T / Tc
    ok = np.isfinite(Tc + Pc + omega + T) & (Tc > 0) & (Pc > 0) & (Tr < 1.0)
    # Starting point: universal Chebyshev superancillary in theta = b R T / a(T),
    # falling back to Wilson's correlation if theta is out of range or ln B underflows.
    tc = cubic.omega_b / cubic.omega_a
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        theta = b * R * T / a
        lnB_sa = _superancillary_ln_b(theta, eos)
        use_sa = ok & (theta > 0.0) & (theta < tc) & np.isfinite(lnB_sa) & (lnB_sa > -700.0)
        p_sa = np.where(use_sa, np.exp(np.where(use_sa, lnB_sa, 0.0)) * R * T / b, np.nan)
        p_wilson = np.where(ok, Pc * 10.0 ** (7.0 / 3.0 * (1.0 + omega) * (1.0 - 1.0 / Tr)), np.nan)
        P = np.where(use_sa, p_sa, p_wilson)
    done = ~ok
    # Below Tc a single root is the liquid's if its volume is below the critical volume, and P is
    # then above the two-phase region; otherwise it is the vapour's and P is below the region.
    v_c = (1.0 + (1.0 - u) * cubic.omega_b) / (3.0 * cubic.omega_b)      # over b
    low, high = np.zeros(Tc.shape), np.full(Tc.shape, np.inf)
    out_p = np.full(Tc.shape, np.nan)
    out_zl = np.full(Tc.shape, np.nan)
    out_zv = np.full(Tc.shape, np.nan)
    for _ in range(max_iter):
        act = ~done
        if not act.any():
            break
        idx = np.flatnonzero(act)
        p = P[idx]
        A = a[idx] * p / (R * T[idx]) ** 2
        B = b[idx] * p / (R * T[idx])
        with np.errstate(divide="ignore", invalid="ignore"):
            zl, zv, n_real, yl, yv = _roots_y(A, B, u, w)
            two = (n_real >= 2) & (yv - yl > 1e-9)
            ln_phi_l = zl - 1.0 - np.log(yl) - A / B * attraction(zl, B, u, w)
            ln_phi_v = zv - 1.0 - np.log(yv) - A / B * attraction(zv, B, u, w)
            ratio = np.exp(ln_phi_l - ln_phi_v)
            p_new = p * ratio ** (1.0 / (yv - yl))
        # One root: double or halve P until the two-phase region is bracketed, then bisect.
        liquid, vapour = ~two & (zl < v_c * B), ~two & (zl >= v_c * B)
        high[idx[liquid]], low[idx[vapour]] = p[liquid], p[vapour]
        lo, hi = low[idx], high[idx]
        with np.errstate(invalid="ignore"):
            middle = np.where(lo == 0, 0.5 * hi, np.where(np.isinf(hi), 2.0 * lo, np.sqrt(lo * hi)))
        p_new = np.where(two, p_new, np.where(liquid | vapour, middle, np.nan))
        p_new = np.where(np.isfinite(p_new), p_new, np.nan)
        P[idx] = p_new
        conv = two & np.isfinite(ratio) & (np.abs(ratio - 1.0) < tol)
        bad = ~np.isfinite(p_new)
        ci = idx[conv]
        out_p[ci], out_zl[ci], out_zv[ci] = p_new[conv], zl[conv], zv[conv]
        done[idx[conv | bad]] = True
    # Final roots at the converged pressure
    good = np.isfinite(out_p)
    if good.any():
        g = np.flatnonzero(good)
        A = a[g] * out_p[g] / (R * T[g]) ** 2
        B = b[g] * out_p[g] / (R * T[g])
        zl, zv, _ = _roots(A, B, u, w)
        out_zl[g], out_zv[g] = zl, zv
    return out_p, out_zl, out_zv, a, b, T_dadT


def saturation_pressure(Tc, Pc, omega, T, eos: str = "PR", *, tol: float = 1e-10,
                        max_iter: int = 500) -> np.ndarray:
    """Saturation pressure [Pa] of pure components by a cubic EOS.

    Parameters
    ----------
    Tc, Pc, omega : array_like
        Critical temperature [K], critical pressure [Pa] and acentric factor,
        one entry per component (broadcast together with ``T``).
    T : float or array_like
        Temperature [K].
    eos : str
        ``"PR"``, ``"PR78"`` or ``"SRK"``.

    Returns
    -------
    np.ndarray
        The saturation pressure, NaN where ``T >= Tc`` or ``T <= 0``, or where the
        iteration did not converge.
    """
    Tc, Pc, omega, T, shape = _arrays(Tc, Pc, omega, T)
    p, *_ = _solve(eos, Tc, Pc, omega, T, tol, max_iter)
    return p.reshape(shape)


def vaporization_enthalpy(Tc, Pc, omega, T, eos: str = "PR", *, tol: float = 1e-10,
                          max_iter: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Saturation pressure [Pa] and enthalpy of vaporisation [J/mol] by a cubic
    EOS, ``H_V - H_L`` from the residual enthalpies at saturation.

    Returns
    -------
    (p_sat, dh_vap) : tuple of np.ndarray
    """
    Tc, Pc, omega, T, shape = _arrays(Tc, Pc, omega, T)
    u, w = _PARAMS[eos].u, _PARAMS[eos].w
    p, zl, zv, a, b, T_dadT = _solve(eos, Tc, Pc, omega, T, tol, max_iter)
    with np.errstate(invalid="ignore", divide="ignore"):
        A = a * p / (R * T) ** 2
        B = b * p / (R * T)
        hl = _h_residual(zl, A, B, a, T_dadT, b, T, u, w)
        hv = _h_residual(zv, A, B, a, T_dadT, b, T, u, w)
    return p.reshape(shape), (R * T * (hv - hl)).reshape(shape)


def boiling_temperature(Tc, Pc, omega, P=P_ATM, eos: str = "PR", *, tol: float = 1e-8,
                        max_iter: int = 60) -> np.ndarray:
    """Temperature [K] at which the saturation pressure is ``P`` [Pa] (default
    1 atm), by Newton's method on 1/T with ``d ln P / d(1/T) = -dH_vap / (R dZ)``.

    NaN where ``P >= Pc`` or the iteration does not converge.
    """
    Tc, Pc, omega, P, shape = _arrays(Tc, Pc, omega, P)
    ok = np.isfinite(Tc + Pc + omega + P) & (P < Pc) & (P > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(ok, Tc / (1.0 + np.log10(Pc / P) / (7.0 / 3.0 * (1.0 + omega))), np.nan)
    T = np.minimum(T, 0.999 * Tc)
    out = np.full(Tc.shape, np.nan)
    act = ok.copy()
    for _ in range(max_iter):
        if not act.any():
            break
        idx = np.flatnonzero(act)
        p, zl, zv, a, b, T_dadT = _solve(eos, Tc[idx], Pc[idx],
                                         omega[idx], T[idx], 1e-11, 500)
        u, w = _PARAMS[eos].u, _PARAMS[eos].w
        with np.errstate(invalid="ignore", divide="ignore"):
            A = a * p / (R * T[idx]) ** 2
            B = b * p / (R * T[idx])
            dh = R * T[idx] * (_h_residual(zv, A, B, a, T_dadT, b, T[idx], u, w)
                               - _h_residual(zl, A, B, a, T_dadT, b, T[idx], u, w))
            slope = -dh / (R * (zv - zl))          # d ln P / d(1/T)
            inv = 1.0 / T[idx] + (np.log(P[idx]) - np.log(p)) / slope
            t_new = 1.0 / inv
        t_new = np.minimum(t_new, 0.9999 * Tc[idx])
        conv = np.isfinite(t_new) & (np.abs(t_new - T[idx]) < tol * T[idx])
        bad = ~np.isfinite(t_new) | (t_new <= 0)
        T[idx] = t_new
        out[idx[conv]] = t_new[conv]
        act[idx[conv | bad]] = False
    return out.reshape(shape)
