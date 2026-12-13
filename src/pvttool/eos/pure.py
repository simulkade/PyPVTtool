"""Pure-component saturation by a cubic equation of state, vectorised over
components.

The functions here take arrays of critical constants and an acentric factor
(one entry per component) and solve every component at once:

* :func:`saturation_pressure`: the pressure at which the liquid and vapour
  fugacity coefficients are equal, by successive substitution
  ``P <- P phi_L / phi_V`` (the same scheme as
  :func:`pvttool.eos.psrk.eos_vapor_pressure`, which solves one database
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
temperature, or one that does not converge, gets NaN.
"""

from __future__ import annotations

import numpy as np

R = 8.314462618  # J/(mol K)
P_ATM = 101325.0  # Pa

#: (Omega_a, Omega_b, u, w) of each cubic.
_PARAMS = {
    "PR": (0.45723553, 0.07779607, 2.0, -1.0),
    "PR78": (0.45723553, 0.07779607, 2.0, -1.0),
    "SRK": (0.42748023, 0.08664035, 1.0, 0.0),
}

EOS_NAMES = tuple(_PARAMS)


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
    oa, ob, _, _ = _PARAMS[eos]
    kappa = _kappa(eos, omega)
    sq = np.sqrt(T / Tc)
    m = 1.0 + kappa * (1.0 - sq)
    ac = oa * R**2 * Tc**2 / Pc
    a = ac * m**2
    T_dadT = -ac * kappa * m * sq          # T da/dT = -ac kappa m sqrt(Tr)
    b = ob * R * Tc / Pc
    return a, b, T_dadT


def _roots(A, B, u, w):
    """Liquid and vapour compressibility roots (NaN where only one is real).

    Returns (z_liquid, z_vapour, n_real) with z_liquid the smallest real root
    above B and z_vapour the largest."""
    with np.errstate(over="ignore", invalid="ignore"):
        c2 = -(1.0 + B - u * B)
        c1 = A + w * B**2 - u * B - u * B**2
        c0 = -(A * B + w * B**2 + w * B**3)
    n = A.size
    comp = np.zeros((n, 3, 3))
    comp[:, 0, :] = np.stack([-c2, -c1, -c0], axis=1)
    comp[:, 1, 0] = 1.0
    comp[:, 2, 1] = 1.0
    # a row whose coefficients overflowed (a diverging pressure iterate) has no root;
    # it must not stop the rest of the batch
    finite = np.isfinite(comp).all(axis=(1, 2))
    ev = np.full((n, 3), np.nan, dtype=complex)
    if finite.any():
        ev[finite] = np.linalg.eigvals(comp[finite])
    real = np.abs(ev.imag) <= 1e-9 * np.maximum(1.0, np.abs(ev.real))
    z = np.where(real & (ev.real > B[:, None]), ev.real, np.nan)
    n_real = np.isfinite(z).sum(axis=1)
    zl = np.nanmin(np.where(np.isfinite(z), z, np.inf), axis=1)
    zv = np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1)
    zl = np.where(n_real > 0, zl, np.nan)
    zv = np.where(n_real > 0, zv, np.nan)

    def polish(zz):
        for _ in range(4):
            f = ((zz + c2) * zz + c1) * zz + c0
            df = (3.0 * zz + 2.0 * c2) * zz + c1
            step = np.where(df != 0, f / df, 0.0)
            zz = zz - step
        return zz

    zl = polish(zl)
    return zl, zv, n_real


def _ln_phi(Z, A, B, u, w):
    d = np.sqrt(u * u - 4.0 * w)
    return (Z - 1.0 - np.log(Z - B)
            - A / (B * d) * np.log((2.0 * Z + B * (u + d)) / (2.0 * Z + B * (u - d))))


def _h_residual(Z, A, B, a, T_dadT, b, T, u, w):
    """Residual enthalpy over RT."""
    d = np.sqrt(u * u - 4.0 * w)
    return (Z - 1.0 + (T_dadT - a) / (b * R * T * d)
            * np.log((2.0 * Z + B * (u + d)) / (2.0 * Z + B * (u - d))))


def _solve(eos, Tc, Pc, omega, T, tol, max_iter):
    """P_sat, Z_L, Z_V, a, b, T da/dT per component (flat arrays)."""
    _, _, u, w = _PARAMS[eos]
    a, b, T_dadT = _ab(eos, Tc, Pc, omega, T)
    Tr = T / Tc
    ok = np.isfinite(Tc + Pc + omega + T) & (Tc > 0) & (Pc > 0) & (Tr < 1.0)
    # Starting point: Wilson's / Lee-Kesler's form, Pc 10^(7/3 (1+w)(1-1/Tr))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        P = np.where(ok, Pc * 10.0 ** (7.0 / 3.0 * (1.0 + omega) * (1.0 - 1.0 / Tr)), np.nan)
    done = ~ok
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
            zl, zv, n_real = _roots(A, B, u, w)
            two = (n_real >= 2) & (zv - zl > 1e-9)
            ratio = np.exp(_ln_phi(zl, A, B, u, w) - _ln_phi(zv, A, B, u, w))
        # One root: move toward the two-phase region (a liquid-like root means
        # P is above the vapour spinodal, a vapour-like one that it is too low).
        single = ~two
        p_new = np.where(single, p * np.where(zl > 0.3, 2.0, 0.5), p * ratio)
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
        The saturation pressure, NaN where ``T >= Tc`` or the iteration did not
        converge.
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
    _, _, u, w = _PARAMS[eos]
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
        _, _, u, w = _PARAMS[eos]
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
