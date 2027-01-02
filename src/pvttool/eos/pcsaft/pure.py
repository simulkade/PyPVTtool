"""Pure-component PC(P)-SAFT vapor pressure and EOS critical-point estimation."""

from __future__ import annotations

import functools
import math

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R

from .core import _Isotherm, _cached_pars, _eval_eta, _find_liquid_root, _solve_roots_eta
from .parameters import PCSAFTParameters, _RHO_CONV


def _pure_isotherm(params: PCSAFTParameters, T: float, dq_variant: str) -> _Isotherm:
    zero = bytes(8)
    return _Isotherm(T, np.ones(1), _cached_pars((params,), zero, zero, dq_variant, ()))


def _pure_ln_phi(rho: float, iso: _Isotherm, P: float) -> float:
    return float(iso.dphi_dn(rho)[0][0]) - math.log(_RHO_CONV * P / (rho * R * iso.T))


def _spinodal_bracket(iso: _Isotherm) -> tuple[float, float, float, float] | None:
    """Return ``(eta_sV, P_sV, eta_sL, P_sL)`` of a pure fluid below its critical temperature, else ``None``."""
    grid = np.linspace(1e-5, 0.68, 64)

    def df(eta: float) -> float:
        return _eval_eta(eta, 0.0, iso)[1]

    dp_vals = np.array([df(eta) for eta in grid.tolist()])
    neg = np.flatnonzero(dp_vals < 0.0)
    if len(neg) == 0:
        return None
    i0, i1 = int(neg[0]), int(neg[-1])
    if i0 == 0:
        eta_sV = float(grid[0])
    else:
        eta_sV = float(brentq(df, float(grid[i0 - 1]), float(grid[i0]), xtol=1e-11, rtol=1e-11))
    if i1 == len(grid) - 1:
        eta_hi = 0.72
        if df(eta_hi) <= 0.0:
            return None
        eta_sL = float(brentq(df, float(grid[i1]), eta_hi, xtol=1e-11, rtol=1e-11))
    else:
        eta_sL = float(brentq(df, float(grid[i1]), float(grid[i1 + 1]), xtol=1e-11, rtol=1e-11))
    return eta_sV, _eval_eta(eta_sV, 0.0, iso)[0], eta_sL, _eval_eta(eta_sL, 0.0, iso)[0]


def _pure_vp_from_params(
    params: PCSAFTParameters,
    T: float,
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
    dq_variant: str = "DQ35",
) -> float:
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"PC-SAFT: temperature must be positive and finite, got {T!r}")
    iso = _pure_isotherm(params, float(T), dq_variant)
    sp = _spinodal_bracket(iso)
    if sp is None:
        raise ValueError(f"PC-SAFT: T={T} K is at or above the EOS critical temperature")
    eta_sV, P_high, eta_sL, P_sL = sp
    P_low = max(P_sL, 0.0)

    # Initial pressure guess: if P_sL <= 0, use the P = 0 liquid root chemical potential
    if P_low <= 0.0:
        eta_0 = _find_liquid_root(0.0, iso)
        if eta_0 is None:
            P = 0.5 * P_high
        else:
            rho_0 = eta_0 / iso.eta_factor
            ln_P0 = math.log(rho_0 * R * T / _RHO_CONV) + float(iso.dphi_dn(rho_0)[0][0])
            P = min(max(math.exp(max(ln_P0, -300.0)), 1e-120), 0.99 * P_high)
    else:
        P = math.sqrt(P_low * P_high)

    ln_lo = math.log(P_low) if P_low > 0.0 else -math.inf
    ln_hi = math.log(P_high)
    ln_P = math.log(P)

    for _ in range(max_iter):
        P = math.exp(ln_P)
        z_L, z_V, rho_L, rho_V = _solve_roots_eta(P, iso)
        if abs(z_V - z_L) <= 1e-12 * max(z_V, 1e-30):
            # Collapse back into bracket
            if (rho_L * iso.eta_factor) > 0.5 * (eta_sV + eta_sL):
                ln_hi = min(ln_hi, ln_P)
            else:
                ln_lo = max(ln_lo, ln_P)
            ln_P = (ln_hi - 1.0) if math.isinf(ln_lo) else 0.5 * (ln_lo + ln_hi)
            continue

        ln_phi_L = _pure_ln_phi(rho_L, iso, P)
        ln_phi_V = _pure_ln_phi(rho_V, iso, P)
        g = ln_phi_L - ln_phi_V
        if abs(g) < tol:
            return float(P)
        if g < 0.0:
            # P > P_sat: liquid has lower fugacity than vapor
            ln_hi = min(ln_hi, ln_P)
        else:
            # P < P_sat: vapor has lower fugacity than liquid
            ln_lo = max(ln_lo, ln_P)

        step = g / (z_L - z_V)
        cand = ln_P - step
        if math.isfinite(ln_lo):
            if not (ln_lo < cand < ln_hi):
                cand = 0.5 * (ln_lo + ln_hi)
        else:
            if not (cand < ln_hi):
                cand = ln_P - max(1.0, abs(ln_P) * 0.1)
        if abs(cand - ln_P) < 1e-14 * max(abs(ln_P), 1.0) and abs(g) < 1e-6:
            return float(math.exp(cand))
        ln_P = cand

    raise ValueError(f"PC-SAFT: pure vapor pressure at T={T} K did not converge")


@functools.lru_cache(maxsize=256)
def _estimate_critical_from_params(params: PCSAFTParameters, dq_variant: str = "DQ35") -> tuple[float, float, float]:
    """Estimate EOS ``(Tc [K], Pc [Pa], omega [-])`` for a pure PC-SAFT fluid."""

    def has_van_der_waals_loop(T: float) -> bool:
        return _spinodal_bracket(_pure_isotherm(params, T, dq_variant)) is not None

    T_guess = params.epsilon_k * (1.2 + 0.35 * min(params.m, 10.0))
    if has_van_der_waals_loop(T_guess):
        T_lo = T_guess
        T_hi = T_guess * 1.3
        for _ in range(30):
            if not has_van_der_waals_loop(T_hi):
                break
            T_lo = T_hi
            T_hi *= 1.3
    else:
        T_hi = T_guess
        T_lo = T_guess * 0.7
        for _ in range(30):
            if has_van_der_waals_loop(T_lo):
                break
            T_hi = T_lo
            T_lo *= 0.7

    for _ in range(25):
        if T_hi - T_lo <= 1e-4 * T_hi:
            break
        T_mid = 0.5 * (T_lo + T_hi)
        if has_van_der_waals_loop(T_mid):
            T_lo = T_mid
        else:
            T_hi = T_mid

    Tc = 0.5 * (T_lo + T_hi)
    sp = _spinodal_bracket(_pure_isotherm(params, T_lo, dq_variant))
    if sp is not None:
        Pc = 0.5 * (sp[1] + sp[3])
    else:
        iso = _pure_isotherm(params, Tc, dq_variant)
        grid = np.linspace(0.05, 0.45, 64).tolist()
        eta_c = min(grid, key=lambda eta: _eval_eta(eta, 0.0, iso)[1])
        Pc = _eval_eta(eta_c, 0.0, iso)[0]

    try:
        Psat_07 = _pure_vp_from_params(params, 0.7 * Tc, tol=1e-8, dq_variant=dq_variant)
        omega = -1.0 - math.log10(Psat_07 / Pc)
    except ValueError:
        omega = 0.2
    return float(Tc), float(Pc), float(omega)
