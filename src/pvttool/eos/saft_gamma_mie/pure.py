"""Pure-component SAFT-gamma-Mie vapor pressure and EOS critical-point estimation."""

from __future__ import annotations

import functools
import math

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R

from .core import _Isotherm, _RHO_CONV, _eval_eta, _find_liquid_root, _mixture_pars, _solve_roots_eta
from .parameters import SAFTGammaMieParameters


def _pure_isotherm(
    groups: dict[str, int],
    T: float,
    table: SAFTGammaMieParameters,
    assoc_combining: str = "none",
) -> _Isotherm:
    pars = _mixture_pars([groups], table, assoc_combining)
    return _Isotherm(T, np.ones(1, dtype=float), pars)


def _pure_ln_phi(rho: float, iso: _Isotherm, P: float) -> float:
    return float(iso.dphi_dn(rho)[0][0]) - math.log(_RHO_CONV * P / (rho * R * iso.T))


#: Largest packing fraction scanned for the liquid spinodal, and the upper end of its last bracket.  From
#: about 0.65 the density polynomial of the association kernel can be negative, where the association
#: equations have no solution; the liquid spinodal is well below that.
_ETA_SCAN, _ETA_BRACKET = 0.60, 0.62


def _spinodal_bracket(iso: _Isotherm) -> tuple[float, float, float, float] | None:
    eta_hi_grid = min(_ETA_SCAN, 0.90 * iso.eta_max)
    grid = np.linspace(1e-5, eta_hi_grid, 64)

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
        eta_hi = min(_ETA_BRACKET, 0.97 * iso.eta_max)
        if df(eta_hi) <= 0.0:
            return None
        eta_sL = float(brentq(df, float(grid[i1]), eta_hi, xtol=1e-11, rtol=1e-11))
    else:
        eta_sL = float(brentq(df, float(grid[i1]), float(grid[i1 + 1]), xtol=1e-11, rtol=1e-11))
    return eta_sV, _eval_eta(eta_sV, 0.0, iso)[0], eta_sL, _eval_eta(eta_sL, 0.0, iso)[0]


def _pure_vp_from_groups(
    groups: dict[str, int],
    T: float,
    table: SAFTGammaMieParameters,
    *,
    assoc_combining: str = "none",
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"SAFT-gamma-Mie: temperature must be positive and finite, got {T!r}")
    iso = _pure_isotherm(groups, float(T), table, assoc_combining)
    sp = _spinodal_bracket(iso)
    if sp is None:
        raise ValueError(f"SAFT-gamma-Mie: T={T} K is at or above the EOS critical temperature")
    eta_sV, P_high, eta_sL, P_sL = sp
    P_low = max(P_sL, 0.0)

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
            ln_hi = min(ln_hi, ln_P)
        else:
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

    raise ValueError(f"SAFT-gamma-Mie: pure vapor pressure at T={T} K did not converge")


@functools.lru_cache(maxsize=256)
def _estimate_critical_from_groups(
    group_items: tuple[tuple[str, int], ...],
    table: SAFTGammaMieParameters,
    assoc_combining: str = "none",
) -> tuple[float, float, float]:
    groups = dict(group_items)
    pars = _mixture_pars([groups], table, assoc_combining)
    eps = float(pars.eps_bar[0])
    m = float(pars.m_i[0])

    def has_loop(T: float) -> bool:
        return _spinodal_bracket(_pure_isotherm(groups, T, table, assoc_combining)) is not None

    T_guess = eps * (1.2 + 0.35 * min(m, 10.0))
    if has_loop(T_guess):
        T_lo = T_guess
        T_hi = T_guess * 1.3
        for _ in range(30):
            if not has_loop(T_hi):
                break
            T_lo = T_hi
            T_hi *= 1.3
    else:
        T_hi = T_guess
        T_lo = T_guess * 0.7
        for _ in range(30):
            if has_loop(T_lo):
                break
            T_hi = T_lo
            T_lo *= 0.7

    for _ in range(25):
        if T_hi - T_lo <= 1e-4 * T_hi:
            break
        T_mid = 0.5 * (T_lo + T_hi)
        if has_loop(T_mid):
            T_lo = T_mid
        else:
            T_hi = T_mid

    Tc = 0.5 * (T_lo + T_hi)
    sp = _spinodal_bracket(_pure_isotherm(groups, T_lo, table, assoc_combining))
    if sp is not None:
        Pc = 0.5 * (sp[1] + sp[3])
    else:
        iso = _pure_isotherm(groups, Tc, table, assoc_combining)
        grid = np.linspace(0.05, min(0.45, 0.85 * iso.eta_max), 64).tolist()
        eta_c = min(grid, key=lambda eta: _eval_eta(eta, 0.0, iso)[1])
        Pc = _eval_eta(eta_c, 0.0, iso)[0]

    try:
        Psat_07 = _pure_vp_from_groups(groups, 0.7 * Tc, table, assoc_combining=assoc_combining, tol=1e-8)
        omega = -1.0 - math.log10(Psat_07 / Pc)
    except ValueError:
        omega = 0.2
    return float(Tc), float(Pc), float(omega)
