"""Simplified Cubic Plus Association (sCPA) equation of state.

Follows Kontogeorgis et al. (1999, 2006) with the simplified radial distribution
function ``g(eta) = 1 / (1 - 1.9 eta)`` (``eta = b / (4 v)``), SRK physical term,
and the Michelsen & Hendriks (2001) / Michelsen (2006) association solver.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import OMEGA_A_SRK, OMEGA_B_SRK, R
from pvttool._jet import Jet2, jet_exp, jet_outer, jet_sqrt
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PROPERTIES, SRK, coefficients, polish, soave_alpha
from pvttool.eos._roots import select_z_roots

_DATA = Path(__file__).parent.parent / "data" / "cpa.json"

#: Supported association site schemes mapped to ``(site_kind, multiplicity)`` tuples.
#: Site kinds: ``"P"`` (proton donor), ``"N"`` (proton acceptor), ``"A"`` (self/universal).
CPA_SCHEMES: dict[str, tuple[tuple[str, int], ...]] = {
    "1A": (("A", 1),),
    "2B": (("P", 1), ("N", 1)),
    "3B": (("P", 2), ("N", 1)),
    "4C": (("P", 2), ("N", 2)),
    "1N": (("N", 1),),
    "2N": (("N", 2),),
    "1P": (("P", 1),),
}

_BONDING_PAIRS = frozenset({
    ("P", "N"), ("N", "P"),
    ("A", "A"),
    ("A", "P"), ("P", "A"),
    ("A", "N"), ("N", "A"),
})


@dataclass(frozen=True)
class CPAParameters:
    """Pure-component simplified CPA (sCPA) parameters in SI units.

    Parameters
    ----------
    a0 : float
        SRK attraction energy parameter [Pa*m^6/mol^2].
    b : float
        Covolume parameter [m^3/mol].
    c1 : float
        Soave-type alpha temperature parameter [-].
    epsilon : float, optional
        Association energy parameter [J/mol] (default 0.0).
    beta : float, optional
        Association volume parameter [-] (default 0.0).
    scheme : str or None, optional
        Association scheme name in :data:`CPA_SCHEMES`, or ``None`` for non-associating.
    Tc : float or None, optional
        Reference critical temperature [K] for the alpha function; falls back to
        ``Component.Tc`` when ``None``.
    """

    a0: float
    b: float
    c1: float
    epsilon: float = 0.0
    beta: float = 0.0
    scheme: str | None = None
    Tc: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.a0) and self.a0 > 0.0):
            raise ValueError(f"CPAParameters: a0 must be positive and finite, got {self.a0!r}")
        if not (math.isfinite(self.b) and self.b > 0.0):
            raise ValueError(f"CPAParameters: b must be positive and finite, got {self.b!r}")
        if not math.isfinite(self.c1):
            raise ValueError(f"CPAParameters: c1 must be finite, got {self.c1!r}")
        if not (math.isfinite(self.epsilon) and self.epsilon >= 0.0):
            raise ValueError(f"CPAParameters: epsilon must be non-negative and finite, got {self.epsilon!r}")
        if not (math.isfinite(self.beta) and self.beta >= 0.0):
            raise ValueError(f"CPAParameters: beta must be non-negative and finite, got {self.beta!r}")
        if self.scheme is not None and self.scheme not in CPA_SCHEMES:
            raise ValueError(f"CPAParameters: unknown association scheme {self.scheme!r}; "
                             f"expected one of {sorted(CPA_SCHEMES)} or None")
        if self.Tc is not None and not (math.isfinite(self.Tc) and self.Tc > 0.0):
            raise ValueError(f"CPAParameters: Tc must be positive and finite, got {self.Tc!r}")


@functools.lru_cache(maxsize=1)
def _cpa_table() -> dict[str, dict[str, Any]]:
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


def cpa_parameters(cas: str) -> CPAParameters | None:
    """Look up published sCPA parameters by CAS registry number.

    Returns ``None`` if ``cas`` is not present in ``data/cpa.json``.
    """
    row = _cpa_table().get(cas)
    if row is None:
        return None
    return CPAParameters(
        a0=float(row["a0"]),
        b=float(row["b"]),
        c1=float(row["c1"]),
        epsilon=float(row["epsilon"]),
        beta=float(row["beta"]),
        scheme=row["scheme"],
        Tc=None if row.get("Tc") is None else float(row["Tc"]),
    )


def _component_params(components: list) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str | None]
]:
    """Extract ``(a0, bi, c1, Tc, eps, beta, schemes)`` arrays, falling back to SRK."""
    n = len(components)
    a0 = np.empty(n, dtype=float)
    bi = np.empty(n, dtype=float)
    c1 = np.empty(n, dtype=float)
    Tc = np.empty(n, dtype=float)
    eps = np.zeros(n, dtype=float)
    beta = np.zeros(n, dtype=float)
    schemes: list[str | None] = [None] * n
    for i, c in enumerate(components):
        p = getattr(c, "cpa", None)
        if p is not None:
            a0[i] = p.a0
            bi[i] = p.b
            c1[i] = p.c1
            Tc[i] = c.Tc if p.Tc is None else p.Tc
            eps[i] = p.epsilon
            beta[i] = p.beta
            schemes[i] = p.scheme
        else:
            w = float(c.acentric_factor)
            tc = float(c.Tc)
            pc = float(c.Pc)
            a0[i] = OMEGA_A_SRK * (R * tc) ** 2 / pc
            bi[i] = OMEGA_B_SRK * R * tc / pc
            c1[i] = 0.48 + (1.574 - 0.176 * w) * w
            Tc[i] = tc
    return a0, bi, c1, Tc, eps, beta, schemes


def _lookup_cross_assoc(
    cross_assoc: dict | None,
    i: int,
    j: int,
    components: list,
) -> tuple[float | None, float] | None:
    if not cross_assoc:
        return None
    ci, cj = components[i], components[j]
    keys_i = (i, ci.cas, ci.name)
    keys_j = (j, cj.cas, cj.name)
    for ki in keys_i:
        if ki == "":
            continue
        for kj in keys_j:
            if kj == "":
                continue
            if (ki, kj) in cross_assoc:
                return cross_assoc[(ki, kj)]
            if (kj, ki) in cross_assoc:
                return cross_assoc[(kj, ki)]
    return None


def _build_association(
    T: float,
    x: np.ndarray,
    components: list,
    bi: np.ndarray,
    eps: np.ndarray,
    beta: np.ndarray,
    schemes: list[str | None],
    combining_rule: str,
    cross_assoc: dict | None,
    need_dT: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Build flattened site arrays and temperature-only ``Delta_tilde(T)`` (plus derivatives).

    Returns ``(comp_idx, mult, w, D0, D1, D2)``.
    """
    comp_list: list[int] = []
    kind_list: list[str] = []
    mult_list: list[int] = []
    for i, sch in enumerate(schemes):
        if sch is None:
            continue
        for kind, mult in CPA_SCHEMES[sch]:
            comp_list.append(i)
            kind_list.append(kind)
            mult_list.append(mult)

    m_tot = len(comp_list)
    comp_idx = np.asarray(comp_list, dtype=int)
    mult = np.asarray(mult_list, dtype=float)
    w = x[comp_idx] * mult if m_tot else np.zeros(0, dtype=float)
    if m_tot == 0:
        empty = np.zeros((0, 0), dtype=float)
        return comp_idx, mult, w, empty, (empty if need_dT else None), (empty if need_dT else None)

    D0 = np.zeros((m_tot, m_tot), dtype=float)
    D1 = np.zeros((m_tot, m_tot), dtype=float) if need_dT else None
    D2 = np.zeros((m_tot, m_tot), dtype=float) if need_dT else None

    T_f = float(T)
    T_j = Jet2(T_f, 1.0, 0.0)
    n = len(components)

    # Precompute pure d_ii(T) for ECR combining rule.
    pure_d: list[Jet2 | float] | None = None
    if combining_rule == "ECR":
        pure_d = []
        for i in range(n):
            if beta[i] > 0.0 and eps[i] > 0.0:
                if need_dT:
                    pure_d.append((bi[i] * beta[i]) * (jet_exp(eps[i] / (R * T_j)) - 1.0))
                else:
                    pure_d.append(float(bi[i] * beta[i] * (np.exp(eps[i] / (R * T_f)) - 1.0)))
            else:
                pure_d.append(Jet2(0.0, 0.0, 0.0) if need_dT else 0.0)

    # Compute component-pair interaction (d0, d1, d2) lazily / once per (i, j).
    pair_cache: dict[tuple[int, int], tuple[float, float, float]] = {}
    for a in range(m_tot):
        ia = comp_list[a]
        ka = kind_list[a]
        for b_idx in range(a, m_tot):
            kb = kind_list[b_idx]
            if (ka, kb) not in _BONDING_PAIRS:
                continue
            ib = comp_list[b_idx]
            key = (ia, ib) if ia <= ib else (ib, ia)
            if key not in pair_cache:
                i, j = key
                ov = None if i == j else _lookup_cross_assoc(cross_assoc, i, j, components)
                if i == j:
                    eps_ij, beta_ij, b_ij = float(eps[i]), float(beta[i]), float(bi[i])
                    use_ecr = False
                elif ov is not None:
                    eps_ov, beta_ov = ov
                    eps_ij = 0.5 * float(eps[i] + eps[j]) if eps_ov is None else float(eps_ov)
                    beta_ij = float(beta_ov)
                    b_ij = 0.5 * float(bi[i] + bi[j])
                    use_ecr = False
                elif combining_rule == "CR1":
                    eps_ij = 0.5 * float(eps[i] + eps[j])
                    beta_ij = math.sqrt(float(beta[i] * beta[j]))
                    b_ij = 0.5 * float(bi[i] + bi[j])
                    use_ecr = False
                else:  # ECR
                    use_ecr = True
                    eps_ij = beta_ij = b_ij = 0.0

                if use_ecr:
                    assert pure_d is not None
                    di, dj = pure_d[i], pure_d[j]
                    if need_dT:
                        if di.v > 0.0 and dj.v > 0.0:
                            d_j = jet_sqrt(di * dj)
                            pair_cache[key] = (float(d_j.v), float(d_j.d1), float(d_j.d2))
                        else:
                            pair_cache[key] = (0.0, 0.0, 0.0)
                    else:
                        if di > 0.0 and dj > 0.0:
                            pair_cache[key] = (math.sqrt(di * dj), 0.0, 0.0)
                        else:
                            pair_cache[key] = (0.0, 0.0, 0.0)
                else:
                    if beta_ij > 0.0 and eps_ij > 0.0:
                        if need_dT:
                            d_j = (b_ij * beta_ij) * (jet_exp(eps_ij / (R * T_j)) - 1.0)
                            pair_cache[key] = (float(d_j.v), float(d_j.d1), float(d_j.d2))
                        else:
                            d0 = float(b_ij * beta_ij * (np.exp(eps_ij / (R * T_f)) - 1.0))
                            pair_cache[key] = (d0, 0.0, 0.0)
                    else:
                        pair_cache[key] = (0.0, 0.0, 0.0)

            d0, d1, d2 = pair_cache[key]
            D0[a, b_idx] = D0[b_idx, a] = d0
            if need_dT:
                D1[a, b_idx] = D1[b_idx, a] = d1
                D2[a, b_idx] = D2[b_idx, a] = d2

    return comp_idx, mult, w, D0, D1, D2


def _solve_active_X(w_a: np.ndarray, KW: np.ndarray) -> np.ndarray:
    """Solve Wertheim's association equations via Michelsen (2006) modified Newton."""
    m = len(w_a)
    if m == 1:
        u = float(KW[0, 0] / w_a[0])
        return np.array([2.0 / (1.0 + math.sqrt(1.0 + 4.0 * u))], dtype=float)

    X = np.ones(m, dtype=float)
    for _ in range(2):
        X = w_a / (w_a + KW @ X)

    diag_idx = np.diag_indices(m)
    for _ in range(60):
        kx = KW @ X
        g = w_a * (1.0 / X - 1.0) - kx
        if float(np.max(np.abs(g * X / w_a))) < 1e-14:
            break
        H = KW.copy()
        H[diag_idx] += (w_a + kx) / X
        try:
            dX = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            X = w_a / (w_a + kx)
            continue

        q0 = float(w_a @ (np.log(X) - X + 1.0)) - 0.5 * float(X @ kx)
        neg = dX < 0.0
        alpha = 1.0
        if np.any(neg):
            alpha = min(1.0, float(np.min(-0.8 * X[neg] / dX[neg])))
        accepted = False
        for _ in range(20):
            X_new = X + alpha * dX
            kx_new = KW @ X_new
            q_new = float(w_a @ (np.log(X_new) - X_new + 1.0)) - 0.5 * float(X_new @ kx_new)
            if math.isfinite(q_new) and q_new >= q0 - 1e-14 * (abs(q0) + 1.0):
                X = X_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            X = w_a / (w_a + kx)
    return X


def _solve_association(
    v: float,
    b: float,
    w_a: np.ndarray,
    D0_a: np.ndarray,
    ww_a: np.ndarray,
    need_dX_dv: bool = True,
) -> tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None]:
    """Return ``(X_a, h, dX_dv, M_mat)`` on the active sites at molar volume ``v``."""
    denom = v - 0.475 * b
    KW = (D0_a / denom) * ww_a
    X = _solve_active_X(w_a, KW)
    h = float(w_a @ (1.0 - X))
    if not need_dX_dv:
        return X, h, None, None
    m = len(w_a)
    M_mat = KW.copy()
    M_mat[np.diag_indices(m)] += w_a / (X * X)
    r_v = (w_a * (1.0 - X) / X) / denom
    dX_dv = r_v / M_mat[0, 0] if m == 1 else np.linalg.solve(M_mat, r_v)
    return X, h, dX_dv, M_mat


def _pressure_and_dPdv(
    v: float,
    T: float,
    a: float,
    b: float,
    w_a: np.ndarray,
    D0_a: np.ndarray,
    ww_a: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return ``(P, dPdv, dPdv_srk, dPdv_ass)`` at molar volume ``v``."""
    den = v * (v + b)
    P_srk = R * T / (v - b) - a / den
    dPdv_srk = -R * T / (v - b) ** 2 + a * (2.0 * v + b) / (den * den)
    denom = v - 0.475 * b
    X, h, dX_dv, _ = _solve_association(v, b, w_a, D0_a, ww_a, need_dX_dv=True)
    P_ass = -0.5 * R * T * h / denom
    dPdv_ass = 0.5 * R * T * (h / (denom * denom) + float(w_a @ dX_dv) / denom)
    return P_srk + P_ass, dPdv_srk + dPdv_ass, dPdv_srk, dPdv_ass


def _eval_xi(xi: float, P_spec: float, T: float, a: float, b: float,
             w_a: np.ndarray, D0_a: np.ndarray, ww_a: np.ndarray) -> tuple[float, float]:
    """Return ``(f(xi), df(xi))`` where ``xi = b / v``, ``f = P - P_spec``, ``df = dP/dxi``."""
    v = b / xi
    P, dPdv, _, _ = _pressure_and_dPdv(v, T, a, b, w_a, D0_a, ww_a)
    return P - P_spec, -(v * v / b) * dPdv


def _find_liquid_root(
    P_spec: float,
    T: float,
    a: float,
    b: float,
    w_a: np.ndarray,
    D0_a: np.ndarray,
    ww_a: np.ndarray,
) -> float | None:
    """Safeguarded Newton solver for the liquid root in ``xi = b / v in (0, 1)``."""
    hi = 0.85
    for _ in range(40):
        f_hi, df_hi = _eval_xi(hi, P_spec, T, a, b, w_a, D0_a, ww_a)
        if f_hi > 0.0 and df_hi > 0.0:
            break
        hi = 0.5 * (hi + 1.0)
    else:
        return None

    lo = 0.0
    xi = hi
    tol_f = 1e-12 * max(P_spec, 1.0)
    for _ in range(80):
        f, df = _eval_xi(xi, P_spec, T, a, b, w_a, D0_a, ww_a)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(xi, 1.0)):
            return xi
        if df > 0.0:
            if f > 0.0:
                hi = min(hi, xi)
            else:
                lo = max(lo, xi)
            step = f / df
            cand = xi - step
            if lo > 0.0:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            else:
                if not (0.0 < cand < hi):
                    cand = 0.5 * xi
            if abs(cand - xi) <= 1e-14 * max(xi, 1.0):
                return cand
            xi = cand
        else:
            if f < 0.0:
                lo = max(lo, xi)
                xi = 0.5 * (lo + hi)
            else:
                # Find the liquid spinodal (df == 0) in [xi, hi].
                def df_fn(z: float) -> float:
                    return _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[1]

                try:
                    xi_spin = brentq(df_fn, xi, hi, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                f_spin = _eval_xi(xi_spin, P_spec, T, a, b, w_a, D0_a, ww_a)[0]
                if f_spin > 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[0],
                    xi_spin, hi, xtol=1e-13, rtol=1e-13,
                ))
    return xi


def _find_vapor_root(
    P_spec: float,
    T: float,
    a: float,
    b: float,
    w_a: np.ndarray,
    D0_a: np.ndarray,
    ww_a: np.ndarray,
    xi_max: float,
) -> float | None:
    """Safeguarded Newton solver for the vapor root in ``xi = b / v in (0, xi_max)``."""
    lo = 0.0
    hi = xi_max
    xi = min(max(b * P_spec / (R * T), 1e-15), 0.5 * xi_max)
    tol_f = 1e-12 * max(P_spec, 1.0)
    for _ in range(80):
        f, df = _eval_xi(xi, P_spec, T, a, b, w_a, D0_a, ww_a)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(xi, 1.0)):
            return xi
        if df > 0.0:
            if f < 0.0:
                lo = max(lo, xi)
            else:
                hi = min(hi, xi)
            cand = xi - f / df
            if hi == xi_max:
                if not (lo < cand <= 0.5 * (xi + hi)):
                    cand = 0.5 * (xi + hi)
            else:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            if abs(cand - xi) <= 1e-14 * max(xi, 1.0):
                return cand
            xi = cand
        else:
            if f > 0.0:
                hi = min(hi, xi)
                xi = 0.5 * (lo + hi)
            else:
                left = max(lo, 1e-14 * xi)

                def df_fn(z: float) -> float:
                    return _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[1]

                try:
                    xi_spin = brentq(df_fn, left, xi, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                f_spin = _eval_xi(xi_spin, P_spec, T, a, b, w_a, D0_a, ww_a)[0]
                if f_spin < 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[0],
                    lo, xi_spin, xtol=1e-13, rtol=1e-13,
                ))
    return xi


def _solve_roots_xi(
    P_spec: float,
    T: float,
    a: float,
    b: float,
    w_a: np.ndarray,
    D0_a: np.ndarray,
    ww_a: np.ndarray,
) -> tuple[float, float]:
    """Return ``(z_liq, z_vap)`` with ``z_liq <= z_vap`` for an associating state."""
    xi_L = _find_liquid_root(P_spec, T, a, b, w_a, D0_a, ww_a)
    xi_max = xi_L if xi_L is not None else 0.999999
    xi_V = _find_vapor_root(P_spec, T, a, b, w_a, D0_a, ww_a, xi_max)

    # Extra safeguard: verify we did not skip a narrow spinodal loop below xi_L.
    if xi_L is not None and (xi_V is None or abs(xi_V - xi_L) <= 1e-9 * max(xi_L, 1.0)):
        xi_mid = 0.5 * xi_L
        if xi_mid > 0.0:
            _, df_mid = _eval_xi(xi_mid, P_spec, T, a, b, w_a, D0_a, ww_a)
            if df_mid <= 0.0:
                left = 1e-14 * xi_mid

                def df_fn(z: float) -> float:
                    return _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[1]

                try:
                    xi_spin = brentq(df_fn, left, xi_mid, xtol=1e-12, rtol=1e-12)
                    f_spin = _eval_xi(xi_spin, P_spec, T, a, b, w_a, D0_a, ww_a)[0]
                    if f_spin >= 0.0:
                        xi_V = float(brentq(
                            lambda z: _eval_xi(z, P_spec, T, a, b, w_a, D0_a, ww_a)[0],
                            0.0, xi_spin, xtol=1e-13, rtol=1e-13,
                        ))
                except ValueError:
                    pass

    if xi_L is None:
        xi_L = xi_V
    if xi_V is None:
        xi_V = xi_L
    if xi_L is None or xi_V is None:
        raise ValueError(f"CPA: failed to find volume root at T={T} K, P={P_spec} Pa")

    z_liq = P_spec * (b / xi_L) / (R * T)
    z_vap = P_spec * (b / xi_V) / (R * T)
    if z_liq > z_vap:
        z_liq, z_vap = z_vap, z_liq
    return float(z_liq), float(z_vap)


def _evaluate_cpa(
    mixture: Mixture,
    thermo: ThermoModel,
    *,
    combining_rule: str = "CR1",
    cross_assoc: dict | None = None,
) -> tuple[float, float, np.ndarray, float, dict, np.ndarray, np.ndarray, np.ndarray]:
    """Full sCPA evaluation returning ``(z_liq, z_vap, phi, HR, props, comp_idx, mult, X_all)``."""
    T = float(mixture.temperature)
    P_spec = float(mixture.pressure)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"CPA: temperature must be positive and finite, got {T!r}")
    if not (math.isfinite(P_spec) and P_spec > 0.0):
        raise ValueError(f"CPA: pressure must be positive and finite, got {P_spec!r}")

    components = mixture.components
    x = np.asarray(mixture.mole_fraction, dtype=float)
    bip = mixture.bip
    a0, bi, c1, Tc, eps, beta, schemes = _component_params(components)
    alpha = soave_alpha(c1, Tc)
    need_dT = thermo.residual_switch == 1

    b = float(x @ bi)
    if not need_dT:
        ai = a0 * alpha(T)
        k = bip.eos_cons + bip.eos_tdep * T
        kij_sym = 0.5 * (k + k.T)
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - kij_sym)
        a = float(x @ aij @ x)
        a_jet = None
    else:
        ai_jet = a0 * alpha._dT(T)
        k0 = 0.5 * (bip.eos_cons + bip.eos_cons.T)
        k1 = 0.5 * (bip.eos_tdep + bip.eos_tdep.T)
        kij_jet = Jet2(k0 + k1 * T, k1, 0.0)
        aij_jet = jet_sqrt(jet_outer(ai_jet, ai_jet)) * (1.0 - kij_jet)
        a_jet = (x @ aij_jet @ x).as_float()
        aij = aij_jet.v
        a = float(a_jet.v)

    comp_idx, mult, w, D0, D1, D2 = _build_association(
        T, x, components, bi, eps, beta, schemes, combining_rule, cross_assoc, need_dT,
    )
    m_tot = len(w)
    active = w > 0.0
    has_active_assoc = (
        m_tot > 0
        and bool(np.any(active))
        and bool(np.any(D0[np.ix_(active, active)] > 0.0))
    )

    if not has_active_assoc:
        A, B = a * P_spec / (R * T) ** 2, b * P_spec / (R * T)
        c = coefficients(A, B, SRK.u, SRK.w)
        z_liq, z_vap = select_z_roots(np.roots([1.0, *c]), B)
        if z_liq < z_vap:
            z = float(polish(z_liq, *c))
            z_liq = z if B < z < z_vap else z_liq
        Z = z_liq if thermo.phase == 1 else z_vap
        v = Z * R * T / P_spec
        X_all = np.ones(m_tot, dtype=float)
        h = 0.0
        X_a = None
        dX_dv = None
        M_mat = None
        w_a = None
        D0_a = None
        D1_a = None
        D2_a = None
    else:
        w_a = w[active]
        D0_a = D0[np.ix_(active, active)]
        ww_a = np.outer(w_a, w_a)
        z_liq, z_vap = _solve_roots_xi(P_spec, T, a, b, w_a, D0_a, ww_a)
        Z = z_liq if thermo.phase == 1 else z_vap
        v = Z * R * T / P_spec
        X_a, h, dX_dv, M_mat = _solve_association(v, b, w_a, D0_a, ww_a, need_dX_dv=need_dT)
        X_all = np.ones(m_tot, dtype=float)
        X_all[active] = X_a
        if np.any(~active):
            denom = v - 0.475 * b
            X_all[~active] = 1.0 / (1.0 + (D0[np.ix_(~active, active)] / denom) @ (w_a * X_a))
        D1_a = D1[np.ix_(active, active)] if need_dT else None
        D2_a = D2[np.ix_(active, active)] if need_dT else None

    fugacity = np.zeros(len(components), dtype=float)
    if thermo.fugacity_switch == 1:
        ln1pbv = math.log(1.0 + b / v)
        if a != 0.0:
            da_dn = 2.0 * (aij @ x)
            ln_phi_srk = (
                -math.log(1.0 - b / v)
                + bi / (v - b)
                - (a / (R * T * b)) * ((da_dn / a - bi / b) * ln1pbv + bi / (v + b))
            )
        else:
            ln_phi_srk = -math.log(1.0 - b / v) + bi / (v - b)

        if has_active_assoc:
            site_term = np.zeros(len(components), dtype=float)
            np.add.at(site_term, comp_idx, mult * np.log(X_all))
            ln_phi_ass = site_term - 0.5 * (0.475 * bi / (v - 0.475 * b)) * h
        else:
            ln_phi_ass = 0.0

        fugacity = np.exp(ln_phi_srk + ln_phi_ass - math.log(Z))

    if not need_dT:
        props = dict.fromkeys(PROPERTIES, float("nan"))
        return z_liq, z_vap, fugacity, props["HR"], props, comp_idx, mult, X_all

    # Exact residual properties from F = F_srk + F_ass and its temperature/volume derivatives.
    T_j = Jet2(T, 1.0, 0.0)
    ln1pbv = math.log(1.0 + b / v)
    alpha_srk = a_jet / (R * T_j * b)
    F_srk = -math.log(1.0 - b / v) - float(alpha_srk.v) * ln1pbv
    F_srk_T = -float(alpha_srk.d1) * ln1pbv
    F_srk_TT = -float(alpha_srk.d2) * ln1pbv
    den = v * (v + b)
    dPdT_srk = R / (v - b) - float(a_jet.d1) / den
    dPdv_srk = -R * T / (v - b) ** 2 + a * (2.0 * v + b) / (den * den)

    if has_active_assoc:
        denom = v - 0.475 * b
        ww_a = np.outer(w_a, w_a)
        KW_T = (D1_a / denom) * ww_a
        KW_TT = (D2_a / denom) * ww_a
        r_T = -(KW_T @ X_a)
        m_act = len(w_a)
        dX_dT = r_T / M_mat[0, 0] if m_act == 1 else np.linalg.solve(M_mat, r_T)
        F_ass = float(w_a @ (np.log(X_a) - 0.5 * X_a + 0.5))
        F_ass_T = -0.5 * float(X_a @ (KW_T @ X_a))
        F_ass_TT = -0.5 * float(X_a @ (KW_TT @ X_a)) + float(r_T @ dX_dT)
        dPdT_ass = -0.5 * R * h / denom + 0.5 * R * T * float(w_a @ dX_dT) / denom
        dPdv_ass = 0.5 * R * T * (h / (denom * denom) + float(w_a @ dX_dv) / denom)
    else:
        F_ass = F_ass_T = F_ass_TT = dPdT_ass = dPdv_ass = 0.0

    F = F_srk + F_ass
    F_T = F_srk_T + F_ass_T
    F_TT = F_srk_TT + F_ass_TT
    dPdT = dPdT_srk + dPdT_ass
    dPdv = dPdv_srk + dPdv_ass

    HR = -R * T * T * F_T + R * T * (Z - 1.0)
    SR = -R * (F + T * F_T) + R * math.log(Z)
    GR = HR - T * SR
    VR = R * T * (Z - 1.0) / P_spec
    Cv_R = -R * T * (2.0 * F_T + T * F_TT)
    Cp_R = Cv_R - T * dPdT * dPdT / dPdv - R
    props = {
        "HR": HR, "SR": SR, "GR": GR, "VR": VR,
        "Cp_R": Cp_R, "Cv_R": Cv_R, "dP_dT": dPdT, "dP_dv": dPdv,
    }
    return z_liq, z_vap, fugacity, HR, props, comp_idx, mult, X_all


def cpa_model(
    *,
    combining_rule: str = "CR1",
    cross_assoc: dict | None = None,
) -> Callable[[Mixture, ThermoModel], tuple[float, float, np.ndarray, float, dict]]:
    """Build a simplified CPA (sCPA) equation-of-state function.

    Parameters
    ----------
    combining_rule : {"CR1", "ECR"}
        Cross-association combining rule (default ``"CR1"``).
    cross_assoc : dict, optional
        Optional per-pair overrides ``{(key_i, key_j): (epsilon_ij, beta_ij)}``,
        where keys may be integer component indices, CAS numbers, or component names
        (order-independent). ``epsilon_ij=None`` uses the arithmetic mean.

    Returns
    -------
    Callable
        EOS function with signature ``(mixture, thermo) -> (z_liq, z_vap, fugacity, HR, props)``.
    """
    if combining_rule not in ("CR1", "ECR"):
        raise ValueError(f"cpa_model: unknown combining_rule {combining_rule!r}; expected 'CR1' or 'ECR'")

    overrides = dict(cross_assoc) if cross_assoc is not None else None

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> tuple[float, float, np.ndarray, float, dict]:
        """Simplified Cubic Plus Association (sCPA) equation of state."""
        return _evaluate_cpa(
            mixture, thermo, combining_rule=combining_rule, cross_assoc=overrides,
        )[:5]

    eos.__name__ = f"cpa_{combining_rule.lower()}"
    eos.combining_rule = combining_rule
    eos.cross_assoc = overrides
    return eos


#: Default simplified CPA (sCPA) equation of state using the CR-1 combining rule.
cpaeos = cpa_model()


def cpa_monomer_fraction(
    mixture: Mixture,
    thermo: ThermoModel | None = None,
    phase: int | None = None,
    *,
    combining_rule: str = "CR1",
    cross_assoc: dict | None = None,
) -> np.ndarray:
    """Fraction of each component's molecules that are unbonded (monomers).

    For a component with association sites ``(kind, mult)``, returns
    ``prod_k X_k ** mult_k``; non-associating components return ``1.0``.
    If ``thermo`` is provided and its ``eos`` carries ``combining_rule`` /
    ``cross_assoc`` attributes (as returned by :func:`cpa_model`), those are used
    when not overridden.
    """
    if thermo is not None:
        eos_fn = thermo.eos
        if combining_rule == "CR1" and hasattr(eos_fn, "combining_rule"):
            combining_rule = eos_fn.combining_rule
        if cross_assoc is None and hasattr(eos_fn, "cross_assoc"):
            cross_assoc = eos_fn.cross_assoc
        ph = phase if phase is not None else thermo.phase
    else:
        ph = phase if phase is not None else 1

    th = ThermoModel(eos=cpaeos, phase=ph, fugacity_switch=0, residual_switch=0)
    _, _, _, _, _, comp_idx, mult, X_all = _evaluate_cpa(
        mixture, th, combining_rule=combining_rule, cross_assoc=cross_assoc,
    )
    x_mono = np.ones(len(mixture.components), dtype=float)
    for k in range(len(comp_idx)):
        x_mono[comp_idx[k]] *= X_all[k] ** mult[k]
    return x_mono
