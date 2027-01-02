"""Core PC(P)-SAFT Helmholtz energy, density root solvers, and EOS entry points."""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any, Callable, Sequence
import warnings

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R
from pvttool._jet import Jet2, jet_exp, jet_log
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import Phase, ThermoModel
from pvttool.eos._association import BONDING_PAIRS, lookup_cross_assoc, solve_spd, solve_unbonded
from pvttool.eos._roots import DensityRootError
from pvttool.eos.result import EOSResult

from .gc import _component_gc_groups, _fill_gc_kij, gc_pcsaft_parameters
from .parameters import (
    GCPCSAFTParameters,
    PCSAFTParameters,
    _MAX_ETA,
    _NEWTON_TOL,
    _PI,
    _PI_6,
    _RHO_CONV,
)
from .polar import _Polar, build_polar_terms

# ---------------------------------------------------------------------------
# Universal dispersion constants (Gross & Sadowski 2001)
# ---------------------------------------------------------------------------

_A0 = (
    0.91056314451539,
    0.63612814494991,
    2.68613478913903,
    -26.5473624914884,
    97.7592087835073,
    -159.591540865600,
    91.2977740839123,
)
_A1 = (
    -0.30840169182720,
    0.18605311591713,
    -2.50300472586548,
    21.4197936296668,
    -65.2558853303492,
    83.3186804808856,
    -33.7469229297323,
)
_A2 = (
    -0.09061483509767,
    0.45278428063920,
    0.59627007280101,
    -1.72418291311787,
    -4.13021125311661,
    13.7766318697211,
    -8.67284703679646,
)
_B0 = (
    0.72409469413165,
    2.23827918609380,
    -4.00258494846342,
    -21.00357681484648,
    26.8556413626615,
    206.5513384066188,
    -355.60235612207947,
)
_B1 = (
    -0.57554980753450,
    0.69950955214436,
    3.89256733895307,
    -17.21547164777212,
    192.6722644652495,
    -161.8264616487648,
    -165.2076934555607,
)
_B2 = (
    0.09768831158356,
    -0.25575749816100,
    -9.15585615297321,
    20.64207597439724,
    -38.80443005206285,
    93.6267740770146,
    -29.66690558514725,
)

_A = np.array([_A0, _A1, _A2])
_B = np.array([_B0, _B1, _B2])

#: ``1 / (eta (1 - eta)^2) + ln(1 - eta) / eta^2`` as a power series, for eta below ``_ETA_SERIES``.
_PSI = [n * (n + 2.0) / (n + 1.0) for n in range(1, 8)]
_ETA_SERIES = 1e-4


# ---------------------------------------------------------------------------
# Internal prepared mixture parameters
# ---------------------------------------------------------------------------

class _MixturePars:
    """The parameters of a mixture that depend neither on its state nor on its composition.

    ``cross`` has the cross-association overrides ``((i, j), (epsilon_k_ab or None, kappa_ab))``.
    Instances are shared between calls (:func:`_mixture_pars`): do not change them.
    """

    __slots__ = ("n", "m", "sigma", "eps_k", "sig3_ij", "e_k_ij", "k0", "k1", "polar",
                 "site_comp", "site_mult", "site_map", "site_eps", "site_vol", "has_assoc")

    def __init__(
        self,
        params_list: Sequence[PCSAFTParameters],
        k0: np.ndarray,
        k1: np.ndarray,
        dq_variant: str,
        cross: tuple = (),
    ) -> None:
        self.n = len(params_list)
        self.m = np.array([p.m for p in params_list], dtype=float)
        self.sigma = np.array([p.sigma for p in params_list], dtype=float)
        self.eps_k = np.array([p.epsilon_k for p in params_list], dtype=float)
        sigma_ij = 0.5 * (self.sigma[:, None] + self.sigma[None, :])
        self.sig3_ij = sigma_ij**3
        self.e_k_ij = np.sqrt(np.outer(self.eps_k, self.eps_k))
        self.k0 = k0
        self.k1 = k1
        self.polar: list[_Polar] = build_polar_terms(params_list, self.m, self.sigma, sigma_ij, self.e_k_ij, dq_variant)
        self._set_sites(params_list, dict(cross))

    def _set_sites(self, params_list, cross) -> None:
        sites = [(i, *site) for i, p in enumerate(params_list) for site in p.resolved_sites()]
        # Where every P site has as many N sites next to it, the two have the same unbonded fraction.
        # They are then one kind of site, "PN", half of which bonds with each half of another.
        count: dict[tuple, float] = {}
        for i, kind, mult, eps, kap in sites:
            count[i, eps, kap] = count.get((i, eps, kap), 0.0) + mult * {"P": 1, "N": -1, "A": 0}[kind]
        merge = not any(count.values())
        merged: dict[tuple, float] = {}
        keys = []
        for i, kind, mult, eps, kap in sites:
            key = (i, "PN" if merge and kind != "A" else kind, eps, kap)
            merged[key] = merged.get(key, 0.0) + mult
            keys.append(key)
        order = list(merged)
        self.site_map = np.array([order.index(k) for k in keys], dtype=int)  # from resolved_sites()
        self.site_comp = np.array([k[0] for k in order], dtype=int)
        self.site_mult = np.array(list(merged.values()), dtype=float)

        # Bond strength: site_vol * (exp(site_eps / T) - 1) * g_hs
        m = len(order)
        self.site_eps = np.zeros((m, m))
        self.site_vol = np.zeros((m, m))
        for a, (i, kind_a, eps_a, kap_a) in enumerate(order):
            for b, (j, kind_b, eps_b, kap_b) in enumerate(order):
                share = 0.5 if kind_a == kind_b == "PN" else float(
                    "PN" in (kind_a, kind_b) or (kind_a, kind_b) in BONDING_PAIRS)
                eps, kap = 0.5 * (eps_a + eps_b), math.sqrt(kap_a * kap_b)
                override = cross.get((min(i, j), max(i, j))) if i != j else None
                if override is not None:
                    eps, kap = (eps if override[0] is None else override[0]), override[1]
                if eps <= 0.0 or kap <= 0.0:
                    eps = 0.0
                    kap = 0.0
                self.site_eps[a, b] = eps
                self.site_vol[a, b] = share * kap * (self.sigma[i] * self.sigma[j]) ** 1.5
        self.has_assoc = bool(np.any(self.site_vol))


@functools.lru_cache(maxsize=256)
def _cached_pars(params: tuple, k0: bytes, k1: bytes, dq_variant: str, cross: tuple) -> _MixturePars:
    shape = (len(params), len(params))
    return _MixturePars(params, np.frombuffer(k0).reshape(shape), np.frombuffer(k1).reshape(shape),
                        dq_variant, cross)


def _mixture_pars(params_list, k0, k1, dq_variant, components, cross_assoc) -> _MixturePars:
    """:class:`_MixturePars`, from the cache if the same mixture has been seen before."""
    cross = []
    if cross_assoc:
        for i, j in itertools.combinations(range(len(components)), 2):
            found = lookup_cross_assoc(cross_assoc, i, j, components)
            if found is not None:
                eps, kap = found
                cross.append(((i, j), (None if eps is None else float(eps), float(kap))))
    return _cached_pars(tuple(params_list), k0.tobytes(), k1.tobytes(), dq_variant, tuple(cross))


# ---------------------------------------------------------------------------
# Helmholtz energy density Phi = A^res / (V * k_B * T) [A^-3]
# ---------------------------------------------------------------------------

def _dispersion_sums(pars: _MixturePars, x: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
    """``m_i sum_j x_j m_j sigma_ij^3 e_ij^p`` for ``p`` = 1 and 2, with ``e_ij = eps_ij / (k_B T)``."""
    e = pars.e_k_ij * (1.0 - pars.k0 - pars.k1 * T) / T
    w = pars.sig3_ij * e
    xm = x * pars.m
    return pars.m * (w @ xm), pars.m * ((w * e) @ xm)


def _chain_coefs(m_bar: float) -> tuple[np.ndarray, np.ndarray]:
    """The coefficients of eta^k in the dispersion integrals I1 and I2."""
    f1 = (m_bar - 1.0) / m_bar
    f2 = f1 * (m_bar - 2.0) / m_bar
    return _A[0] + f1 * _A[1] + f2 * _A[2], _B[0] + f1 * _B[1] + f2 * _B[2]


def _phi_nonassoc(T: Any, rho: Any, x: np.ndarray, pars: _MixturePars) -> Any:
    """``Phi`` without association, for ``T`` and ``rho`` that are floats or :class:`Jet2`.

    The derivatives with respect to temperature come from here.  Those with respect to density and
    composition are in :class:`_Isotherm`, in closed form.
    """
    exp = lambda u: jet_exp(u) if isinstance(u, Jet2) else math.exp(u)
    log = lambda u: jet_log(u) if isinstance(u, Jet2) else math.log(u)
    t_inv = 1.0 / T
    xm = (x * pars.m).tolist()
    d = [s * (1.0 - 0.12 * exp(-3.0 * e * t_inv)) for s, e in zip(pars.sigma.tolist(), pars.eps_k.tolist())]
    z0, z1, z2, eta = (_PI_6 * rho * sum(w * f for w, f in zip(xm, fs)) for fs in (
        [1.0] * pars.n, d, [di * di for di in d], [di * di * di for di in d]))
    u = 1.0 / (1.0 - eta)
    log_u = log(u)

    if (eta.v if isinstance(eta, Jet2) else eta) < _ETA_SERIES:
        psi = sum(c * p for c, p in zip(_PSI, _powers(eta, len(_PSI))))
    else:
        psi = u * u / eta - log_u / (eta * eta)
    phi = (3.0 * z1 * z2 * u + z2 * z2 * z2 * psi + z0 * log_u) / _PI_6

    for xi, mi, di in zip(x.tolist(), pars.m.tolist(), d):
        w = di * z2 * u
        phi = phi - (xi * (mi - 1.0)) * rho * log(u * (1.0 + 1.5 * w + 0.5 * w * w))

    m_bar = sum(xm) / float(x.sum())
    eta_k = _powers(eta, 7)
    a, b = _chain_coefs(m_bar)
    i1, i2 = (sum(c * p for c, p in zip(co.tolist(), eta_k)) for co in (a, b))
    w = (1.0 - eta) * (2.0 - eta)
    c1 = 1.0 / (1.0 + m_bar * (8.0 - 2.0 * eta) * eta * u * u * u * u
                + (1.0 - m_bar) * eta * (20.0 - eta * (27.0 - eta * (12.0 - 2.0 * eta))) / (w * w))
    # eps_ij (1 - k0 - k1 T) / T, summed over the pairs: polynomials in 1 / T
    pair = np.outer(xm, xm) * pars.sig3_ij
    e0, e1 = pars.e_k_ij * (1.0 - pars.k0), -pars.e_k_ij * pars.k1
    s1 = float((pair * e1).sum()) + t_inv * float((pair * e0).sum())
    s2 = float((pair * e1 * e1).sum()) + t_inv * (
        2.0 * float((pair * e0 * e1).sum()) + t_inv * float((pair * e0 * e0).sum()))
    phi = phi - _PI * rho * rho * (2.0 * i1 * s1 + m_bar * c1 * i2 * s2)

    for term in pars.polar:
        xp = x[term.idx]
        xx = np.outer(xp, xp).ravel()
        a2, b2 = (xp @ (xp @ t) for t in (term.a2, term.b2))
        if not np.any(a2):
            continue
        c3 = xp @ (xx @ term.c3)
        p2 = sum((ca + cb * t_inv) * p for ca, cb, p in zip(a2.tolist(), b2.tolist(), eta_k))
        p3 = rho * t_inv * sum(c * p for c, p in zip(c3.tolist(), eta_k))
        phi = phi + (rho * t_inv) * (rho * t_inv) * p2 * p2 / (p2 - p3)
    return phi


def _powers(u: Any, n: int) -> list:
    """``[1, u, ..., u^(n-1)]``."""
    out = [1.0]
    for _ in range(n - 1):
        out.append(out[-1] * u)
    return out


def _poly(coefs: list[float], t: float) -> tuple[float, float, float]:
    """A polynomial and its first two derivatives."""
    p = p1 = p2 = 0.0
    for c in reversed(coefs):
        p2 = p2 * t + p1
        p1 = p1 * t + p
        p = p * t + c
    return p, p1, 2.0 * p2


def _contact(t: float, r: float, u: float, c3: float) -> tuple[float, float, float]:
    """The hard-sphere contact value ``u + 1.5 t r u^2 + 0.5 (t r)^2 u^3`` with ``u = 1 / (1 - c3 r)``,
    and its first two derivatives with respect to ``r``."""
    w, e = t * r, c3 * r
    u2 = u * u
    u3 = u2 * u
    g = u + 1.5 * w * u2 + 0.5 * w * w * u3
    g1 = c3 * u2 + 1.5 * t * (u2 + 2.0 * e * u3) + 0.5 * t * w * (2.0 * u3 + 3.0 * e * u2 * u2)
    g2 = (2.0 * c3 * c3 * u3 + 1.5 * t * c3 * (4.0 * u3 + 6.0 * e * u2 * u2)
          + t * t * (u3 + 6.0 * e * u2 * u2 * (1.0 + e * u)))
    return g, g1, g2


class _Isotherm:
    """``Phi`` of a mixture at fixed temperature and composition, as a function of the density.

    All that depends on temperature and composition is computed once, here, so that the search for the
    density needs only arithmetic on floats.
    """

    def __init__(self, T: float, x: np.ndarray, pars: _MixturePars) -> None:
        self.T, self.x, self.pars = T, x, pars
        m = pars.m
        self.d = d = pars.sigma * (1.0 - 0.12 * np.exp(-3.0 * pars.eps_k / T))
        xm = x * m
        #: zeta_k = c[k] * rho; the packing fraction is zeta_3
        self.c = tuple(_PI_6 * float(xm @ d**k) for k in range(4))
        self.eta_factor = self.c[3]
        self.chain = [(w, t) for w, t in zip((x * (m - 1.0)).tolist(), (d * self.c[2]).tolist()) if w]

        self.m_bar = m_bar = float(xm.sum()) / float(x.sum())
        self.s1, self.s2 = _dispersion_sums(pars, x, T)
        self.a, self.b = _chain_coefs(m_bar)
        self.disp1 = (2.0 * float(x @ self.s1) * self.a).tolist()
        self.disp2 = (m_bar * float(x @ self.s2) * self.b).tolist()

        # Per polar term: the coefficients of eta^k in p2 / rho^2 and p3 / rho^3, and their gradients
        self.polar = []
        for term in pars.polar:
            xp = x[term.idx]
            g2 = (xp @ (term.a2 + term.b2 / T)) / T**2
            g3 = (np.outer(xp, xp).ravel() @ term.c3) / T**3
            self.polar.append((term.idx, (xp @ g2).tolist(), (xp @ g3).tolist(), g2, g3))

        self.pairs: list[tuple[int, int, float, float]] = []
        self.X: list[float] | None = None
        if pars.has_assoc:
            comp = pars.site_comp
            w = x[comp] * pars.site_mult
            self.active = np.flatnonzero(w > 0.0)
            self.w = w[self.active].tolist()
            ds = d[comp]
            self.t_sites = 2.0 * self.c[2] * np.outer(ds, ds) / (ds[:, None] + ds)
            self.bond = pars.site_vol * np.expm1(pars.site_eps / T)
            t, bond = self.t_sites.tolist(), self.bond.tolist()
            act = self.active.tolist()
            for a, i in enumerate(act):
                for b, j in enumerate(act[:a + 1]):
                    if bond[i][j]:
                        self.pairs.append((a, b, t[i][j], self.w[a] * self.w[b] * bond[i][j]))

    def association(self, rho: float) -> tuple[float, float, float, list, list]:
        """``Phi`` of association and its first two derivatives with respect to the density, the
        derivatives of the unbonded fractions ``X``, and the matrix ``M`` of their equations.

        ``X`` itself is left in ``self.X``, from where the next density starts."""
        w, m = self.w, len(self.w)
        u = 1.0 / (1.0 - self.c[3] * rho)
        K, K1, K2 = ([[0.0] * m for _ in w] for _ in range(3))
        r2 = rho * rho
        for a, b, t, k in self.pairs:
            g, g1, g2 = _contact(t, rho, u, self.c[3])
            K[a][b] = K[b][a] = k * r2 * g
            K1[a][b] = K1[b][a] = k * (2.0 * rho * g + r2 * g1)
            K2[a][b] = K2[b][a] = k * (2.0 * g + 4.0 * rho * g1 + r2 * g2)
        self.X = X = solve_unbonded([rho * wi for wi in w], K, self.X)
        res = []
        phi = phi_r = phi_rr = 0.0
        for a in range(m):
            k1x = k2x = 0.0
            for k1, k2, xb in zip(K1[a], K2[a], X):
                k1x += k1 * xb
                k2x += k2 * xb
            xa, wa, lx = X[a], w[a], math.log(X[a])
            res.append(wa * (1.0 / xa - 1.0) - k1x)
            phi += rho * wa * (lx - 0.5 * xa + 0.5)
            phi_r += wa * (lx - xa + 1.0) - 0.5 * xa * k1x
            phi_rr -= 0.5 * xa * k2x
            K[a][a] += rho * wa / (xa * xa)
        dX = solve_spd(K, res)
        phi_rr += sum(r * dx for r, dx in zip(res, dX))
        return phi, phi_r, phi_rr, dX, K

    def phi(self, rho: float) -> tuple[float, float, float]:
        """``Phi`` and its first two derivatives with respect to the density."""
        c0, c1, c2, c3 = self.c
        r2 = rho * rho
        eta = c3 * rho
        u = 1.0 / (1.0 - eta)
        u2 = u * u
        log_u = math.log(u)

        # Hard spheres, with rho^3 psi(eta)
        psi, psi1, psi2 = _psi(eta, u, log_u)
        h = c2 * c2 * c2
        phi = 3.0 * c1 * c2 * r2 * u + h * r2 * rho * psi + c0 * rho * log_u
        phi_r = (3.0 * c1 * c2 * rho * u * (2.0 + eta * u) + h * r2 * (3.0 * psi + eta * psi1)
                 + c0 * (log_u + eta * u))
        phi_rr = (6.0 * c1 * c2 * u * (1.0 + 2.0 * eta * u + eta * eta * u2)
                  + h * rho * (6.0 * psi + 6.0 * eta * psi1 + eta * eta * psi2)
                  + c0 * c3 * u * (2.0 + eta * u))
        phi, phi_r, phi_rr = phi / _PI_6, phi_r / _PI_6, phi_rr / _PI_6

        for w, t in self.chain:
            g, g1, g2 = _contact(t, rho, u, c3)
            l1 = g1 / g
            lg = math.log(g)
            phi -= w * rho * lg
            phi_r -= w * (lg + rho * l1)
            phi_rr -= w * (2.0 * l1 + rho * (g2 / g - l1 * l1))

        # Dispersion: rho^2 f(eta)
        i1, i1_1, i1_2 = _poly(self.disp1, eta)
        i2, i2_1, i2_2 = _poly(self.disp2, eta)
        cc, cc1, cc2 = self._compressibility(eta, u)
        f = -_PI * (i1 + cc * i2)
        f1 = -_PI * (i1_1 + cc1 * i2 + cc * i2_1)
        f2 = -_PI * (i1_2 + cc2 * i2 + 2.0 * cc1 * i2_1 + cc * i2_2)
        for _, p2, p3, _, _ in self.polar:
            q, q1, q2 = _poly(p2, eta)
            if q == 0.0:
                continue
            s, s1, s2 = _poly(p3, eta)
            # q^2 / D with D = q - rho s, by derivatives with respect to eta
            r = rho
            r1 = 1.0 / c3
            D, D1, D2 = q - r * s, q1 - r1 * s - r * s1, q2 - 2.0 * r1 * s1 - r * s2
            v = q * q / D
            v1 = (2.0 * q * q1 - v * D1) / D
            v2 = (2.0 * (q1 * q1 + q * q2) - 2.0 * v1 * D1 - v * D2) / D
            f, f1, f2 = f + v, f1 + v1, f2 + v2
        phi += r2 * f
        phi_r += rho * (2.0 * f + eta * f1)
        phi_rr += 2.0 * f + 4.0 * eta * f1 + eta * eta * f2

        if self.pairs:
            p, p1, p2, _, _ = self.association(rho)
            phi, phi_r, phi_rr = phi + p, phi_r + p1, phi_rr + p2
        return phi, phi_r, phi_rr

    def _compressibility(self, eta: float, u: float) -> tuple[float, float, float]:
        """C1 of Gross and Sadowski (2001) and its first two derivatives with respect to ``eta``."""
        m = self.m_bar
        u4 = u**4
        v = u / (2.0 - eta)
        n = 40.0 + eta * (-48.0 + eta * (12.0 + 2.0 * eta))
        k = 8.0 + eta * (20.0 - 4.0 * eta)
        D = (1.0 + m * eta * (8.0 - 2.0 * eta) * u4
             + (1.0 - m) * eta * (20.0 - eta * (27.0 - eta * (12.0 - 2.0 * eta))) * v * v)
        D1 = m * k * u4 * u + (1.0 - m) * n * v**3
        D2 = (m * (20.0 - 8.0 * eta + 5.0 * k * u) * u4 * u
              + (1.0 - m) * (-48.0 + eta * (24.0 + 6.0 * eta) + 3.0 * n * (3.0 - 2.0 * eta) * v) * v**3)
        c = 1.0 / D
        c1 = -c * c * D1
        return c, c1, -c * c * D2 - 2.0 * c * c1 * D1

    def pressure(self, rho: float) -> tuple[float, float]:
        """Pressure [Pa] and ``dP/drho`` [Pa A^3] at the number density ``rho`` [A^-3]."""
        phi, phi_r, phi_rr = self.phi(rho)
        rt = R * self.T / _RHO_CONV
        return rt * (rho * (1.0 + phi_r) - phi), rt * (1.0 + rho * phi_rr)

    def dphi_dn(self, rho: float) -> tuple[np.ndarray, np.ndarray]:
        """``dPhi/drho_i``, which is ``ln phi_i + ln Z``, and the unbonded fractions of all sites."""
        pars, x, d, m = self.pars, self.x, self.d, self.pars.m
        c0, c1, c2, c3 = self.c
        z0, z1, z2, eta = c0 * rho, c1 * rho, c2 * rho, c3 * rho
        u = 1.0 / (1.0 - eta)
        u2 = u * u
        log_u = math.log(u)
        psi, psi1, _ = _psi(eta, u, log_u)
        # Derivatives with respect to zeta_0 ... zeta_3
        h0 = log_u / _PI_6
        h1 = 3.0 * z2 * u / _PI_6
        h2 = (3.0 * z1 * u + 3.0 * z2 * z2 * psi) / _PI_6
        h3 = (3.0 * z1 * z2 * u2 + z2**3 * psi1 + z0 * u) / _PI_6

        w = d * z2 * u
        g = u * (1.0 + 1.5 * w + 0.5 * w * w)
        chain = x * (m - 1.0) * rho / g
        h2 -= float(chain @ (d * u2 * (1.5 + w)))
        h3 -= float(chain @ (u2 * (1.0 + 3.0 * w + 1.5 * w * w)))
        out = -(m - 1.0) * np.log(g)

        f, k1 = _chain_coefs_dm(self.m_bar)
        i1, i1_1, _ = _poly(self.disp1, eta)
        i2, i2_1, _ = _poly(self.disp2, eta)
        cc, cc1, _ = self._compressibility(eta, u)
        h3 -= _PI * rho * rho * (i1_1 + cc1 * i2 + cc * i2_1)
        i1, i2 = _poly(self.a.tolist(), eta)[0], _poly(self.b.tolist(), eta)[0]
        i1_m, i2_m = _poly(f.tolist(), eta)[0], _poly(k1.tolist(), eta)[0]
        # d(1 / C1) / dm
        v = u / (2.0 - eta)
        cc_m = -cc * cc * eta * ((8.0 - 2.0 * eta) * u2 * u2
                                 - (20.0 - eta * (27.0 - eta * (12.0 - 2.0 * eta))) * v * v)
        s1, s2, mb = float(x @ self.s1), float(x @ self.s2), self.m_bar
        dm = (m - mb) / float(x.sum())                           # rho dm_bar / drho_i
        out -= _PI * rho * (4.0 * i1 * self.s1 + 2.0 * mb * cc * i2 * self.s2
                            + dm * (2.0 * i1_m * s1 + (cc * i2 + mb * (cc_m * i2 + cc * i2_m)) * s2))

        for idx, p2, p3, g2, g3 in self.polar:
            eta_k = eta ** np.arange(g2.shape[1])
            q, q1, _ = _poly(p2, eta)
            s, s1, _ = _poly(p3, eta)
            d_eta = _PI_6 * m * d**3
            a = rho * rho * q1 * d_eta
            b = rho**3 * s1 * d_eta
            a[idx] += 2.0 * rho * (g2 @ eta_k)
            b[idx] += 3.0 * rho * rho * (g3 @ eta_k[:g3.shape[1]])
            # Without one of the two kinds of molecule p2 = p3 = 0, and their ratio is that of a and b
            t = rho * s / q if q else np.divide(b, a, out=np.zeros_like(a), where=a != 0.0)
            out += (a * (1.0 - 2.0 * t) + b) / (1.0 - t) ** 2

        X = np.ones(len(pars.site_comp))
        if pars.has_assoc:                  # an absent component may bond although those present do not
            act = self.active
            if self.pairs:
                self.association(rho)
            Xa = np.array(self.X) if self.pairs else np.ones(len(act))
            X[act] = Xa
            wt = self.t_sites * rho * u
            g = u * (1.0 + 1.5 * wt + 0.5 * wt * wt)
            bound = np.array(self.w) * Xa * rho
            strength = self.bond * g
            absent = x[pars.site_comp] == 0.0
            X[absent] = 1.0 / (1.0 + strength[np.ix_(absent, act)] @ bound)
            np.add.at(out, pars.site_comp, pars.site_mult * np.log(X))
            pair = 0.5 * np.outer(bound, bound) * self.bond[np.ix_(act, act)]
            wt = wt[np.ix_(act, act)]
            h2 -= float((pair * u2 * self.t_sites[np.ix_(act, act)] * (1.5 + wt)).sum()) / c2
            h3 -= float((pair * u2 * (1.0 + 3.0 * wt + 1.5 * wt * wt)).sum())
        return out + _PI_6 * m * (h0 + d * (h1 + d * (h2 + d * h3))), X

    def association_dT(self, rho: float) -> tuple[float, float, float]:
        """``dPhi/dT``, ``d2Phi/dT2`` and ``d2Phi/dTdrho`` of association."""
        _, _, _, dX, M = self.association(rho)
        pars, X, act = self.pars, np.array(self.X), self.active
        T = Jet2(self.T, 1.0, 0.0)
        d = pars.sigma * (1.0 - 0.12 * jet_exp(-3.0 * pars.eps_k / T))
        xm = _PI_6 * rho * self.x * pars.m
        z2, z3 = xm @ (d * d), xm @ (d * d * d)
        comp = pars.site_comp[act]
        row = Jet2(d.v[comp], d.d1[comp], d.d2[comp])
        col = Jet2(row.v[:, None], row.d1[:, None], row.d2[:, None])
        u = 1.0 / (1.0 - z3)
        w = 2.0 * z2 * u * (row * col / (row + col))
        bond = np.outer(self.w, self.w) * pars.site_vol[np.ix_(act, act)] * (
            jet_exp(pars.site_eps[np.ix_(act, act)] / T) - 1.0)
        g = u * (1.0 + 1.5 * w + 0.5 * w * w)
        rho_g1 = u * (u * z3 * (1.0 + 3.0 * w + 1.5 * w * w) + w * (1.5 + w))
        K = rho * rho * g * bond
        K1 = rho * (2.0 * g + rho_g1) * bond
        res = -(K.d1 @ X)
        phi_TT = float(res @ np.array(solve_spd(M, res.tolist()))) - 0.5 * float(X @ K.d2 @ X)
        return (0.5 * float(X @ res), phi_TT,
                float(res @ np.array(dX)) - 0.5 * float(X @ K1.d1 @ X))


def _psi(eta: float, u: float, log_u: float) -> tuple[float, float, float]:
    """``1 / (eta (1 - eta)^2) + ln(1 - eta) / eta^2`` and its first two derivatives; ``u = 1 / (1 - eta)``."""
    if eta < _ETA_SERIES:
        return _poly(_PSI, eta)
    v = 1.0 / eta
    v2 = v * v
    u2 = u * u
    return (u2 * v - log_u * v2,
            (2.0 * u2 * u - u2 * v - u * v + 2.0 * log_u * v2) * v,
            (6.0 * u2 * u2 - 4.0 * u2 * u * v + 2.0 * u2 * v2 - u2 * v + 4.0 * u * v2 - 6.0 * log_u * v2 * v) * v)


def _chain_coefs_dm(m: float) -> tuple[np.ndarray, np.ndarray]:
    """The derivatives of :func:`_chain_coefs`."""
    f1, f2 = 1.0 / m**2, (3.0 - 4.0 / m) / m**2
    return f1 * _A[1] + f2 * _A[2], f1 * _B[1] + f2 * _B[2]


# ---------------------------------------------------------------------------
# Density roots, in the packing fraction eta
# ---------------------------------------------------------------------------

def _eval_eta(eta: float, P_spec: float, iso: _Isotherm) -> tuple[float, float]:
    """``P - P_spec`` and ``dP/deta``."""
    P, dP_drho = iso.pressure(eta / iso.eta_factor)
    return P - P_spec, dP_drho / iso.eta_factor


def _find_liquid_root(P_spec: float, iso: _Isotherm) -> float | None:
    hi = 0.55
    for _ in range(30):
        f, df = _eval_eta(hi, P_spec, iso)
        if f > 0.0 and df > 0.0:
            break
        hi = 0.5 * (hi + _MAX_ETA)
    else:
        return None

    lo = 0.0
    eta = hi
    tol_f = 1e-12 * P_spec if P_spec > 0.0 else 1e-12
    for it in range(80):
        if it:
            f, df = _eval_eta(eta, P_spec, iso)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-12 * eta):
            return eta
        if df > 0.0:
            if f > 0.0:
                hi = min(hi, eta)
            else:
                lo = max(lo, eta)
            cand = eta - f / df
            if abs(cand - eta) <= _NEWTON_TOL * eta:
                return cand
            if lo > 0.0:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            else:
                if not (0.0 < cand < hi):
                    cand = 0.5 * eta
            if abs(cand - eta) <= 1e-12 * eta:
                return cand
            eta = cand
        else:
            if f < 0.0:
                lo = max(lo, eta)
                eta = 0.5 * (lo + hi)
            else:
                def df_fn(z: float) -> float:
                    return _eval_eta(z, P_spec, iso)[1]

                try:
                    eta_spin = brentq(df_fn, eta, hi, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                if _eval_eta(eta_spin, P_spec, iso)[0] > 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_eta(z, P_spec, iso)[0],
                    eta_spin, hi, xtol=1e-13, rtol=1e-13,
                ))
    return eta


def _find_vapor_root(P_spec: float, iso: _Isotherm, eta_max: float) -> float | None:
    lo = 0.0
    hi = eta_max
    eta = min(max(iso.eta_factor * _RHO_CONV * P_spec / (R * iso.T), 1e-30), 0.5 * eta_max)
    tol_f = 1e-12 * P_spec if P_spec > 0.0 else 1e-12
    for _ in range(80):
        f, df = _eval_eta(eta, P_spec, iso)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-12 * eta):
            return eta
        if df > 0.0:
            if f < 0.0:
                lo = max(lo, eta)
            else:
                hi = min(hi, eta)
            cand = eta - f / df
            if abs(cand - eta) <= _NEWTON_TOL * eta:
                return cand
            if hi == eta_max:
                if not (lo < cand <= 0.5 * (eta + hi)):
                    cand = 0.5 * (eta + hi)
            else:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            if abs(cand - eta) <= 1e-12 * eta:
                return cand
            eta = cand
        else:
            if f > 0.0:
                hi = min(hi, eta)
                eta = 0.5 * (lo + hi)
            else:
                left = max(lo, 1e-14 * eta)

                def df_fn(z: float) -> float:
                    return _eval_eta(z, P_spec, iso)[1]

                try:
                    eta_spin = brentq(df_fn, left, eta, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                if _eval_eta(eta_spin, P_spec, iso)[0] < 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_eta(z, P_spec, iso)[0],
                    lo, eta_spin, xtol=1e-300, rtol=1e-12,
                ))
    return eta


def _solve_roots_eta(P_spec: float, iso: _Isotherm) -> tuple[float, float, float, float]:
    """Return ``(z_liq, z_vap, rho_liq, rho_vap)`` with ``z_liq <= z_vap``."""
    T, ef = iso.T, iso.eta_factor
    eta_L = _find_liquid_root(P_spec, iso)
    # With Z > 0.8 at the largest root, a second one with Z <= 1 would be within a factor of 1.25 in density.
    # Two roots are as close as that only near a critical point, where Z is about 0.3.
    single = eta_L is not None and P_spec * _RHO_CONV * ef > 0.8 * eta_L * R * T
    eta_V = eta_L if single else _find_vapor_root(P_spec, iso, 0.72 if eta_L is None else eta_L)

    # None is final: then the pressure at the vapour's spinodal is below P_spec
    if not single and None not in (eta_L, eta_V) and abs(eta_V - eta_L) <= 1e-9 * eta_L:
        eta_mid = 0.5 * eta_L
        if eta_mid > 0.0 and _eval_eta(eta_mid, P_spec, iso)[1] <= 0.0:
            left = 1e-14 * eta_mid

            def df_fn(z: float) -> float:
                return _eval_eta(z, P_spec, iso)[1]

            try:
                eta_spin = brentq(df_fn, left, eta_mid, xtol=1e-12, rtol=1e-12)
                if _eval_eta(eta_spin, P_spec, iso)[0] >= 0.0:
                    eta_V = float(brentq(
                        lambda z: _eval_eta(z, P_spec, iso)[0],
                        0.0, eta_spin, xtol=1e-300, rtol=1e-12,
                    ))
            except ValueError:
                pass

    if eta_L is None:
        eta_L = eta_V
    if eta_V is None:
        eta_V = eta_L
    if eta_L is None or eta_V is None:
        raise DensityRootError(f"PC-SAFT: failed to find density root at T={T} K, P={P_spec} Pa")

    rho_L = eta_L / ef
    rho_V = eta_V / ef
    z_L = _RHO_CONV * P_spec / (rho_L * R * T)
    z_V = _RHO_CONV * P_spec / (rho_V * R * T)
    if z_L > z_V:
        z_L, z_V, rho_L, rho_V = z_V, z_L, rho_V, rho_L
    return float(z_L), float(z_V), float(rho_L), float(rho_V)


# ---------------------------------------------------------------------------
# Full evaluation & EOS model factory
# ---------------------------------------------------------------------------

def _resolve_component_params(
    comp,
    prefer_gc: bool,
    use_gc_fallback: bool,
    gc_table: GCPCSAFTParameters | None = None,
) -> PCSAFTParameters:
    pure_p = getattr(comp, "pcsaft", None)
    if pure_p is not None and not prefer_gc:
        return pure_p
    if prefer_gc or use_gc_fallback:
        gc_groups = _component_gc_groups(comp, table=gc_table)
        if gc_groups is not None:
            return gc_pcsaft_parameters(gc_groups, table=gc_table)
    if pure_p is not None:
        warnings.warn(
            f"GC-PC-SAFT: the groups do not cover {getattr(comp, 'name', comp)!r}; "
            "its own PC-SAFT parameters (Component.pcsaft) are used",
            RuntimeWarning,
            stacklevel=2,
        )
        return pure_p
    raise ValueError(
        f"PC-SAFT: component {getattr(comp, 'name', comp)!r} has no PC-SAFT parameters "
        f"(and cannot be fragmented by GC-PC-SAFT)"
    )


def _evaluate_pcsaft(
    mixture: Mixture,
    thermo: ThermoModel,
    *,
    prefer_gc: bool = False,
    use_gc_fallback: bool = True,
    use_gc_kij: bool = False,
    dq_variant: str = "DQ35",
    cross_assoc: dict | None = None,
    gc_table: GCPCSAFTParameters | None = None,
) -> tuple[EOSResult, np.ndarray]:
    T = float(mixture.temperature)
    P_spec = float(mixture.pressure)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"PC-SAFT: temperature must be positive and finite, got {T!r}")
    if not (math.isfinite(P_spec) and P_spec > 0.0):
        raise ValueError(f"PC-SAFT: pressure must be positive and finite, got {P_spec!r}")

    components = mixture.components
    n = len(components)
    x = np.asarray(mixture.mole_fraction, dtype=float)
    params_list = [_resolve_component_params(c, prefer_gc, use_gc_fallback, gc_table) for c in components]

    bip = mixture.bip
    k0 = 0.5 * (bip.eos_cons + bip.eos_cons.T)
    k1 = 0.5 * (bip.eos_tdep + bip.eos_tdep.T)
    if use_gc_kij and n > 1:
        _fill_gc_kij(components, k0, k1, table=gc_table)

    pars = _mixture_pars(params_list, k0, k1, dq_variant, components, cross_assoc)
    iso = _Isotherm(T, x, pars)
    z_liq, z_vap, rho_liq, rho_vap = _solve_roots_eta(P_spec, iso)
    Z = z_liq if thermo.phase == "liquid" else z_vap
    rho = rho_liq if thermo.phase == "liquid" else rho_vap
    v = _RHO_CONV / rho

    fugacity = np.zeros(n, dtype=float)
    X_all = np.ones(0)
    if thermo.compute_fugacity:
        dphi_dn, X_sites = iso.dphi_dn(rho)
        fugacity = np.exp(dphi_dn - math.log(Z))
        X_all = X_sites[pars.site_map]

    if not thermo.compute_residuals:
        return EOSResult(z_liq=float(z_liq), z_vap=float(z_vap), Z=float(Z), fugacity=fugacity), X_all

    phi, phi_r, phi_rr = iso.phi(rho)
    along_T = _phi_nonassoc(Jet2(T, 1.0, 0.0), rho, x, pars)
    # The mixed derivative follows from the second one along (T, rho)
    both = _phi_nonassoc(Jet2(T, T, 0.0), Jet2(rho, rho, 0.0), x, pars)
    along_rho = _phi_nonassoc(T, Jet2(rho, rho, 0.0), x, pars)
    phi_T, phi_TT = along_T.d1, along_T.d2
    phi_Tr = (both.d2 - T * T * phi_TT - along_rho.d2) / (2.0 * T * rho)
    if iso.pairs:
        a_T, a_TT, a_Tr = iso.association_dT(rho)
        phi_T, phi_TT, phi_Tr = phi_T + a_T, phi_TT + a_TT, phi_Tr + a_Tr

    F = phi / rho
    F_T = phi_T / rho
    F_TT = phi_TT / rho
    dP_dv = -(R * T / (v * v)) * (1.0 + rho * phi_rr)
    dP_dT = (R / v) * (Z + T * (phi_Tr - phi_T / rho))

    HR = -R * T * T * F_T + R * T * (Z - 1.0)
    SR = -R * (F + T * F_T) + R * math.log(Z)
    GR = HR - T * SR
    VR = R * T * (Z - 1.0) / P_spec
    Cv_R = -R * T * (2.0 * F_T + T * F_TT)
    Cp_R = Cv_R - T * dP_dT * dP_dT / dP_dv - R
    res = EOSResult(
        z_liq=float(z_liq),
        z_vap=float(z_vap),
        Z=float(Z),
        fugacity=fugacity,
        HR=float(HR),
        SR=float(SR),
        GR=float(GR),
        VR=float(VR),
        Cp_R=float(Cp_R),
        Cv_R=float(Cv_R),
        dP_dT=float(dP_dT),
        dP_dv=float(dP_dv),
    )
    return res, X_all


def pcsaft_model(
    *,
    prefer_gc: bool = False,
    use_gc_fallback: bool = True,
    use_gc_kij: bool = False,
    dq_variant: str = "DQ35",
    cross_assoc: dict | None = None,
    gc_table: GCPCSAFTParameters | None = None,
) -> Callable[[Mixture, ThermoModel], EOSResult]:
    """Build a PC(P)-SAFT or homosegmented GC-PC-SAFT equation-of-state function.

    Parameters
    ----------
    prefer_gc : bool
        If True, prefer GC-PC-SAFT group parameters over pure-component ``Component.pcsaft``.
        A component that the groups do not cover takes the latter, with a ``RuntimeWarning``.
    use_gc_fallback : bool
        If True (default), fall back to GC-PC-SAFT groups/SMILES when ``Component.pcsaft`` is None.
    use_gc_kij : bool
        If True, fill zero ``bip.eos_cons`` entries with group ``k_ij``.
        Entries of a component that the groups do not cover stay 0, with a ``RuntimeWarning``.
    dq_variant : {"DQ35", "DQ44"}
        Dipole–quadrupole combining rule variant (default ``"DQ35"``).
    cross_assoc : dict, optional
        Optional per-pair overrides ``{(key_i, key_j): (epsilon_k_ab, kappa_ab)}``.
    gc_table : GCPCSAFTParameters, optional
        Custom or extended GC-PC-SAFT table (see :func:`extend_gc_pcsaft`).

    Notes
    -----
    Groups are read from ``Component.groups["GC-PC-SAFT"]`` (or ``gc_table.variant``),
    else found from ``Component.smiles`` by RDKit.  Where they are needed and RDKit is not
    installed, the equation raises an ``ImportError``.
    """
    from .pure import _estimate_critical_from_params, _pure_vp_from_params

    if dq_variant not in ("DQ35", "DQ44"):
        raise ValueError(f"pcsaft_model: unknown dq_variant {dq_variant!r}; expected 'DQ35' or 'DQ44'")
    overrides = dict(cross_assoc) if cross_assoc is not None else None

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> EOSResult:
        """PC(P)-SAFT / homosegmented GC-PC-SAFT equation of state."""
        return _evaluate_pcsaft(
            mixture,
            thermo,
            prefer_gc=prefer_gc,
            use_gc_fallback=use_gc_fallback,
            use_gc_kij=use_gc_kij,
            dq_variant=dq_variant,
            cross_assoc=overrides,
            gc_table=gc_table,
        )[0]

    def _pure_vp_hook(component, T: float, *, tol: float = 1e-10, max_iter: int = 200) -> float:
        params = _resolve_component_params(component, prefer_gc, use_gc_fallback, gc_table)
        return _pure_vp_from_params(params, T, tol=tol, max_iter=max_iter, dq_variant=dq_variant)

    def _est_crit_hook(component) -> tuple[float, float, float]:
        params = _resolve_component_params(component, prefer_gc, use_gc_fallback, gc_table)
        return _estimate_critical_from_params(params, dq_variant)

    eos.__name__ = "gcpcsafteos" if prefer_gc else "pcsafteos"
    eos.prefer_gc = prefer_gc
    eos.use_gc_fallback = use_gc_fallback
    eos.use_gc_kij = use_gc_kij
    eos.dq_variant = dq_variant
    eos.cross_assoc = overrides
    eos.gc_table = gc_table
    eos._pure_vapor_pressure = _pure_vp_hook
    eos._estimate_critical = _est_crit_hook
    return eos


#: Default pure/mixed PC(P)-SAFT equation of state (falls back to GC-PC-SAFT when needed).
pcsafteos = pcsaft_model(prefer_gc=False, use_gc_fallback=True, use_gc_kij=False)

#: Homosegmented GC-PC-SAFT equation of state (Sauer et al. 2014; Rehner et al. 2023).
gcpcsafteos = pcsaft_model(prefer_gc=True, use_gc_fallback=True, use_gc_kij=True)


def pcsaft_monomer_fraction(
    mixture: Mixture,
    thermo: ThermoModel | None = None,
    phase: Phase | None = None,
    *,
    prefer_gc: bool | None = None,
    use_gc_fallback: bool | None = None,
    use_gc_kij: bool | None = None,
    dq_variant: str | None = None,
    cross_assoc: dict | None = None,
    gc_table: GCPCSAFTParameters | None = None,
) -> np.ndarray:
    """Fraction of each component's molecules that are unbonded (monomers)."""
    if thermo is not None:
        eos_fn = thermo.eos
        p_gc = prefer_gc if prefer_gc is not None else getattr(eos_fn, "prefer_gc", False)
        u_fb = use_gc_fallback if use_gc_fallback is not None else getattr(eos_fn, "use_gc_fallback", True)
        u_kij = use_gc_kij if use_gc_kij is not None else getattr(eos_fn, "use_gc_kij", False)
        dq_v = dq_variant if dq_variant is not None else getattr(eos_fn, "dq_variant", "DQ35")
        ca = cross_assoc if cross_assoc is not None else getattr(eos_fn, "cross_assoc", None)
        tbl = gc_table if gc_table is not None else getattr(eos_fn, "gc_table", None)
        ph = phase if phase is not None else thermo.phase
    else:
        p_gc = False if prefer_gc is None else prefer_gc
        u_fb = True if use_gc_fallback is None else use_gc_fallback
        u_kij = False if use_gc_kij is None else use_gc_kij
        dq_v = "DQ35" if dq_variant is None else dq_variant
        ca = cross_assoc
        tbl = gc_table
        ph = "liquid" if phase is None else phase

    th = ThermoModel(eos=pcsafteos, phase=ph, compute_fugacity=True, compute_residuals=False)
    _, X_all = _evaluate_pcsaft(
        mixture, th,
        prefer_gc=p_gc,
        use_gc_fallback=u_fb,
        use_gc_kij=u_kij,
        dq_variant=dq_v,
        cross_assoc=ca,
        gc_table=tbl,
    )
    params_list = [_resolve_component_params(c, p_gc, u_fb, tbl) for c in mixture.components]
    x_mono = np.ones(len(params_list), dtype=float)
    pos = 0
    for i, p in enumerate(params_list):
        for _, mult, _, _ in p.resolved_sites():
            x_mono[i] *= X_all[pos] ** mult
            pos += 1
    return x_mono
