"""Core heteronuclear SAFT-gamma-Mie Helmholtz energy, derivatives, and root solvers.

Implements Lafitte et al. (2013), Papaioannou et al. (2014), and Dufal et al. (2015)
with exact forward-mode derivatives (no finite differences), reusing the shared
Michelsen (2006) modified-Newton Wertheim association solver in ``eos._association``.
"""

from __future__ import annotations

import functools
import math
import warnings
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R
from pvttool._jet import Jet2, jet_exp, jet_log
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import Phase, ThermoModel
from pvttool.eos._association import solve_spd, solve_unbonded
from pvttool.eos._roots import DensityRootError
from pvttool.eos.result import EOSResult

from .gc import _component_sgm_groups, _resolve_table
from .parameters import SAFTGammaMieParameters, _assoc_key

#: Exact SI Avogadro constant [mol^-1] and number density conversion: rho [A^-3] = _RHO_CONV / v [m^3/mol].
N_A = 6.02214076e23
_RHO_CONV = N_A * 1e-30
_PI = math.pi
_PI_6 = _PI / 6.0
_MAX_ETA = 0.74
_NEWTON_TOL = 1e-9

# ---------------------------------------------------------------------------
# Universal SAFT-VR-Mie / SAFT-gamma-Mie constants (Lafitte et al. 2013; Dufal et al. 2015)
# ---------------------------------------------------------------------------

_A_MIE = np.array([
    [0.81096, 1.7888, -37.578, 92.284],
    [1.02050, -19.341, 151.26, -463.50],
    [-1.90570, 22.845, -228.14, 973.92],
    [1.08850, -6.1962, 106.98, -677.64],
], dtype=float)

_PHI_MIE = np.array([
    [7.5365557, -359.440, 1550.9, -1.199320, -1911.2800, 9236.9],
    [-37.604630, 1825.60, -5070.1, 9.063632, 21390.175, -129430.0],
    [71.745953, -3168.00, 6534.6, -17.94820, -51320.700, 357230.0],
    [-46.835520, 1884.20, -3288.7, 11.34027, 37064.540, -315530.0],
    [-2.4679820, -0.82376, -2.7171, 20.52142, 1103.7420, 1390.2],
    [-0.5027200, -3.19350, 2.0883, -56.63770, -3264.6100, -4518.2],
    [8.0956883, 3.70900, 0.0, 40.53683, 2556.1810, 4241.6],
], dtype=float)

# Dufal et al. (2015) association integral I_ij(T/eps_ij, rho*) polynomial coefficients (11x11).
_C_ASSOC = np.array([
    [0.0756425183020431, -0.128667137050961, 0.128350632316055, -0.0725321780970292, 0.0257782547511452, -0.00601170055221687, 0.000933363147191978, -9.55607377143667e-05, 6.19576039900837e-06, -2.30466608213628e-07, 3.74605718435540e-09],
    [0.134228218276565, -0.182682168504886, 0.0771662412959262, -0.000717458641164565, -0.00872427344283170, 0.00297971836051287, -0.000484863997651451, 4.35262491516424e-05, -2.07789181640066e-06, 4.13749349344802e-08, 0.0],
    [-0.565116428942893, 1.00930692226792, -0.660166945915607, 0.214492212294301, -0.0388462990166792, 0.00406016982985030, -0.000239515566373142, 7.25488368831468e-06, -8.58904640281928e-08, 0.0, 0.0],
    [-0.387336382687019, -0.211614570109503, 0.450442894490509, -0.176931752538907, 0.0317171522104923, -0.00291368915845693, 0.000130193710011706, -2.14505500786531e-06, 0.0, 0.0, 0.0],
    [2.13713180911797, -2.02798460133021, 0.336709255682693, 0.00118106507393722, -0.00600058423301506, 0.000626343952584415, -2.03636395699819e-05, 0.0, 0.0, 0.0, 0.0],
    [-0.300527494795524, 2.89920714512243, -0.567134839686498, 0.0518085125423494, -0.00239326776760414, 4.15107362643844e-05, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-6.21028065719194, -1.92883360342573, 0.284109761066570, -0.0157606767372364, 0.000368599073256615, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [11.6083532818029, 0.742215544511197, -0.0823976531246117, 0.00186167650098254, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-10.2632535542427, -0.125035689035085, 0.0114299144831867, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [4.65297446837297, -0.00192518067137033, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.867296219639940, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
], dtype=float)

# 24-point Gauss-Legendre rule for the Barker-Henderson diameter integral.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)

_ETA_SERIES = 1e-4
_PSI = [n * (n + 2.0) / (n + 1.0) for n in range(1, 8)]


# ---------------------------------------------------------------------------
# Lightweight scalar / gradient dual numbers for exact AD
# ---------------------------------------------------------------------------

class _Grad:
    """First-order forward-mode AD scalar with vector gradient ``g``."""

    __slots__ = ("v", "g")

    def __init__(self, v: float, g: np.ndarray) -> None:
        self.v = float(v)
        self.g = g

    def __add__(self, o):
        if isinstance(o, _Grad):
            return _Grad(self.v + o.v, self.g + o.g)
        return _Grad(self.v + o, self.g)

    def __radd__(self, o):
        return _Grad(o + self.v, self.g)

    def __sub__(self, o):
        if isinstance(o, _Grad):
            return _Grad(self.v - o.v, self.g - o.g)
        return _Grad(self.v - o, self.g)

    def __rsub__(self, o):
        return _Grad(o - self.v, -self.g)

    def __neg__(self):
        return _Grad(-self.v, -self.g)

    def __mul__(self, o):
        if isinstance(o, _Grad):
            return _Grad(self.v * o.v, self.v * o.g + o.v * self.g)
        return _Grad(self.v * o, self.g * o)

    def __rmul__(self, o):
        return _Grad(o * self.v, o * self.g)

    def __truediv__(self, o):
        if isinstance(o, _Grad):
            inv = 1.0 / o.v
            return _Grad(self.v * inv, (self.g - (self.v * inv) * o.g) * inv)
        inv = 1.0 / o
        return _Grad(self.v * inv, self.g * inv)

    def __rtruediv__(self, o):
        inv = 1.0 / self.v
        return _Grad(o * inv, (-o * inv * inv) * self.g)

    def __pow__(self, n):
        if isinstance(n, (int, float)) and n == 0:
            return _Grad(1.0, np.zeros_like(self.g))
        val = self.v ** n
        return _Grad(val, (n * (self.v ** (n - 1))) * self.g)


def _ad_exp(u):
    if isinstance(u, _Grad):
        e = math.exp(u.v)
        return _Grad(e, e * u.g)
    if isinstance(u, Jet2):
        return jet_exp(u)
    return math.exp(u)


def _ad_log(u):
    if isinstance(u, _Grad):
        return _Grad(math.log(u.v), u.g / u.v)
    if isinstance(u, Jet2):
        return jet_log(u)
    return math.log(u)


def _val_of(u) -> float:
    if isinstance(u, (_Grad, Jet2)):
        return float(u.v)
    return float(u)


def _ad_pow(u, n: float):
    if isinstance(u, _Grad):
        if n == 0.0:
            return _Grad(1.0, np.zeros_like(u.g))
        val = u.v ** n
        return _Grad(val, (n * (u.v ** (n - 1.0))) * u.g)
    if isinstance(u, Jet2):
        if n == 0.0:
            return Jet2(1.0, 0.0, 0.0)
        return jet_exp(n * jet_log(u))
    return u ** n
def _expm1_ad(u):
    if isinstance(u, Jet2):
        return jet_exp(u) - 1.0
    if isinstance(u, _Grad):
        return _Grad(math.expm1(u.v), math.exp(u.v) * u.g)
    return math.expm1(u)


# ---------------------------------------------------------------------------
# Mie potential helpers
# ---------------------------------------------------------------------------

def _C_mie(la: float, lr: float) -> float:
    return (lr / (lr - la)) * (lr / la) ** (la / (lr - la))


def _f123456(alpha: float) -> tuple[float, float, float, float, float, float]:
    ap = np.array([1.0, alpha, alpha * alpha, alpha * alpha * alpha])
    num = ap @ _PHI_MIE[:4, :]
    den = 1.0 + ap[1:] @ _PHI_MIE[4:, :]
    res = num / den
    return tuple(float(v) for v in res)


def _d_mie(T: Any, la: float, lr: float, eps: float, sig: float) -> Any:
    """Barker–Henderson effective hard-sphere diameter ``d(T)`` [Å] (float or Jet2)."""
    C = _C_mie(la, lr)
    theta = C * eps / T
    tv = _val_of(theta)
    # Solve theta * (j^-lr - j^-la) = 45 for the lower integration cutoff.
    j = min(0.9999, (45.0 / tv + 1.0) ** (-1.0 / lr))
    for _ in range(8):
        u = j ** (-lr) - j ** (-la)
        du = (-lr) * j ** (-lr - 1.0) - (-la) * j ** (-la - 1.0)
        f = tv * u - 45.0
        if abs(f) < 1e-12:
            break
        j = max(1e-12, min(0.999999, j - f / (tv * du)))
    r = 0.5 * (1.0 - j) * _GL_NODES + 0.5 * (1.0 + j)
    w = 0.5 * (1.0 - j) * _GL_WEIGHTS
    pot = r ** (-lr) - r ** (-la)
    if isinstance(T, Jet2):
        e = np.exp(-tv * pot)
        i0 = float(w @ e)
        # d(e)/dT = -d(theta)/dT * pot * e
        p_e = pot * e
        i1 = float(w @ (-theta.d1 * p_e))
        i2 = float(w @ ((-theta.d2 * p_e) + (theta.d1 * theta.d1) * pot * p_e))
        return Jet2(sig * (1.0 - i0), -sig * i1, -sig * i2)
    return sig * (1.0 - float(w @ np.exp(-tv * pot)))


def _mie_a_b_coefs(lam: float) -> np.ndarray:
    """Coefficients ``A * [1, 1/lam, 1/lam^2, 1/lam^3]`` for ``zeta_eff(lam, zeta_X)``."""
    li = 1.0 / lam
    return _A_MIE @ np.array([1.0, li, li * li, li * li * li])


def _a1s_and_B(lam: float, coef: np.ndarray, x0: float, zx: Any) -> Any:
    """``a_1^S(lam, zeta_X) + B(lam, x0, zeta_X)``."""
    zx2 = zx * zx
    zx3 = zx2 * zx
    zx4 = zx3 * zx
    zeff = coef[0] * zx + coef[1] * zx2 + coef[2] * zx3 + coef[3] * zx4
    omze = 1.0 - zeff
    a1s = (-1.0 / (lam - 3.0)) * (1.0 - 0.5 * zeff) / (omze * omze * omze)

    x0_3l = _ad_pow(x0, 3.0 - lam)
    I_val = (1.0 - x0_3l) / (lam - 3.0)
    J_val = (1.0 - (lam - 3.0) * _ad_pow(x0, 4.0 - lam) + (lam - 4.0) * x0_3l) / ((lam - 3.0) * (lam - 4.0))
    omzx = 1.0 - zx
    omzx3 = omzx * omzx * omzx
    B_val = (I_val * (1.0 - 0.5 * zx) - 4.5 * J_val * zx * (zx + 1.0)) / omzx3
    return a1s + B_val


def _a1s_B_with_drho(lam: float, coef: np.ndarray, x0: float, zx: Any) -> tuple[Any, Any]:
    """Return ``(f, rho * df/drho)`` where ``f = a_1^S + B`` (works on float or Jet2)."""
    zx2 = zx * zx
    zx3 = zx2 * zx
    zx4 = zx3 * zx
    zeff = coef[0] * zx + coef[1] * zx2 + coef[2] * zx3 + coef[3] * zx4
    rho_dzeff = coef[0] * zx + 2.0 * coef[1] * zx2 + 3.0 * coef[2] * zx3 + 4.0 * coef[3] * zx4
    omze = 1.0 - zeff
    omze3 = omze * omze * omze
    lf = -1.0 / (lam - 3.0)
    zf = (1.0 - 0.5 * zeff) / omze3
    a1s = lf * zf
    da1s = lf * (zf + rho_dzeff * (3.0 * (1.0 - 0.5 * zeff) - 0.5 * omze) / (omze3 * omze))

    x0_3l = _ad_pow(x0, 3.0 - lam)
    I_val = (1.0 - x0_3l) / (lam - 3.0)
    J_val = (1.0 - (lam - 3.0) * _ad_pow(x0, 4.0 - lam) + (lam - 4.0) * x0_3l) / ((lam - 3.0) * (lam - 4.0))
    omzx = 1.0 - zx
    omzx3 = omzx * omzx * omzx
    omzx6 = omzx3 * omzx3
    omzx2 = omzx * omzx
    num_I = 1.0 - 0.5 * zx
    B_val = (I_val * num_I - 4.5 * J_val * zx * (1.0 + zx)) / omzx3
    dB = B_val + zx * (
        (3.0 * num_I * omzx2 - 0.5 * omzx3) * I_val / omzx6
        - 4.5 * J_val * ((1.0 + 2.0 * zx) * omzx3 + 3.0 * zx * (1.0 + zx) * omzx2) / omzx6
    )
    return a1s + B_val, da1s + dB


def _khs_and_drho(zx: Any) -> tuple[Any, Any]:
    om = 1.0 - zx
    om3 = om * om * om
    om4 = om3 * om
    den = 1.0 + zx * (4.0 + zx * (4.0 + zx * (-4.0 + zx)))
    dden = 4.0 + zx * (8.0 + zx * (-12.0 + 4.0 * zx))
    khs = om4 / den
    dkhs = -zx * (4.0 * om3 * den + om4 * dden) / (den * den)
    return khs, dkhs


def _g_hs_mie(x0: float, zx: Any) -> Any:
    om = 1.0 - zx
    om2 = om * om
    om3 = om2 * om
    k0 = -_ad_log(om) + zx * (42.0 + zx * (-39.0 + zx * (9.0 - 2.0 * zx))) / (6.0 * om3)
    k1 = zx * (-12.0 + zx * (6.0 + zx * zx)) / (2.0 * om3)
    k2 = -0.375 * zx * zx / om2
    k3 = zx * (3.0 + zx * (3.0 - zx * zx)) / (6.0 * om3)
    return _ad_exp(k0 + x0 * (k1 + x0 * (k2 + x0 * k3)))


def _dufal_I_coefs(Tr: Any) -> list[Any]:
    """Polynomial coefficients ``c_n(Tr)`` of ``I_ij = sum_{n=0}^{10} c_n * rho_r^n``."""
    out: list[Any] = []
    for n in range(11):
        row = _C_ASSOC[n]
        m_max = 10 - n
        acc: Any = row[m_max]
        for m in range(m_max - 1, -1, -1):
            acc = acc * Tr + row[m]
        out.append(acc)
    return out


# ---------------------------------------------------------------------------
# Prepared mixture parameters (cached)
# ---------------------------------------------------------------------------

def _assoc_bond_combine(k1: float, k2: float, rule: str) -> float:
    if rule == "dufal":
        return (0.5 * (k1 ** (1.0 / 3.0) + k2 ** (1.0 / 3.0))) ** 3
    if rule == "cr1":
        return math.sqrt(k1 * k2)
    return 0.0


def _site_pair_bondable(s1: str, s2: str) -> bool:
    return (s1 == "H" and s2 in ("e1", "e2")) or (s2 == "H" and s1 in ("e1", "e2"))


#: Aromatic carbons: their sites stand for weak pi interactions, tabulated only for a few partners.
_PI_ACCEPTORS = frozenset({"aCH", "aCCH3", "aCCH2", "aCCH", "afC"})


class _MixturePars:
    """State-independent mixture parameters for SAFT-gamma-Mie."""

    def __init__(
        self,
        comp_groups: tuple[tuple[tuple[str, int], ...], ...],
        table: SAFTGammaMieParameters,
        assoc_combining: str,
    ) -> None:
        self.n = len(comp_groups)
        self.table = table
        self.assoc_combining = assoc_combining

        # Ordered unique groups present in the mixture
        gnames: list[str] = []
        seen: set[str] = set()
        for cg in comp_groups:
            for gid, _ in cg:
                if gid not in seen:
                    seen.add(gid)
                    gnames.append(gid)
        self.gnames = tuple(gnames)
        ng = len(gnames)
        gidx = {g: k for k, g in enumerate(gnames)}

        self.vst = np.array([table.groups[g].vst for g in gnames], dtype=float)
        self.S = np.array([table.groups[g].S for g in gnames], dtype=float)
        sig_g = np.array([table.groups[g].sigma for g in gnames], dtype=float)
        eps_g = np.array([table.groups[g].epsilon for g in gnames], dtype=float)
        la_g = np.array([table.groups[g].lambda_a for g in gnames], dtype=float)
        lr_g = np.array([table.groups[g].lambda_r for g in gnames], dtype=float)
        self.sig_g = sig_g
        self.eps_g = eps_g
        self.la_g = la_g
        self.lr_g = lr_g

        # Group-group combining rules (Papaioannou et al. 2014)
        self.sigma_kl = 0.5 * (sig_g[:, None] + sig_g[None, :])
        self.la_kl = 3.0 + np.sqrt((la_g[:, None] - 3.0) * (la_g[None, :] - 3.0))
        self.lr_kl = 3.0 + np.sqrt((lr_g[:, None] - 3.0) * (lr_g[None, :] - 3.0))
        sig3_g = sig_g ** 3
        self.eps_kl = np.sqrt(np.outer(eps_g, eps_g)) * np.sqrt(np.outer(sig3_g, sig3_g)) / (self.sigma_kl ** 3)
        for k in range(ng):
            for l in range(k + 1, ng):
                a, b = gnames[k], gnames[l]
                key = (a, b) if a <= b else (b, a)
                ov = table.unlike.get(key)
                if ov is not None:
                    e_ov, lr_ov, la_ov = ov
                    if e_ov is not None:
                        self.eps_kl[k, l] = self.eps_kl[l, k] = e_ov
                    if lr_ov is not None:
                        self.lr_kl[k, l] = self.lr_kl[l, k] = lr_ov
                    if la_ov is not None:
                        self.la_kl[k, l] = self.la_kl[l, k] = la_ov

        unfitted = [
            tuple(sorted((gnames[k], gnames[l])))
            for k in range(ng) for l in range(k + 1, ng)
            if table.unlike.get(tuple(sorted((gnames[k], gnames[l]))), (None,))[0] is None
        ]

        # Precompute C_kl, alpha_kl, f1..f6, and zeta_eff polynomial coefficients
        self.C_kl = np.empty((ng, ng), dtype=float)
        self.alpha_kl = np.empty((ng, ng), dtype=float)
        self.f_kl = np.empty((ng, ng, 6), dtype=float)
        self.coef_cache: dict[float, np.ndarray] = {}
        for k in range(ng):
            for l in range(ng):
                la, lr = float(self.la_kl[k, l]), float(self.lr_kl[k, l])
                C = _C_mie(la, lr)
                alpha = C * (1.0 / (la - 3.0) - 1.0 / (lr - 3.0))
                self.C_kl[k, l] = C
                self.alpha_kl[k, l] = alpha
                self.f_kl[k, l] = _f123456(alpha)
                for lam in (la, lr, 2.0 * la, 2.0 * lr, la + lr):
                    if lam not in self.coef_cache:
                        self.coef_cache[lam] = _mie_a_b_coefs(lam)

        # Component group counts nu_ik, mixed segment counts mu_ik = nu_ik * vst_k * S_k
        self.nu_ik = np.zeros((self.n, ng), dtype=float)
        for i, cg in enumerate(comp_groups):
            for gid, cnt in cg:
                self.nu_ik[i, gidx[gid]] = float(cnt)
        self.mu_ik = self.nu_ik * (self.vst * self.S)[None, :]
        self.m_i = self.mu_ik.sum(axis=1)
        self.z_ik = self.mu_ik / self.m_i[:, None]

        # Effective component Mie parameters (Papaioannou et al. 2014 eqs. 24-28)
        sig3_kl = self.sigma_kl ** 3
        self.sig_bar = np.cbrt(np.einsum("ik,il,kl->i", self.z_ik, self.z_ik, sig3_kl))
        eps_bar_raw = np.einsum("ik,il,kl->i", self.z_ik, self.z_ik, self.eps_kl)
        self.la_bar = np.einsum("ik,il,kl->i", self.z_ik, self.z_ik, self.la_kl)
        self.lr_bar = np.einsum("ik,il,kl->i", self.z_ik, self.z_ik, self.lr_kl)
        # Note: Clapeyron applies epsilon_HudsenMcCoubreysqrt to group eps_kl (already done above)
        # and again to the component eps_bar_ij matrix using sig_bar_ij.
        sig_bar_ij = 0.5 * (self.sig_bar[:, None] + self.sig_bar[None, :])
        sig3_bar = self.sig_bar ** 3
        self.eps_bar = eps_bar_raw
        self.eps_bar_ij = (
            np.sqrt(np.outer(eps_bar_raw, eps_bar_raw))
            * np.sqrt(np.outer(sig3_bar, sig3_bar))
            / (sig_bar_ij ** 3)
        )
        np.fill_diagonal(self.eps_bar_ij, eps_bar_raw)

        self.C_bar = np.array([_C_mie(float(la), float(lr)) for la, lr in zip(self.la_bar, self.lr_bar)])
        self.alpha_bar = self.C_bar * (1.0 / (self.la_bar - 3.0) - 1.0 / (self.lr_bar - 3.0))
        self.f_bar = np.array([_f123456(float(a)) for a in self.alpha_bar])
        for i in range(self.n):
            la, lr = float(self.la_bar[i]), float(self.lr_bar[i])
            for lam in (la, lr, 2.0 * la, 2.0 * lr, la + lr):
                if lam not in self.coef_cache:
                    self.coef_cache[lam] = _mie_a_b_coefs(lam)

        # Association sites (comp_idx, group_name, site_name, multiplicity) — no merging
        site_comp: list[int] = []
        site_grp: list[str] = []
        site_name: list[str] = []
        site_mult: list[float] = []
        for i, cg in enumerate(comp_groups):
            for gid, cnt in cg:
                grp = table.groups[gid]
                for sname, mult in grp.sites:
                    site_comp.append(i)
                    site_grp.append(gid)
                    site_name.append(sname)
                    site_mult.append(float(cnt * mult))

        ns = len(site_comp)
        self.site_comp = np.array(site_comp, dtype=int)
        self.site_mult = np.array(site_mult, dtype=float)
        self.site_eps = np.zeros((ns, ns), dtype=float)
        self.site_bondvol = np.zeros((ns, ns), dtype=float)  # [A^3]
        for a in range(ns):
            ga, sa = site_grp[a], site_name[a]
            for b in range(a, ns):
                gb, sb = site_grp[b], site_name[b]
                key = _assoc_key(ga, sa, gb, sb)
                found = table.assoc.get(key)
                if found is not None:
                    eps_a, bv_m3 = found
                    bv_A3 = bv_m3 * 1e30
                elif assoc_combining != "none" and _site_pair_bondable(sa, sb):
                    ka = table.assoc.get(_assoc_key(ga, sa, ga, sb))
                    kb = table.assoc.get(_assoc_key(gb, sa, gb, sb))
                    if ka is not None and kb is not None and ka[1] > 0.0 and kb[1] > 0.0:
                        eps_a = 0.5 * (ka[0] + kb[0])
                        bv_A3 = _assoc_bond_combine(ka[1], kb[1], assoc_combining) * 1e30
                    else:
                        eps_a, bv_A3 = 0.0, 0.0
                else:
                    eps_a, bv_A3 = 0.0, 0.0
                if eps_a > 0.0 and bv_A3 > 0.0:
                    self.site_eps[a, b] = self.site_eps[b, a] = eps_a
                    self.site_bondvol[a, b] = self.site_bondvol[b, a] = bv_A3
        self.has_assoc = bool(np.any(self.site_bondvol))

        # Pairs of different groups with a hydrogen-bond donor and an acceptor: do they bond at all?
        bonds: dict[tuple[str, str], bool] = {}
        for a in range(ns):
            for b in range(ns):
                ga, gb = site_grp[a], site_grp[b]
                if ga != gb and site_name[a] == "H" and site_name[b] != "H" and gb not in _PI_ACCEPTORS:
                    pair = tuple(sorted((ga, gb)))
                    bonds[pair] = bonds.get(pair, False) or self.site_bondvol[a, b] > 0.0
        self.coverage_note = _coverage_note(unfitted, [p for p, bonded in bonds.items() if not bonded])

        # Group-index pairs for fast non-empty loops
        self.group_pairs = [(k, l, 1.0 if k == l else 2.0) for k in range(ng) for l in range(k + 1)]


def _coverage_note(unfitted: list[tuple[str, str]], unbonded: list[tuple[str, str]]) -> str:
    """What the parameter table lacks for a mixture's groups; empty if nothing."""
    def names(pairs):
        return ", ".join(f"{a}\u2013{b}" for a, b in sorted(pairs))

    parts = []
    if unfitted:
        parts.append(f"no fitted unlike energy, the combining rule is used: {names(unfitted)}")
    if unbonded:
        parts.append(f"no hydrogen bond between a donor and an acceptor: {names(unbonded)}")
    return "; ".join(parts)


def _warn_coverage(pars: _MixturePars) -> None:
    if pars.coverage_note:
        warnings.warn(f"SAFT-gamma-Mie: less certain prediction; {pars.coverage_note}", RuntimeWarning, stacklevel=3)


def _table_signature(table: SAFTGammaMieParameters) -> tuple:
    from .parameters import saft_gamma_mie_parameters

    if table is saft_gamma_mie_parameters():
        return ("__builtin__",)
    return (
        table.variant,
        tuple(sorted(table.groups.items())),
        tuple(sorted(table.unlike.items())),
        tuple(sorted(table.assoc.items())),
    )


@functools.lru_cache(maxsize=256)
def _cached_pars(
    comp_groups: tuple[tuple[tuple[str, int], ...], ...],
    table_sig: tuple,
    assoc_combining: str,
) -> _MixturePars:
    from .parameters import saft_gamma_mie_parameters

    if table_sig == ("__builtin__",):
        tbl = saft_gamma_mie_parameters()
    else:
        variant, g_items, u_items, a_items = table_sig
        tbl = SAFTGammaMieParameters(
            variant=variant,
            groups=dict(g_items),
            unlike=dict(u_items),
            assoc=dict(a_items),
            smarts_order=(),
        )
    return _MixturePars(comp_groups, tbl, assoc_combining)


def _mixture_pars(
    comp_groups: Sequence[dict[str, int]],
    table: SAFTGammaMieParameters,
    assoc_combining: str,
) -> _MixturePars:
    key = tuple(tuple(sorted(g.items())) for g in comp_groups)
    return _cached_pars(key, _table_signature(table), assoc_combining)


# ---------------------------------------------------------------------------
# Non-associating Helmholtz energy density Phi = A^res / (V k_B T) [A^-3]
# ---------------------------------------------------------------------------

def _nonassoc_eval(
    T: Any,
    rho: Any,
    x_in: Sequence[Any],
    pars: _MixturePars,
    d_g_pre: list[Any] | None = None,
    d_bar_pre: list[Any] | None = None,
    return_split: bool = False,
):
    """Evaluate non-associating ``Phi = Phi_hs + Phi_disp + Phi_chain`` with float, Jet2, or _Grad."""
    ng = len(pars.gnames)
    nc = pars.n
    d_g = d_g_pre if d_g_pre is not None else [
        _d_mie(T, float(pars.la_g[k]), float(pars.lr_g[k]), float(pars.eps_g[k]), float(pars.sig_g[k]))
        for k in range(ng)
    ]

    # Effective component diameters d_bar_i (Clapeyron d_gc_av: exact formula)
    if d_bar_pre is not None:
        d_bar = d_bar_pre
    else:
        d_bar = []
        for i in range(nc):
            zi = pars.z_ik[i]
            di3: Any = 0.0
            for k in range(ng):
                zk = float(zi[k])
                if zk == 0.0:
                    continue
                dk = d_g[k]
                di3 = di3 + (zk * zk) * (dk * dk * dk)
                for l in range(k):
                    zl = float(zi[l])
                    if zl == 0.0:
                        continue
                    s = dk + d_g[l]
                    di3 = di3 + (0.25 * zk * zl) * (s * s * s)
            d_bar.append(_ad_pow(di3, 1.0 / 3.0))

    # Mole fractions and segment fractions
    x_sum: Any = 0.0
    for xi in x_in:
        x_sum = x_sum + xi
    m_bar: Any = 0.0
    for i in range(nc):
        m_bar = m_bar + x_in[i] * float(pars.m_i[i])
    m_bar = m_bar / x_sum
    rho_S = rho * m_bar

    # Group segment mole fractions x_{S,k} = (sum_i x_i nu_ik vst_k S_k) / (sum_i x_i m_i)
    inv_den = 1.0 / (x_sum * m_bar)
    x_S: list[Any] = []
    for k in range(ng):
        acc: Any = 0.0
        for i in range(nc):
            mik = float(pars.mu_ik[i, k])
            if mik != 0.0:
                acc = acc + x_in[i] * mik
        x_S.append(acc * inv_den)

    # Moment densities zeta_0..zeta_3
    z0: Any = 0.0
    z1: Any = 0.0
    z2: Any = 0.0
    z3: Any = 0.0
    for k in range(ng):
        xk = x_S[k]
        dk = d_g[k]
        dk2 = dk * dk
        z0 = z0 + xk
        z1 = z1 + xk * dk
        z2 = z2 + xk * dk2
        z3 = z3 + xk * (dk2 * dk)
    fac = _PI_6 * rho_S
    z0 = fac * z0
    z1 = fac * z1
    z2 = fac * z2
    z3 = fac * z3

    # Hard-sphere term (BMCSL)
    om = 1.0 - z3
    u = 1.0 / om
    log_u = _ad_log(u)
    if _val_of(z3) < _ETA_SERIES:
        psi: Any = 0.0
        zp: Any = 1.0
        for c in _PSI:
            psi = psi + c * zp
            zp = zp * z3
    else:
        psi = u * u / z3 - log_u / (z3 * z3)
    phi_hs = (3.0 * z1 * z2 * u + z2 * z2 * z2 * psi + z0 * log_u) / _PI_6

    # Hypothetical packing fractions zeta_X and zeta_st
    zx_acc: Any = 0.0
    zst_acc: Any = 0.0
    for k, l, mult in pars.group_pairs:
        wkl = mult * x_S[k] * x_S[l]
        dkl = d_g[k] if k == l else 0.5 * (d_g[k] + d_g[l])
        zx_acc = zx_acc + wkl * (dkl * dkl * dkl)
        sig_kl = float(pars.sigma_kl[k, l])
        zst_acc = zst_acc + wkl * (sig_kl * sig_kl * sig_kl)
    zx = fac * zx_acc
    zst = fac * zst_acc
    zst2 = zst * zst
    zst5 = zst2 * zst2 * zst
    zst8 = zst5 * zst2 * zst
    khs, _ = _khs_and_drho(zx)

    # Dispersion term (group-group)
    a1: Any = 0.0
    a2: Any = 0.0
    a3: Any = 0.0
    cc = pars.coef_cache
    for k, l, mult in pars.group_pairs:
        wkl = mult * x_S[k] * x_S[l]
        if _val_of(wkl) == 0.0 and not isinstance(wkl, _Grad):
            continue
        eps = float(pars.eps_kl[k, l])
        la = float(pars.la_kl[k, l])
        lr = float(pars.lr_kl[k, l])
        sig = float(pars.sigma_kl[k, l])
        C = float(pars.C_kl[k, l])
        dkl = d_g[k] if k == l else 0.5 * (d_g[k] + d_g[l])
        x0 = sig / dkl
        dkl3 = dkl * dkl * dkl
        x0_la = _ad_pow(x0, la)
        x0_lr = _ad_pow(x0, lr)

        ab_a = _a1s_and_B(la, cc[la], x0, zx)
        ab_r = _a1s_and_B(lr, cc[lr], x0, zx)
        a1_kl = (2.0 * _PI * eps * dkl3 * C) * rho_S * (x0_la * ab_a - x0_lr * ab_r)

        f1, f2, f3, f4, f5, f6 = (float(v) for v in pars.f_kl[k, l])
        chi = f1 * zst + f2 * zst5 + f3 * zst8
        ab_2a = _a1s_and_B(2.0 * la, cc[2.0 * la], x0, zx)
        ab_ar = _a1s_and_B(la + lr, cc[la + lr], x0, zx)
        ab_2r = _a1s_and_B(2.0 * lr, cc[2.0 * lr], x0, zx)
        a2_kl = (_PI * eps * eps * dkl3 * C * C) * khs * (1.0 + chi) * rho_S * (
            x0_la * x0_la * ab_2a - 2.0 * x0_la * x0_lr * ab_ar + x0_lr * x0_lr * ab_2r
        )
        a3_kl = (-eps * eps * eps * f4) * zst * _ad_exp(zst * (f5 + f6 * zst))

        a1 = a1 + wkl * a1_kl
        a2 = a2 + wkl * a2_kl
        a3 = a3 + wkl * a3_kl

    phi_disp = rho_S * (a1 / T + a2 / (T * T) + a3 / (T * T * T))

    # Chain term (component effective parameters)
    khs_c, rhoS_dkhs = _khs_and_drho(zx)
    phi_chain: Any = 0.0
    for i in range(nc):
        mi = float(pars.m_i[i])
        if mi == 1.0:
            continue
        eps = float(pars.eps_bar[i])
        la = float(pars.la_bar[i])
        lr = float(pars.lr_bar[i])
        sig = float(pars.sig_bar[i])
        C = float(pars.C_bar[i])
        alpha = float(pars.alpha_bar[i])
        di = d_bar[i]
        x0 = sig / di
        tau = eps / T
        x0_la = _ad_pow(x0, la)
        x0_lr = _ad_pow(x0, lr)
        x0_2a = x0_la * x0_la
        x0_ar = x0_la * x0_lr
        x0_2r = x0_lr * x0_lr

        ab_a, dab_a = _a1s_B_with_drho(la, cc[la], x0, zx)
        ab_r, dab_r = _a1s_B_with_drho(lr, cc[lr], x0, zx)
        da1 = C * (x0_la * dab_a - x0_lr * dab_r)
        g1 = 3.0 * da1 - C * (la * x0_la * ab_a - lr * x0_lr * ab_r)

        ab_2a, dab_2a = _a1s_B_with_drho(2.0 * la, cc[2.0 * la], x0, zx)
        ab_ar, dab_ar = _a1s_B_with_drho(la + lr, cc[la + lr], x0, zx)
        ab_2r, dab_2r = _a1s_B_with_drho(2.0 * lr, cc[2.0 * lr], x0, zx)
        da2 = 0.5 * C * C * (
            rhoS_dkhs * (x0_2a * ab_2a - 2.0 * x0_ar * ab_ar + x0_2r * ab_2r)
            + khs_c * (x0_2a * dab_2a - 2.0 * x0_ar * dab_ar + x0_2r * dab_2r)
        )
        gMCA2 = 3.0 * da2 - khs_c * C * C * (
            lr * x0_2r * ab_2r - (la + lr) * x0_ar * ab_ar + la * x0_2a * ab_2a
        )
        theta_c = _expm1_ad(tau)
        gamma_c = (10.0 * (-math.tanh(10.0 * (0.57 - alpha)) + 1.0)) * zst * theta_c * _ad_exp(
            zst * (-6.7 - 8.0 * zst)
        )
        g_hs = _g_hs_mie(x0, zx)
        log_g = _ad_log(g_hs) + (tau * g1 + tau * tau * (1.0 + gamma_c) * gMCA2) / g_hs
        phi_chain = phi_chain - (x_in[i] * (mi - 1.0)) * (rho / x_sum) * log_g

    if return_split:
        return phi_hs + phi_disp, phi_chain, phi_hs + phi_disp + phi_chain
    return phi_hs + phi_disp + phi_chain


# ---------------------------------------------------------------------------
# Isotherm wrapper (caches state-dependent quantities at fixed T, x)
# ---------------------------------------------------------------------------

class _Isotherm:
    """SAFT-gamma-Mie ``Phi`` at fixed temperature ``T`` and mole fractions ``x``."""

    def __init__(self, T: float, x: np.ndarray, pars: _MixturePars) -> None:
        self.T = float(T)
        self.x = np.asarray(x, dtype=float)
        self.pars = pars
        ng = len(pars.gnames)
        nc = pars.n

        self.d_g = [
            _d_mie(self.T, float(pars.la_g[k]), float(pars.lr_g[k]), float(pars.eps_g[k]), float(pars.sig_g[k]))
            for k in range(ng)
        ]
        self.d_bar: list[float] = []
        for i in range(nc):
            zi = pars.z_ik[i]
            di3 = 0.0
            for k in range(ng):
                zk = float(zi[k])
                if zk == 0.0:
                    continue
                dk = self.d_g[k]
                di3 += zk * zk * dk ** 3
                for l in range(k):
                    zl = float(zi[l])
                    if zl == 0.0:
                        continue
                    di3 += 0.25 * zk * zl * (dk + self.d_g[l]) ** 3
            self.d_bar.append(di3 ** (1.0 / 3.0))

        self.m_bar = float(self.x @ pars.m_i)
        self.x_S = (self.x @ pars.mu_ik) / self.m_bar
        d_arr = np.asarray(self.d_g, dtype=float)
        # zeta_3 = eta_factor * rho, zeta_X = c_X * rho, rho_r = c_r * rho
        self.eta_factor = _PI_6 * self.m_bar * float(self.x_S @ (d_arr ** 3))
        c_x = 0.0
        sig3_x = 0.0
        for k, l, mult in pars.group_pairs:
            w = mult * float(self.x_S[k] * self.x_S[l])
            dkl = self.d_g[k] if k == l else 0.5 * (self.d_g[k] + self.d_g[l])
            c_x += w * (dkl ** 3)
            sig3_x += w * float(pars.sigma_kl[k, l] ** 3)
        self.c_X = _PI_6 * self.m_bar * c_x
        self.sig3_x = sig3_x
        self.c_r = self.m_bar * sig3_x  # rho_r = rho_S * sig3_x = c_r * rho
        self.eta_max = min(_MAX_ETA, _MAX_ETA * self.eta_factor / max(self.c_X, 1e-30))

        # Association precomputation
        self.pairs: list[tuple[int, int, float, list[float]]] = []
        self.X: list[float] | None = None
        if pars.has_assoc:
            comp = pars.site_comp
            w = self.x[comp] * pars.site_mult
            self.active = np.flatnonzero(w > 0.0)
            self.w = w[self.active].tolist()
            self.bond = pars.site_bondvol * np.expm1(pars.site_eps / self.T)
            act = self.active.tolist()
            I_coefs_cache: dict[tuple[int, int], list[float]] = {}
            for a, ia in enumerate(act):
                ci = int(comp[ia])
                for b, jb in enumerate(act[:a + 1]):
                    K_val = float(self.bond[ia, jb])
                    if K_val == 0.0:
                        continue
                    cj = int(comp[jb])
                    pk = (ci, cj) if ci <= cj else (cj, ci)
                    if pk not in I_coefs_cache:
                        I_coefs_cache[pk] = _dufal_I_coefs(self.T / float(pars.eps_bar_ij[ci, cj]))
                    self.pairs.append((a, b, self.w[a] * self.w[b] * K_val, I_coefs_cache[pk]))

    def _poly_rho(self, coefs: list[float], rho_r: float) -> tuple[float, float, float]:
        """Evaluate ``I(rho_r)`` and its first two derivatives w.r.t. ``rho_r``."""
        p = p1 = p2 = 0.0
        for c in reversed(coefs):
            p2 = p2 * rho_r + p1
            p1 = p1 * rho_r + p
            p = p * rho_r + c
        return p, p1, 2.0 * p2

    def association(self, rho: float) -> tuple[float, float, float, list[float], list[list[float]]]:
        w, m = self.w, len(self.w)
        cr = self.c_r
        rho_r = cr * rho
        r2 = rho * rho
        K = [[0.0] * m for _ in w]
        K1 = [[0.0] * m for _ in w]
        K2 = [[0.0] * m for _ in w]
        for a, b, kw, coefs in self.pairs:
            I0, I1r, I2r = self._poly_rho(coefs, rho_r)
            I1 = cr * I1r
            I2 = cr * cr * I2r
            K[a][b] = K[b][a] = kw * r2 * I0
            K1[a][b] = K1[b][a] = kw * (2.0 * rho * I0 + r2 * I1)
            K2[a][b] = K2[b][a] = kw * (2.0 * I0 + 4.0 * rho * I1 + r2 * I2)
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
        rj = Jet2(rho, 1.0, 0.0)
        p = _nonassoc_eval(self.T, rj, self.x.tolist(), self.pars, self.d_g, self.d_bar)
        phi, phi_r, phi_rr = float(p.v), float(p.d1), float(p.d2)
        if self.pairs:
            pa, pa_r, pa_rr, _, _ = self.association(rho)
            phi += pa
            phi_r += pa_r
            phi_rr += pa_rr
        return phi, phi_r, phi_rr

    def pressure(self, rho: float) -> tuple[float, float]:
        phi, phi_r, phi_rr = self.phi(rho)
        rt = R * self.T / _RHO_CONV
        return rt * (rho * (1.0 + phi_r) - phi), rt * (1.0 + rho * phi_rr)

    def dphi_dn(self, rho: float) -> tuple[np.ndarray, np.ndarray]:
        nc = self.pars.n
        # rho_i = rho * x_i; differentiate w.r.t. rho_i at fixed T, V
        x_ad = [_Grad(rho * float(self.x[i]), np.eye(1, nc, i)[0]) for i in range(nc)]
        rho_tot = _Grad(rho, np.ones(nc, dtype=float))
        p_na = _nonassoc_eval(self.T, rho_tot, x_ad, self.pars, self.d_g, self.d_bar)
        out = np.array(p_na.g, dtype=float)

        pars = self.pars
        X = np.ones(len(pars.site_comp), dtype=float)
        if pars.has_assoc:
            act = self.active
            if self.pairs:
                self.association(rho)
            Xa = np.array(self.X, dtype=float) if self.pairs else np.ones(len(act), dtype=float)
            X[act] = Xa
            comp = pars.site_comp
            rho_r = self.c_r * rho
            # Build I_ij(T, rho_r) and dI_ij/drho_r for all component pairs
            I_mat = np.zeros((nc, nc), dtype=float)
            Ir_mat = np.zeros((nc, nc), dtype=float)
            for i in range(nc):
                for j in range(i, nc):
                    coefs = _dufal_I_coefs(self.T / float(pars.eps_bar_ij[i, j]))
                    I0, I1r, _ = self._poly_rho(coefs, rho_r)
                    I_mat[i, j] = I_mat[j, i] = I0
                    Ir_mat[i, j] = Ir_mat[j, i] = I1r
            # Site-site I and dI/drho_r
            I_s = I_mat[np.ix_(comp[act], comp[act])]
            Ir_s = Ir_mat[np.ix_(comp[act], comp[act])]
            bound = np.array(self.w, dtype=float) * Xa * rho
            bond_act = self.bond[np.ix_(act, act)]
            absent = self.x[comp] == 0.0
            if np.any(absent):
                abs_idx = np.flatnonzero(absent)
                I_abs = I_mat[np.ix_(comp[abs_idx], comp[act])]
                X[abs_idx] = 1.0 / (1.0 + (self.bond[np.ix_(abs_idx, act)] * I_abs) @ bound)
            np.add.at(out, comp, pars.site_mult * np.log(X))

            # Chain-rule term through rho_r = sum_i rho_i * m_i * sigma_x^3:
            # dPhi_assoc/drho_r = -0.5 * sum_{a,b in act} bound_a * bound_b * K_ab * dI_ab/drho_r
            dPhi_drhor = -0.5 * float(bound @ (bond_act * Ir_s) @ bound)
            if dPhi_drhor != 0.0:
                # drho_r / drho_i = m_i * (2 sum_k z_ik sum_l x_S,l sig_kl^3 - sig3_x)
                sig3_x_vec = pars.sigma_kl ** 3 @ self.x_S  # (ng,)
                dm_sig = pars.mu_ik @ (2.0 * sig3_x_vec) - pars.m_i * self.sig3_x
                out += dPhi_drhor * dm_sig

        return out, X

    def association_dT(self, rho: float) -> tuple[float, float, float]:
        """Exact ``(dPhi/dT, d2Phi/dT2, d2Phi/dTdrho)`` of association."""
        _, _, _, dX, M = self.association(rho)
        pars, X, act = self.pars, np.array(self.X, dtype=float), self.active
        comp = pars.site_comp[act]
        m = len(act)
        cr = self.c_r
        rho_r = cr * rho
        r2 = rho * rho
        Tj = Jet2(self.T, 1.0, 0.0)
        K_d1 = np.zeros((m, m), dtype=float)
        K_d2 = np.zeros((m, m), dtype=float)
        K1_d1 = np.zeros((m, m), dtype=float)
        for a, ia in enumerate(act):
            ci = int(comp[a])
            for b, jb in enumerate(act[:a + 1]):
                bv = float(pars.site_bondvol[ia, jb])
                if bv == 0.0:
                    continue
                cj = int(comp[b])
                eps_ab = float(pars.site_eps[ia, jb])
                kw = self.w[a] * self.w[b] * bv
                Tr = Tj / float(pars.eps_bar_ij[ci, cj])
                coefs = _dufal_I_coefs(Tr)
                I0: Jet2 = Jet2(0.0, 0.0, 0.0)
                I1r: Jet2 = Jet2(0.0, 0.0, 0.0)
                for c in reversed(coefs):
                    I1r = I1r * rho_r + I0
                    I0 = I0 * rho_r + c
                I1 = I1r * cr
                f = jet_exp(eps_ab / Tj) - 1.0
                K_ab = (kw * r2) * (I0 * f)
                K1_ab = kw * ((2.0 * rho) * I0 + r2 * I1) * f
                K_d1[a, b] = K_d1[b, a] = float(K_ab.d1)
                K_d2[a, b] = K_d2[b, a] = float(K_ab.d2)
                K1_d1[a, b] = K1_d1[b, a] = float(K1_ab.d1)

        res = -(K_d1 @ X)
        phi_TT = float(res @ np.array(solve_spd(M, res.tolist()))) - 0.5 * float(X @ K_d2 @ X)
        return (
            0.5 * float(X @ res),
            phi_TT,
            float(res @ np.array(dX)) - 0.5 * float(X @ K1_d1 @ X),
        )


def _a_terms(T: float, v_m3: float, x: Sequence[float], pars: _MixturePars) -> tuple[float, float, float]:
    """Return ``(a_mono, a_chain, a_assoc)`` [dimensionless ``A / (n R T)``] for verification."""
    x_arr = np.asarray(x, dtype=float)
    x_arr = x_arr / float(x_arr.sum())
    rho = _RHO_CONV / float(v_m3)
    iso = _Isotherm(T, x_arr, pars)
    p_m, p_c, _ = _nonassoc_eval(T, rho, x_arr.tolist(), pars, iso.d_g, iso.d_bar, return_split=True)
    p_a = iso.association(rho)[0] if iso.pairs else 0.0
    return float(p_m / rho), float(p_c / rho), float(p_a / rho)


# ---------------------------------------------------------------------------
# Density root solvers (in packing fraction eta = zeta_3)
# ---------------------------------------------------------------------------

def _eval_eta(eta: float, P_spec: float, iso: _Isotherm) -> tuple[float, float]:
    P, dP_drho = iso.pressure(eta / iso.eta_factor)
    return P - P_spec, dP_drho / iso.eta_factor


def _find_liquid_root(P_spec: float, iso: _Isotherm) -> float | None:
    eta_max = iso.eta_max
    hi = min(0.52, 0.75 * eta_max)
    for _ in range(30):
        f, df = _eval_eta(hi, P_spec, iso)
        if f > 0.0 and df > 0.0:
            break
        hi = 0.5 * (hi + eta_max)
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
                try:
                    eta_spin = brentq(lambda z: _eval_eta(z, P_spec, iso)[1], eta, hi, xtol=1e-12, rtol=1e-12)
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
                try:
                    eta_spin = brentq(lambda z: _eval_eta(z, P_spec, iso)[1], left, eta, xtol=1e-12, rtol=1e-12)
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
    T, ef = iso.T, iso.eta_factor
    eta_L = _find_liquid_root(P_spec, iso)
    single = eta_L is not None and P_spec * _RHO_CONV * ef > 0.8 * eta_L * R * T
    eta_V = eta_L if single else _find_vapor_root(P_spec, iso, min(0.72, iso.eta_max) if eta_L is None else eta_L)

    if not single and None not in (eta_L, eta_V) and abs(eta_V - eta_L) <= 1e-9 * eta_L:
        eta_mid = 0.5 * eta_L
        if eta_mid > 0.0 and _eval_eta(eta_mid, P_spec, iso)[1] <= 0.0:
            left = 1e-14 * eta_mid
            try:
                eta_spin = brentq(lambda z: _eval_eta(z, P_spec, iso)[1], left, eta_mid, xtol=1e-12, rtol=1e-12)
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
        raise DensityRootError(f"SAFT-gamma-Mie: failed to find density root at T={T} K, P={P_spec} Pa")

    rho_L = eta_L / ef
    rho_V = eta_V / ef
    z_L = _RHO_CONV * P_spec / (rho_L * R * T)
    z_V = _RHO_CONV * P_spec / (rho_V * R * T)
    if z_L > z_V:
        z_L, z_V, rho_L, rho_V = z_V, z_L, rho_V, rho_L
    return float(z_L), float(z_V), float(rho_L), float(rho_V)


# ---------------------------------------------------------------------------
# EOS evaluation & public model factory
# ---------------------------------------------------------------------------

def _resolve_groups(comp, table: SAFTGammaMieParameters | None) -> dict[str, int]:
    groups = _component_sgm_groups(comp, table=table)
    if groups is None:
        tbl = _resolve_table(table)
        raise ValueError(
            f"SAFT-gamma-Mie: component {getattr(comp, 'name', comp)!r} is not covered by {tbl.variant} groups"
        )
    return groups


def _evaluate_sgm(
    mixture: Mixture,
    thermo: ThermoModel,
    *,
    table: SAFTGammaMieParameters | None = None,
    assoc_combining: str = "none",
) -> tuple[EOSResult, np.ndarray]:
    T = float(mixture.temperature)
    P_spec = float(mixture.pressure)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"SAFT-gamma-Mie: temperature must be positive and finite, got {T!r}")
    if not (math.isfinite(P_spec) and P_spec > 0.0):
        raise ValueError(f"SAFT-gamma-Mie: pressure must be positive and finite, got {P_spec!r}")

    tbl = _resolve_table(table)
    components = mixture.components
    n = len(components)
    x = np.asarray(mixture.mole_fraction, dtype=float)
    comp_groups = [_resolve_groups(c, table=table) for c in components]

    pars = _mixture_pars(comp_groups, tbl, assoc_combining)
    _warn_coverage(pars)
    iso = _Isotherm(T, x, pars)
    z_liq, z_vap, rho_liq, rho_vap = _solve_roots_eta(P_spec, iso)
    Z = z_liq if thermo.phase == "liquid" else z_vap
    rho = rho_liq if thermo.phase == "liquid" else rho_vap
    v = _RHO_CONV / rho

    fugacity = np.zeros(n, dtype=float)
    X_all = np.ones(0, dtype=float)
    if thermo.compute_fugacity:
        dphi_dn, X_all = iso.dphi_dn(rho)
        fugacity = np.exp(dphi_dn - math.log(Z))

    if not thermo.compute_residuals:
        return EOSResult(z_liq=float(z_liq), z_vap=float(z_vap), Z=float(Z), fugacity=fugacity), X_all

    phi, _, phi_rr = iso.phi(rho)
    x_list = x.tolist()
    along_T = _nonassoc_eval(Jet2(T, 1.0, 0.0), rho, x_list, pars)
    both = _nonassoc_eval(Jet2(T, T, 0.0), Jet2(rho, rho, 0.0), x_list, pars)
    along_rho = _nonassoc_eval(T, Jet2(rho, rho, 0.0), x_list, pars, iso.d_g, iso.d_bar)
    phi_T, phi_TT = float(along_T.d1), float(along_T.d2)
    phi_Tr = (float(both.d2) - T * T * phi_TT - float(along_rho.d2)) / (2.0 * T * rho)
    if iso.pairs:
        a_T, a_TT, a_Tr = iso.association_dT(rho)
        phi_T += a_T
        phi_TT += a_TT
        phi_Tr += a_Tr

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


def saft_gamma_mie_model(
    *,
    table: SAFTGammaMieParameters | None = None,
    assoc_combining: str = "none",
) -> Callable[[Mixture, ThermoModel], EOSResult]:
    """Build a heteronuclear SAFT-gamma-Mie equation-of-state function.

    Parameters
    ----------
    table : SAFTGammaMieParameters, optional
        Custom or extended parameter table (see :func:`extend_saft_gamma_mie`).
    assoc_combining : {"none", "dufal", "cr1"}, optional
        Combining rule for cross-association pairs not tabulated in ``table.assoc``
        (default ``"none"``, matching Clapeyron.jl's SAFT-gamma-Mie default).

    Notes
    -----
    A ``RuntimeWarning`` names the pairs of groups in a mixture that have no fitted unlike energy, and those of
    a hydrogen-bond donor and an acceptor that do not bond in the table.
    """
    from .pure import _estimate_critical_from_groups, _pure_vp_from_groups

    if assoc_combining not in ("none", "dufal", "cr1"):
        raise ValueError(
            f"saft_gamma_mie_model: unknown assoc_combining {assoc_combining!r}; "
            "expected 'none', 'dufal', or 'cr1'"
        )
    tbl = _resolve_table(table)

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> EOSResult:
        """Heteronuclear SAFT-gamma-Mie group-contribution equation of state."""
        return _evaluate_sgm(mixture, thermo, table=tbl, assoc_combining=assoc_combining)[0]

    def _pure_vp_hook(component, T: float, *, tol: float = 1e-10, max_iter: int = 200) -> float:
        groups = _resolve_groups(component, table=tbl)
        _warn_coverage(_mixture_pars([groups], tbl, assoc_combining))
        return _pure_vp_from_groups(groups, T, tbl, assoc_combining=assoc_combining, tol=tol, max_iter=max_iter)

    def _est_crit_hook(component) -> tuple[float, float, float]:
        groups = _resolve_groups(component, table=tbl)
        return _estimate_critical_from_groups(tuple(sorted(groups.items())), tbl, assoc_combining)

    eos.__name__ = "saftgammamieeos"
    eos.table = tbl
    eos.assoc_combining = assoc_combining
    eos._pure_vapor_pressure = _pure_vp_hook
    eos._estimate_critical = _est_crit_hook
    return eos


#: Default heteronuclear SAFT-gamma-Mie equation of state.
saftgammamieeos = saft_gamma_mie_model()


def saft_gamma_mie_monomer_fraction(
    mixture: Mixture,
    thermo: ThermoModel | None = None,
    phase: Phase | None = None,
    *,
    table: SAFTGammaMieParameters | None = None,
    assoc_combining: str | None = None,
) -> np.ndarray:
    """Fraction of each component's molecules that are unbonded (monomers) in SAFT-gamma-Mie."""
    if thermo is not None:
        eos_fn = thermo.eos
        tbl = table if table is not None else getattr(eos_fn, "table", None)
        ac = assoc_combining if assoc_combining is not None else getattr(eos_fn, "assoc_combining", "none")
        ph = phase if phase is not None else thermo.phase
    else:
        tbl = table
        ac = "none" if assoc_combining is None else assoc_combining
        ph = "liquid" if phase is None else phase

    resolved_tbl = _resolve_table(tbl)
    th = ThermoModel(eos=saftgammamieeos, phase=ph, compute_fugacity=True, compute_residuals=False)
    _, X_all = _evaluate_sgm(mixture, th, table=resolved_tbl, assoc_combining=ac)
    comp_groups = [_resolve_groups(c, table=resolved_tbl) for c in mixture.components]
    pars = _mixture_pars(comp_groups, resolved_tbl, ac)
    x_mono = np.ones(len(comp_groups), dtype=float)
    for pos, (ci, mult) in enumerate(zip(pars.site_comp.tolist(), pars.site_mult.tolist())):
        x_mono[ci] *= float(X_all[pos]) ** mult
    return x_mono
