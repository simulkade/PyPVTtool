"""PC(P)-SAFT and homosegmented GC-PC-SAFT equation of state.

Implements the Perturbed-Chain Polar Statistical Associating Fluid Theory
(PC(P)-SAFT) equation of state in pure NumPy/SciPy:

* Hard-sphere reference (Boublík 1970; Mansoori et al. 1971, BMCSL)
* Hard-chain contribution (Gross & Sadowski 2001)
* Dispersion contribution with symmetric ``k_ij(T)`` (Gross & Sadowski 2001)
* Wertheim association with Wolbach–Sandler cross-combining and the
  Michelsen (2006) modified-Newton solver (Gross & Sadowski 2002)
* Dipolar contribution (Gross & Vrabec 2006)
* Quadrupolar contribution (Gross 2005)
* Dipole–quadrupole cross contribution (Vrabec & Gross 2008, ``DQ35``/``DQ44``)
* Homosegmented group-contribution PC-SAFT from SMILES/groups
  (Sauer, Stavrou & Gross 2014; Rehner et al. 2023)

All residual thermodynamic properties and fugacity coefficients use exact
analytical / forward-mode automatic differentiation (no finite differences).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R
from pvttool._jet import Jet2
from pvttool.classes.bip import BIP
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PROPERTIES
from pvttool.eos.cpa import CPA_SCHEMES, _BONDING_PAIRS, _solve_active_X

_DATA_DIR = Path(__file__).parent.parent / "data"
_PURE_DATA = _DATA_DIR / "pcsaft.json"
_GC_DATA = _DATA_DIR / "gc_pcsaft.json"

#: Exact SI Avogadro constant [mol^-1] and Boltzmann constant [J/K].
N_A = 6.02214076e23
K_B = R / N_A  # 1.380649e-23
#: Conversion from molar volume [m^3/mol] to number density [A^-3]: rho = _RHO_CONV / v.
_RHO_CONV = N_A * 1e-30
#: Polar conversion factor [K * A^3 / D^2].
C_POL = 1e-19 / K_B
_PI = math.pi
_PI_6 = _PI / 6.0
_PI_SQ_43 = 4.0 * _PI * (_PI / 3.0)
_MAX_ETA = 0.74

#: Supported association site schemes (shared with sCPA).
PCSAFT_SCHEMES = CPA_SCHEMES

# ---------------------------------------------------------------------------
# Universal constants (Gross & Sadowski 2001; Gross 2005; Gross & Vrabec 2006)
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

# Dipole (Gross & Vrabec 2006)
_AD = (
    (0.30435038064, 0.95346405973, -1.16100802773),
    (-0.13585877707, -1.83963831920, 4.52586067320),
    (1.44933285154, 2.01311801180, 0.97512223853),
    (0.35569769252, -7.37249576667, -12.2810377713),
    (-2.06533084541, 8.23741345333, 5.93975747420),
)
_BD = (
    (0.21879385627, -0.58731641193, 3.48695755800),
    (-1.18964307357, 1.24891317047, -14.9159739347),
    (1.16268885692, -0.50852797392, 15.3720218600),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)
_CD = (
    (-0.06467735252, -0.95208758351, -0.62609792333),
    (0.19758818347, 2.99242575222, 1.29246858189),
    (-0.80875619458, -2.38026356489, 1.65427830900),
    (0.69028490492, -0.27012609786, -3.43967436378),
)

# Quadrupole (Gross 2005)
_AQ = (
    (1.237830788, 1.285410878, 1.794295401),
    (2.435503144, -11.46561451, 0.769510293),
    (1.633090469, 22.08689285, 7.264792255),
    (-1.611815241, 7.46913832, 94.48669892),
    (6.977118504, -17.19777208, -77.1484579),
)
_BQ = (
    (0.454271755, -0.813734006, 6.868267516),
    (-4.501626435, 10.06402986, -5.173223765),
    (3.585886783, -10.87663092, -17.2402066),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)
_CQ = (
    (-0.500043713, 2.000209381, 3.135827145),
    (6.531869153, -6.78386584, 7.247588801),
    (-16.01477983, 20.38324603, 3.075947834),
    (14.42597018, -10.89598394, 0.0),
)

# Dipole-Quadrupole (Vrabec & Gross 2008)
_ALPHA_DQ = 1.1937350
_ADQ = (
    (0.697094963, -0.673459279, 0.670340770),
    (-0.633554144, -1.425899106, -4.338471826),
    (2.945509028, 4.19441392, 7.234168360),
    (-1.467027314, 1.0266216, 0.0),
)
_BDQ = (
    (-0.484038322, 0.67651011, -1.167560146),
    (1.970405465, -3.013867512, 2.13488432),
    (-2.118572671, 0.46742656, 0.0),
    (0.0, 0.0, 0.0),
)
_CDQ = (
    (0.795009692, -2.099579397),
    (3.386863396, -5.941376392),
    (0.475106328, -0.178820384),
)

# ---------------------------------------------------------------------------
# Internal AD primitives (scalar hyper-dual for d^2/dTd rho, vector dual for d/drho_i)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _Dual2D:
    """Bivariate first-order hyper-dual carrying ``(v, dT, dr, dTr)``."""

    __array_ufunc__ = None

    v: float
    dT: float = 0.0
    dr: float = 0.0
    dTr: float = 0.0

    def __neg__(self) -> "_Dual2D":
        return _Dual2D(-self.v, -self.dT, -self.dr, -self.dTr)

    def __add__(self, other: Any) -> "_Dual2D":
        if isinstance(other, _Dual2D):
            return _Dual2D(self.v + other.v, self.dT + other.dT, self.dr + other.dr, self.dTr + other.dTr)
        return _Dual2D(self.v + other, self.dT, self.dr, self.dTr)

    def __radd__(self, other: Any) -> "_Dual2D":
        return _Dual2D(other + self.v, self.dT, self.dr, self.dTr)

    def __sub__(self, other: Any) -> "_Dual2D":
        if isinstance(other, _Dual2D):
            return _Dual2D(self.v - other.v, self.dT - other.dT, self.dr - other.dr, self.dTr - other.dTr)
        return _Dual2D(self.v - other, self.dT, self.dr, self.dTr)

    def __rsub__(self, other: Any) -> "_Dual2D":
        return _Dual2D(other - self.v, -self.dT, -self.dr, -self.dTr)

    def __mul__(self, other: Any) -> "_Dual2D":
        if isinstance(other, _Dual2D):
            return _Dual2D(
                self.v * other.v,
                self.dT * other.v + self.v * other.dT,
                self.dr * other.v + self.v * other.dr,
                self.dTr * other.v + self.dT * other.dr + self.dr * other.dT + self.v * other.dTr,
            )
        return _Dual2D(self.v * other, self.dT * other, self.dr * other, self.dTr * other)

    def __rmul__(self, other: Any) -> "_Dual2D":
        return _Dual2D(other * self.v, other * self.dT, other * self.dr, other * self.dTr)

    def __truediv__(self, other: Any) -> "_Dual2D":
        if isinstance(other, _Dual2D):
            iv = 1.0 / other.v
            inv = _Dual2D(iv, -other.dT * iv * iv, -other.dr * iv * iv,
                          (2.0 * other.dT * other.dr * iv - other.dTr) * iv * iv)
            return self * inv
        iv = 1.0 / other
        return _Dual2D(self.v * iv, self.dT * iv, self.dr * iv, self.dTr * iv)

    def __rtruediv__(self, other: Any) -> "_Dual2D":
        iv = 1.0 / self.v
        inv = _Dual2D(iv, -self.dT * iv * iv, -self.dr * iv * iv,
                      (2.0 * self.dT * self.dr * iv - self.dTr) * iv * iv)
        return other * inv


@dataclass(frozen=True, slots=True)
class _DualVec:
    """First-order forward-mode vector dual carrying ``(v, grad)``."""

    __array_ufunc__ = None

    v: float
    g: np.ndarray

    def __neg__(self) -> "_DualVec":
        return _DualVec(-self.v, -self.g)

    def __add__(self, other: Any) -> "_DualVec":
        if isinstance(other, _DualVec):
            return _DualVec(self.v + other.v, self.g + other.g)
        return _DualVec(self.v + other, self.g)

    def __radd__(self, other: Any) -> "_DualVec":
        return _DualVec(other + self.v, self.g)

    def __sub__(self, other: Any) -> "_DualVec":
        if isinstance(other, _DualVec):
            return _DualVec(self.v - other.v, self.g - other.g)
        return _DualVec(self.v - other, self.g)

    def __rsub__(self, other: Any) -> "_DualVec":
        return _DualVec(other - self.v, -self.g)

    def __mul__(self, other: Any) -> "_DualVec":
        if isinstance(other, _DualVec):
            return _DualVec(self.v * other.v, self.g * other.v + self.v * other.g)
        return _DualVec(self.v * other, self.g * other)

    def __rmul__(self, other: Any) -> "_DualVec":
        return _DualVec(other * self.v, other * self.g)

    def __truediv__(self, other: Any) -> "_DualVec":
        if isinstance(other, _DualVec):
            q = self.v / other.v
            return _DualVec(q, (self.g - q * other.g) / other.v)
        return _DualVec(self.v / other, self.g / other)

    def __rtruediv__(self, other: Any) -> "_DualVec":
        q = other / self.v
        return _DualVec(q, -q * self.g / self.v)


def _ad_val(u: Any) -> float:
    if isinstance(u, (Jet2, _Dual2D, _DualVec)):
        return float(u.v)
    return float(u)


def _ad_zero(proto: Any) -> Any:
    if isinstance(proto, Jet2):
        return Jet2(0.0, 0.0, 0.0)
    if isinstance(proto, _Dual2D):
        return _Dual2D(0.0, 0.0, 0.0, 0.0)
    if isinstance(proto, _DualVec):
        return _DualVec(0.0, np.zeros_like(proto.g))
    return 0.0


def _ad_exp(u: Any) -> Any:
    if isinstance(u, Jet2):
        e0 = math.exp(float(u.v))
        return Jet2(e0, e0 * u.d1, e0 * (u.d2 + u.d1 * u.d1))
    if isinstance(u, _Dual2D):
        e0 = math.exp(u.v)
        return _Dual2D(e0, e0 * u.dT, e0 * u.dr, e0 * (u.dTr + u.dT * u.dr))
    if isinstance(u, _DualVec):
        e0 = math.exp(u.v)
        return _DualVec(e0, e0 * u.g)
    return math.exp(u)


def _ad_log(u: Any) -> Any:
    if isinstance(u, Jet2):
        l0 = math.log(float(u.v))
        l1 = u.d1 / u.v
        return Jet2(l0, l1, u.d2 / u.v - l1 * l1)
    if isinstance(u, _Dual2D):
        iv = 1.0 / u.v
        return _Dual2D(math.log(u.v), u.dT * iv, u.dr * iv, (u.dTr - u.dT * u.dr * iv) * iv)
    if isinstance(u, _DualVec):
        return _DualVec(math.log(u.v), u.g / u.v)
    return math.log(u)


def _bmcs_psi(z: Any) -> Any:
    """``1 / (z * (1 - z)^2) + ln(1 - z) / z^2`` with removable singularity at ``z = 0``."""
    if _ad_val(z) < 1e-4:
        return 1.5 + z * (
            8.0 / 3.0
            + z * (
                15.0 / 4.0
                + z * (24.0 / 5.0 + z * (35.0 / 6.0 + z * (48.0 / 7.0 + z * (63.0 / 8.0))))
            )
        )
    omz = 1.0 - z
    return 1.0 / (z * omz * omz) + _ad_log(omz) / (z * z)


def _pade(phi2: Any, phi3: Any) -> Any:
    """Padé approximant ``phi2^2 / (phi2 - phi3)`` with exact infinite-dilution derivative limit."""
    v2 = _ad_val(phi2)
    if abs(v2) > 1e-250:
        return phi2 / (1.0 - phi3 / phi2)
    if isinstance(phi2, _DualVec):
        g = np.zeros_like(phi2.g)
        g2 = phi2.g
        g3 = phi3.g if isinstance(phi3, _DualVec) else np.zeros_like(g2)
        mask = np.abs(g2) > 0.0
        denom = g2[mask] - g3[mask]
        ok = np.abs(denom) > 0.0
        idx = np.flatnonzero(mask)[ok]
        g[idx] = g2[idx] * g2[idx] / denom[ok]
        return _DualVec(0.0, g)
    return _ad_zero(phi2)


# ---------------------------------------------------------------------------
# Public parameter dataclass & database loaders
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PCSAFTParameters:
    """Pure-component PC(P)-SAFT parameters.

    Parameters
    ----------
    m : float
        Segment number [-].
    sigma : float
        Temperature-independent segment diameter [Å].
    epsilon_k : float
        Dispersion energy parameter ``epsilon / k_B`` [K].
    mu : float, optional
        Dipole moment [Debye] (default 0.0).
    q : float, optional
        Quadrupole moment [Debye·Å] (default 0.0).
    epsilon_k_ab : float, optional
        Association energy parameter ``epsilon^{AB} / k_B`` [K] (default 0.0).
    kappa_ab : float, optional
        Association volume parameter [-] (default 0.0).
    scheme : str or None, optional
        Association scheme name in :data:`PCSAFT_SCHEMES`, or ``None`` for non-associating.
    sites : tuple, optional
        Explicit association site entries ``(na, nb, nc, epsilon_k_ab, kappa_ab)`` for
        multi-group GC molecules (overrides ``scheme`` when non-empty).
    """

    m: float
    sigma: float
    epsilon_k: float
    mu: float = 0.0
    q: float = 0.0
    epsilon_k_ab: float = 0.0
    kappa_ab: float = 0.0
    scheme: str | None = None
    sites: tuple[tuple[float, float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not (math.isfinite(self.m) and self.m > 0.0):
            raise ValueError(f"PCSAFTParameters: m must be positive and finite, got {self.m!r}")
        if not (math.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(f"PCSAFTParameters: sigma must be positive and finite, got {self.sigma!r}")
        if not (math.isfinite(self.epsilon_k) and self.epsilon_k > 0.0):
            raise ValueError(f"PCSAFTParameters: epsilon_k must be positive and finite, got {self.epsilon_k!r}")
        if not (math.isfinite(self.mu) and self.mu >= 0.0):
            raise ValueError(f"PCSAFTParameters: mu must be non-negative and finite, got {self.mu!r}")
        if not (math.isfinite(self.q) and self.q >= 0.0):
            raise ValueError(f"PCSAFTParameters: q must be non-negative and finite, got {self.q!r}")
        if not (math.isfinite(self.epsilon_k_ab) and self.epsilon_k_ab >= 0.0):
            raise ValueError(f"PCSAFTParameters: epsilon_k_ab must be non-negative and finite, got {self.epsilon_k_ab!r}")
        if not (math.isfinite(self.kappa_ab) and self.kappa_ab >= 0.0):
            raise ValueError(f"PCSAFTParameters: kappa_ab must be non-negative and finite, got {self.kappa_ab!r}")
        if self.scheme is not None and self.scheme not in PCSAFT_SCHEMES:
            raise ValueError(
                f"PCSAFTParameters: unknown association scheme {self.scheme!r}; "
                f"expected one of {sorted(PCSAFT_SCHEMES)} or None"
            )
        norm_sites: list[tuple[float, float, float, float, float]] = []
        for entry in self.sites:
            if len(entry) != 5:
                raise ValueError(
                    f"PCSAFTParameters: each site tuple must have 5 floats "
                    f"(na, nb, nc, epsilon_k_ab, kappa_ab), got {entry!r}"
                )
            vals = tuple(float(v) for v in entry)
            if not all(math.isfinite(v) and v >= 0.0 for v in vals):
                raise ValueError(f"PCSAFTParameters: site entries must be non-negative and finite, got {entry!r}")
            norm_sites.append(vals)
        object.__setattr__(self, "sites", tuple(norm_sites))

    def resolved_sites(self) -> tuple[tuple[str, float, float, float], ...]:
        """Return flattened ``(kind, multiplicity, epsilon_k_ab, kappa_ab)`` tuples."""
        out: list[tuple[str, float, float, float]] = []
        if self.sites:
            for na, nb, nc, eps_ab, kap_ab in self.sites:
                if eps_ab <= 0.0 or kap_ab <= 0.0:
                    continue
                if na > 0.0:
                    out.append(("P", na, eps_ab, kap_ab))
                if nb > 0.0:
                    out.append(("N", nb, eps_ab, kap_ab))
                if nc > 0.0:
                    out.append(("A", nc, eps_ab, kap_ab))
        elif self.scheme is not None and self.epsilon_k_ab > 0.0 and self.kappa_ab > 0.0:
            for kind, mult in PCSAFT_SCHEMES[self.scheme]:
                out.append((kind, float(mult), self.epsilon_k_ab, self.kappa_ab))
        return tuple(out)


@functools.lru_cache(maxsize=1)
def _pure_table() -> dict[str, dict[str, Any]]:
    with open(_PURE_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


@functools.lru_cache(maxsize=1)
def _gc_table() -> dict[str, Any]:
    with open(_GC_DATA, encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def _gc_binary_map() -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for row in _gc_table()["binary"]:
        a, b, kij = row["id1"], row["id2"], float(row["k_ij"])
        key = (a, b) if a <= b else (b, a)
        out[key] = kij
    return out


def pcsaft_parameters(cas: str) -> PCSAFTParameters | None:
    """Look up published PC(P)-SAFT parameters by CAS registry number.

    Returns ``None`` if ``cas`` is not present in ``data/pcsaft.json``.
    """
    row = _pure_table().get(cas)
    if row is None:
        return None
    return PCSAFTParameters(
        m=float(row["m"]),
        sigma=float(row["sigma"]),
        epsilon_k=float(row["epsilon_k"]),
        mu=float(row.get("mu", 0.0)),
        q=float(row.get("q", 0.0)),
        epsilon_k_ab=float(row.get("epsilon_k_ab", 0.0)),
        kappa_ab=float(row.get("kappa_ab", 0.0)),
        scheme=row.get("scheme"),
    )


# ---------------------------------------------------------------------------
# Homosegmented GC-PC-SAFT & SMILES fragmentation (Sauer et al. 2014; Rehner et al. 2023)
# ---------------------------------------------------------------------------

def _compiled_smarts():
    from rdkit import Chem

    return _compile_smarts_cached(Chem)


@functools.lru_cache(maxsize=1)
def _compile_smarts_cached(chem_mod) -> list[tuple[str, Any, int | None]]:
    table = _gc_table()
    groups = table["groups"]
    compiled = []
    for gid in table["smarts_order"]:
        entry = groups[gid]
        pat = chem_mod.MolFromSmarts(entry["smarts"])
        if pat is None:
            raise RuntimeError(f"Invalid SMARTS pattern for GC-PC-SAFT group {gid!r}")
        compiled.append((gid, pat, entry.get("max")))
    return compiled


def gc_pcsaft_groups(smiles: str) -> dict[str, int]:
    """Fragment a SMILES string into Sauer, Stavrou & Gross (2014) GC-PC-SAFT groups.

    Requires RDKit (``pip install 'pvttool[groups]'``), imported lazily here.

    Raises
    ------
    ImportError
        If RDKit is not installed.
    ValueError
        If ``smiles`` is invalid, empty, exceeds a group's ``max`` limit, contains
        atoms not covered by the 22 published homosegmented groups, or has another mass
        than the groups found.
    """
    try:
        from rdkit import Chem
    except ImportError as e:
        raise ImportError("GC-PC-SAFT groups from SMILES need RDKit: pip install 'pvttool[groups]' "
                          "(or set Component.unifac_groups['GC-PC-SAFT'])") from e

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("gc_pcsaft_groups: smiles must be a non-empty string")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"gc_pcsaft_groups: invalid SMILES {smiles!r}")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy == 0:
        raise ValueError(f"gc_pcsaft_groups: SMILES {smiles!r} has no heavy atoms")

    covered: set[int] = set()
    counts: dict[str, int] = {}
    for gid, pat, max_count in _compile_smarts_cached(Chem):
        matches = mol.GetSubstructMatches(pat, uniquify=True)
        n_gid = 0
        for match in matches:
            if any(idx in covered for idx in match):
                continue
            covered.update(match)
            n_gid += 1
        if n_gid:
            if max_count is not None and n_gid > max_count:
                raise ValueError(
                    f"gc_pcsaft_groups: {smiles!r} matched {n_gid} copies of group "
                    f"{gid!r} (maximum allowed is {max_count})"
                )
            counts[gid] = n_gid

    if len(covered) != n_heavy:
        uncovered = sorted(
            f"{atom.GetSymbol()}(idx={atom.GetIdx()})"
            for atom in mol.GetAtoms()
            if atom.GetIdx() not in covered
        )
        raise ValueError(
            f"gc_pcsaft_groups: {smiles!r} is not covered by the 22 Sauer et al. (2014) "
            f"groups; uncovered atoms: {', '.join(uncovered)}"
        )

    # The patterns do not check every hydrogen.  Masses by element, so that isotope labels do not matter.
    pt = Chem.GetPeriodicTable()
    mass = sum(pt.GetAtomicWeight(a.GetAtomicNum()) + a.GetTotalNumHs() * pt.GetAtomicWeight(1)
               for a in mol.GetAtoms())
    table = _gc_table()["groups"]
    mass_groups = sum(n * table[gid]["molarweight"] for gid, n in counts.items())
    if abs(mass_groups - mass) > 0.1:
        raise ValueError(f"gc_pcsaft_groups: the groups of {smiles!r}, {counts}, have a mass of "
                         f"{mass_groups:.2f} g/mol, but the molecule {mass:.2f} g/mol")
    return counts


def _as_groups(groups_or_smiles: dict[str, int | float] | str) -> dict[str, float]:
    if isinstance(groups_or_smiles, str):
        raw = gc_pcsaft_groups(groups_or_smiles)
    elif isinstance(groups_or_smiles, dict):
        raw = groups_or_smiles
    else:
        raise TypeError(f"expected dict or SMILES str, got {type(groups_or_smiles).__name__}")
    if not raw:
        raise ValueError("GC-PC-SAFT group dictionary must not be empty")
    table = _gc_table()["groups"]
    out: dict[str, float] = {}
    for gid, cnt in raw.items():
        if gid not in table:
            raise ValueError(f"unknown GC-PC-SAFT group {gid!r}")
        c = float(cnt)
        if not (math.isfinite(c) and c > 0.0):
            raise ValueError(f"GC-PC-SAFT group count for {gid!r} must be positive and finite, got {cnt!r}")
        out[gid] = c
    return out


def gc_pcsaft_parameters(groups_or_smiles: dict[str, int | float] | str) -> PCSAFTParameters:
    """Compute homosegmented GC-PC-SAFT parameters from functional groups or SMILES.

    Uses the Sauer, Stavrou & Gross (2014) combining rules:
    ``m = sum n_g m_g``, ``m * sigma^3 = sum n_g m_g sigma_g^3``,
    ``m * eps_k = sum n_g m_g eps_k_g``, ``mu = sum n_g mu_g``, ``q = sum n_g q_g``.
    """
    groups = _as_groups(groups_or_smiles)
    table = _gc_table()["groups"]

    m = 0.0
    msigma3 = 0.0
    meps = 0.0
    mu = 0.0
    q = 0.0
    site_list: list[tuple[float, float, float, float, float]] = []

    for gid, n in groups.items():
        g = table[gid]
        mg = float(g["m"])
        sig_g = float(g["sigma"])
        eps_g = float(g["epsilon_k"])
        m += n * mg
        msigma3 += n * mg * sig_g * sig_g * sig_g
        meps += n * mg * eps_g
        mu += n * float(g.get("mu", 0.0))
        q += n * float(g.get("q", 0.0))
        for s in g.get("association_sites", []):
            site_list.append((
                n * float(s.get("na", 0.0)),
                n * float(s.get("nb", 0.0)),
                n * float(s.get("nc", 0.0)),
                float(s["epsilon_k_ab"]),
                float(s["kappa_ab"]),
            ))

    if not (math.isfinite(m) and m > 0.0):
        raise ValueError(f"gc_pcsaft_parameters: resulting segment number m={m!r} must be positive")
    if not (math.isfinite(msigma3) and msigma3 > 0.0):
        raise ValueError(
            f"gc_pcsaft_parameters: resulting m*sigma^3={msigma3!r} must be positive"
        )
    sigma = (msigma3 / m) ** (1.0 / 3.0)
    epsilon_k = meps / m
    if not (math.isfinite(epsilon_k) and epsilon_k > 0.0):
        raise ValueError(
            f"gc_pcsaft_parameters: resulting epsilon_k={epsilon_k!r} must be positive"
        )

    scheme: str | None = None
    eps_ab = 0.0
    kap_ab = 0.0
    sites: tuple[tuple[float, float, float, float, float], ...] = ()
    if len(site_list) == 1:
        na, nb, nc, eps_ab, kap_ab = site_list[0]
        if na == 1.0 and nb == 1.0 and nc == 0.0:
            scheme = "2B"
        elif na == 2.0 and nb == 2.0 and nc == 0.0:
            scheme = "4C"
        elif na == 2.0 and nb == 1.0 and nc == 0.0:
            scheme = "3B"
        elif na == 0.0 and nb == 0.0 and nc == 1.0:
            scheme = "1A"
        else:
            sites = tuple(site_list)
    elif len(site_list) > 1:
        sites = tuple(site_list)

    return PCSAFTParameters(
        m=m,
        sigma=sigma,
        epsilon_k=epsilon_k,
        mu=mu,
        q=q,
        epsilon_k_ab=eps_ab,
        kappa_ab=kap_ab,
        scheme=scheme,
        sites=sites,
    )


def gc_pcsaft_kij(
    groups_i: dict[str, int | float] | str,
    groups_j: dict[str, int | float] | str,
    binary_overrides: dict[tuple[str, str], float] | None = None,
) -> float:
    """Compute homosegmented binary interaction parameter ``k_ij`` (Rehner et al. 2023)."""
    gi = _as_groups(groups_i)
    gj = _as_groups(groups_j)
    table = _gc_binary_map()
    if binary_overrides is not None:
        table = dict(table)
        for (a, b), val in binary_overrides.items():
            key = (a, b) if a <= b else (b, a)
            table[key] = float(val)

    num = 0.0
    den = 0.0
    for a, na in gi.items():
        for b, nb in gj.items():
            nab = na * nb
            key = (a, b) if a <= b else (b, a)
            num += nab * table.get(key, 0.0)
            den += nab
    return num / den if den > 0.0 else 0.0


@functools.lru_cache(maxsize=1024)
def _smiles_gc_groups(smiles: str) -> dict[str, int] | None:
    """:func:`gc_pcsaft_groups`, or ``None`` for a molecule that the groups do not cover."""
    try:
        return gc_pcsaft_groups(smiles)
    except ValueError:
        return None


def _component_gc_groups(comp) -> dict[str, float] | None:
    """The groups stored on ``comp``, else those of its SMILES; ``None`` if the groups do not cover it.

    Raises ``ImportError`` if they have to come from the SMILES and RDKit is not installed.
    """
    groups = (getattr(comp, "unifac_groups", None) or {}).get("GC-PC-SAFT")
    if not groups:
        smi = getattr(comp, "smiles", "") or ""
        groups = _smiles_gc_groups(smi) if smi else None
    return {k: float(v) for k, v in groups.items()} if groups else None


def _fill_gc_kij(components: list, k0: np.ndarray, k1: np.ndarray) -> None:
    """Set the pairs of ``k0`` that have no ``k_ij`` (0 in ``k0`` and ``k1``) to the group values, in place."""
    groups = [_component_gc_groups(c) for c in components]
    missing = set()
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            if k0[i, j] != 0.0 or k1[i, j] != 0.0:
                continue
            if groups[i] is None or groups[j] is None:
                missing.update(k for k in (i, j) if groups[k] is None)
                continue
            k0[i, j] = k0[j, i] = gc_pcsaft_kij(groups[i], groups[j])
    for k in sorted(missing):
        warnings.warn(
            f"GC-PC-SAFT: the groups do not cover {getattr(components[k], 'name', components[k])!r}; "
            "k_ij = 0 is used for its pairs without a value in the BIP",
            RuntimeWarning,
            stacklevel=3,
        )


def gc_pcsaft_bip(components: list) -> BIP:
    """Build a :class:`~pvttool.BIP` populated with Rehner et al. (2023) ``k_ij`` values.

    The pairs of a component that the groups do not cover stay 0, with a ``RuntimeWarning``.
    """
    bip = BIP(len(components))
    _fill_gc_kij(components, bip.eos_cons, bip.eos_tdep)
    return bip


def gc_pcsaft_component(
    groups_or_smiles: dict[str, int | float] | str,
    name: str | None = None,
    *,
    MW: float | None = None,
    Tm: float = math.nan,
    dH_fus: float = math.nan,
):
    """Create a critical-constant-free :class:`~pvttool.Component` from GC-PC-SAFT groups or SMILES."""
    from pvttool.classes.component import Component

    is_smi = isinstance(groups_or_smiles, str)
    groups_f = _as_groups(groups_or_smiles)
    params = gc_pcsaft_parameters(groups_f)
    if MW is None:
        gtable = _gc_table()["groups"]
        mw_kg = sum(n * float(gtable[g]["molarweight"]) for g, n in groups_f.items()) * 1e-3
    else:
        mw_kg = float(MW)

    groups_stored = {g: (int(n) if n.is_integer() else n) for g, n in groups_f.items()}
    comp_name = name or (groups_or_smiles.strip() if is_smi else "+".join(
        f"{g}({v})" for g, v in groups_stored.items()
    ))
    comp = Component.from_pcsaft(
        comp_name,
        params,
        MW=mw_kg,
        smiles=(groups_or_smiles.strip() if is_smi else ""),
        Tm=Tm,
        dH_fus=dH_fus,
    )
    comp.unifac_groups["GC-PC-SAFT"] = groups_stored
    return comp


# ---------------------------------------------------------------------------
# Internal prepared mixture parameters
# ---------------------------------------------------------------------------

class _MixturePars:
    __slots__ = (
        "n", "m", "sigma", "eps_k", "sigma_ij", "e_k_ij", "k0", "k1",
        "dip_idx", "q_idx", "dip_mij1", "dip_mij2", "dip_mijk1", "dip_mijk2",
        "dip_f2", "dip_f3",
        "quad_mij1", "quad_mij2", "quad_mijk1", "quad_mijk2",
        "quad_f2", "quad_f3",
        "dq_mij1", "dq_mij2", "dq_mdqd", "dq_mdqq",
        "dq_f2", "dq_f3d", "dq_f3q",
        "site_comp", "site_kind", "site_mult", "site_eps", "site_kap",
        "has_assoc", "components", "cross_assoc",
    )

    def __init__(
        self,
        params_list: list[PCSAFTParameters],
        k0: np.ndarray,
        k1: np.ndarray,
        dq_variant: str,
        components: list | None = None,
        cross_assoc: dict | None = None,
    ) -> None:
        n = len(params_list)
        self.n = n
        self.m = np.array([p.m for p in params_list], dtype=float)
        self.sigma = np.array([p.sigma for p in params_list], dtype=float)
        self.eps_k = np.array([p.epsilon_k for p in params_list], dtype=float)
        self.sigma_ij = 0.5 * (self.sigma[:, None] + self.sigma[None, :])
        self.e_k_ij = np.sqrt(np.outer(self.eps_k, self.eps_k))
        self.k0 = k0
        self.k1 = k1
        self.components = components
        self.cross_assoc = cross_assoc

        # Polar indices & precomputed factors (matches FeOs polar.rs)
        mu_arr = np.array([p.mu for p in params_list], dtype=float)
        q_arr = np.array([p.q for p in params_list], dtype=float)
        dip_idx = [i for i in range(n) if mu_arr[i] > 0.0]
        q_idx = [i for i in range(n) if q_arr[i] > 0.0]
        self.dip_idx = dip_idx
        self.q_idx = q_idx

        nd = len(dip_idx)
        if nd:
            mu2_eff = [mu_arr[i] ** 2 / self.m[i] * C_POL for i in dip_idx]
            self.dip_mij1 = np.zeros((nd, nd))
            self.dip_mij2 = np.zeros((nd, nd))
            self.dip_mijk1 = np.zeros((nd, nd, nd))
            self.dip_mijk2 = np.zeros((nd, nd, nd))
            self.dip_f2 = np.zeros((nd, nd))
            self.dip_f3 = np.zeros((nd, nd, nd))
            for a in range(nd):
                ia = dip_idx[a]
                ma = min(self.m[ia], 2.0)
                for b in range(a, nd):
                    ib = dip_idx[b]
                    mb = min(self.m[ib], 2.0)
                    mab = math.sqrt(ma * mb)
                    self.dip_mij1[a, b] = (mab - 1.0) / mab
                    self.dip_mij2[a, b] = self.dip_mij1[a, b] * (mab - 2.0) / mab
                    pf = 1.0 if a == b else 2.0
                    self.dip_f2[a, b] = pf * mu2_eff[a] * mu2_eff[b] / self.sigma_ij[ia, ib] ** 3
                    for c in range(b, nd):
                        ic = dip_idx[c]
                        mc = min(self.m[ic], 2.0)
                        mabc = (ma * mb * mc) ** (1.0 / 3.0)
                        self.dip_mijk1[a, b, c] = (mabc - 1.0) / mabc
                        self.dip_mijk2[a, b, c] = self.dip_mijk1[a, b, c] * (mabc - 2.0) / mabc
                        tf = 1.0 if a == c else (3.0 if (a == b or b == c) else 6.0)
                        self.dip_f3[a, b, c] = (
                            tf * mu2_eff[a] * mu2_eff[b] * mu2_eff[c]
                            / (self.sigma_ij[ia, ib] * self.sigma_ij[ia, ic] * self.sigma_ij[ib, ic])
                        )

        nq = len(q_idx)
        if nq:
            q2_eff = [q_arr[i] ** 2 / self.m[i] * C_POL for i in q_idx]
            self.quad_mij1 = np.zeros((nq, nq))
            self.quad_mij2 = np.zeros((nq, nq))
            self.quad_mijk1 = np.zeros((nq, nq, nq))
            self.quad_mijk2 = np.zeros((nq, nq, nq))
            self.quad_f2 = np.zeros((nq, nq))
            self.quad_f3 = np.zeros((nq, nq, nq))
            for a in range(nq):
                ia = q_idx[a]
                ma = min(self.m[ia], 2.0)
                for b in range(a, nq):
                    ib = q_idx[b]
                    mb = min(self.m[ib], 2.0)
                    mab = math.sqrt(ma * mb)
                    self.quad_mij1[a, b] = (mab - 1.0) / mab
                    self.quad_mij2[a, b] = self.quad_mij1[a, b] * (mab - 2.0) / mab
                    pf = 1.0 if a == b else 2.0
                    self.quad_f2[a, b] = pf * q2_eff[a] * q2_eff[b] / self.sigma_ij[ia, ib] ** 7
                    for c in range(b, nq):
                        ic = q_idx[c]
                        mc = min(self.m[ic], 2.0)
                        mabc = (ma * mb * mc) ** (1.0 / 3.0)
                        self.quad_mijk1[a, b, c] = (mabc - 1.0) / mabc
                        self.quad_mijk2[a, b, c] = self.quad_mijk1[a, b, c] * (mabc - 2.0) / mabc
                        tf = 1.0 if a == c else (3.0 if (a == b or b == c) else 6.0)
                        sprod = self.sigma_ij[ia, ib] * self.sigma_ij[ia, ic] * self.sigma_ij[ib, ic]
                        self.quad_f3[a, b, c] = tf * q2_eff[a] * q2_eff[b] * q2_eff[c] / (sprod ** 3)

        if nd and nq:
            mu2_dq = [self.sigma[i] * mu_arr[i] ** 2 / self.m[i] * C_POL for i in dip_idx]
            q2_dq = [q_arr[i] ** 2 / (self.sigma[i] * self.m[i]) * C_POL for i in q_idx]
            self.dq_mij1 = np.zeros((nd, nq))
            self.dq_mij2 = np.zeros((nd, nq))
            self.dq_mdqd = np.zeros((nd, nq, nd))
            self.dq_mdqq = np.zeros((nd, nq, nq))
            self.dq_f2 = np.zeros((nd, nq))
            self.dq_f3d = np.zeros((nd, nq, nd))
            self.dq_f3q = np.zeros((nd, nq, nq))
            for a in range(nd):
                ia = dip_idx[a]
                ma = min(self.m[ia], 2.0)
                for b in range(nq):
                    ib = q_idx[b]
                    mb = min(self.m[ib], 2.0)
                    mab = math.sqrt(ma * mb)
                    self.dq_mij1[a, b] = (mab - 1.0) / mab
                    self.dq_mij2[a, b] = self.dq_mij1[a, b] * (mab - 2.0) / mab
                    if dq_variant == "DQ35":
                        mu2_q2 = (mu2_dq[a] / self.sigma[ia]) * (q2_dq[b] * self.sigma[ib])
                    else:
                        mu2_q2 = mu2_dq[a] * q2_dq[b]
                    self.dq_f2[a, b] = mu2_q2 / self.sigma_ij[ia, ib] ** 5
                    for c in range(nd):
                        ic = dip_idx[c]
                        mc = min(self.m[ic], 2.0)
                        mabc = (ma * mb * mc) ** (1.0 / 3.0)
                        self.dq_mdqd[a, b, c] = (mabc - 1.0) / mabc
                        sprod = self.sigma_ij[ia, ib] * self.sigma_ij[ia, ic] * self.sigma_ij[ib, ic]
                        self.dq_f3d[a, b, c] = mu2_dq[a] * q2_dq[b] * mu2_dq[c] / (sprod * sprod)
                    for c in range(nq):
                        ic = q_idx[c]
                        mc = min(self.m[ic], 2.0)
                        mabc = (ma * mb * mc) ** (1.0 / 3.0)
                        self.dq_mdqq[a, b, c] = (mabc - 1.0) / mabc
                        sprod = self.sigma_ij[ia, ib] * self.sigma_ij[ia, ic] * self.sigma_ij[ib, ic]
                        self.dq_f3q[a, b, c] = (
                            mu2_dq[a] * q2_dq[b] * q2_dq[c] / (sprod * sprod) * _ALPHA_DQ
                        )

        # Association sites
        s_comp: list[int] = []
        s_kind: list[str] = []
        s_mult: list[float] = []
        s_eps: list[float] = []
        s_kap: list[float] = []
        for i, p in enumerate(params_list):
            for kind, mult, eps_ab, kap_ab in p.resolved_sites():
                s_comp.append(i)
                s_kind.append(kind)
                s_mult.append(mult)
                s_eps.append(eps_ab)
                s_kap.append(kap_ab)
        self.site_comp = np.asarray(s_comp, dtype=int)
        self.site_kind = s_kind
        self.site_mult = np.asarray(s_mult, dtype=float)
        self.site_eps = np.asarray(s_eps, dtype=float)
        self.site_kap = np.asarray(s_kap, dtype=float)
        self.has_assoc = False
        for a in range(len(s_kind)):
            for b in range(a, len(s_kind)):
                if (s_kind[a], s_kind[b]) in _BONDING_PAIRS:
                    self.has_assoc = True
                    break
            if self.has_assoc:
                break


# ---------------------------------------------------------------------------
# Helmholtz energy density Phi = A^res / (V * k_B * T) [A^-3]
# ---------------------------------------------------------------------------

def _pair_integral(mij1: float, mij2: float, etas: tuple, a_tab: tuple, b_tab: tuple, eps_t: Any) -> Any:
    s = 0.0
    for k in range(len(a_tab)):
        ak = a_tab[k][0] + mij1 * a_tab[k][1] + mij2 * a_tab[k][2]
        bk = b_tab[k][0] + mij1 * b_tab[k][1] + mij2 * b_tab[k][2]
        s = s + etas[k] * (ak + eps_t * bk)
    return s


def _triplet_integral(m1: float, m2: float, etas: tuple, c_tab: tuple) -> Any:
    s = 0.0
    for k in range(len(c_tab)):
        ck = c_tab[k][0] + m1 * c_tab[k][1] + m2 * c_tab[k][2]
        s = s + etas[k] * ck
    return s


def _triplet_integral_dq(m1: float, etas: tuple, c_tab: tuple) -> Any:
    s = 0.0
    for k in range(len(c_tab)):
        ck = c_tab[k][0] + m1 * c_tab[k][1]
        s = s + etas[k] * ck
    return s


def _phi_nonassoc(T: Any, rho_vec: list[Any], pars: _MixturePars) -> tuple[Any, list[Any], Any, Any]:
    """Return ``(phi_nonassoc, d, zeta2, zeta3)`` supporting float, Jet2, _Dual2D, _DualVec."""
    n = pars.n
    t_inv = 1.0 / T
    d = [
        pars.sigma[i] * (1.0 - 0.12 * _ad_exp(-3.0 * pars.eps_k[i] * t_inv))
        for i in range(n)
    ]

    z0 = z1 = z2 = z3 = _ad_zero(rho_vec[0])
    rho_tot = _ad_zero(rho_vec[0])
    m_sum = _ad_zero(rho_vec[0])
    for i in range(n):
        rm = rho_vec[i] * pars.m[i]
        di = d[i]
        d2 = di * di
        z0 = z0 + rm
        z1 = z1 + rm * di
        z2 = z2 + rm * d2
        z3 = z3 + rm * d2 * di
        rho_tot = rho_tot + rho_vec[i]
        m_sum = m_sum + rm

    z0 = z0 * _PI_6
    z1 = z1 * _PI_6
    z2 = z2 * _PI_6
    z3 = z3 * _PI_6
    eta = z3
    omz = 1.0 - eta
    inv_omz = 1.0 / omz
    inv_omz2 = inv_omz * inv_omz
    inv_omz3 = inv_omz2 * inv_omz

    # Hard-sphere (BMCSL)
    phi_hs = (
        3.0 * z1 * z2 * inv_omz
        + (z2 * z2 * z2) * _bmcs_psi(eta)
        - z0 * _ad_log(omz)
    ) / _PI_6

    # Hard-chain
    phi_hc = _ad_zero(phi_hs)
    for i in range(n):
        mi = pars.m[i]
        if abs(mi - 1.0) > 1e-15:
            di = d[i]
            dz2 = di * z2
            g_hs = inv_omz + 1.5 * dz2 * inv_omz2 + 0.5 * dz2 * dz2 * inv_omz3
            phi_hc = phi_hc - rho_vec[i] * (mi - 1.0) * _ad_log(g_hs)

    # Dispersion
    m_bar = m_sum / rho_tot
    m1 = (m_bar - 1.0) / m_bar
    m2 = m1 * (m_bar - 2.0) / m_bar
    i1 = _ad_zero(eta)
    i2 = _ad_zero(eta)
    eta_k = 1.0
    for k in range(7):
        i1 = i1 + (_A0[k] + m1 * _A1[k] + m2 * _A2[k]) * eta_k
        i2 = i2 + (_B0[k] + m1 * _B1[k] + m2 * _B2[k]) * eta_k
        eta_k = eta_k * eta

    eta2 = eta * eta
    eta3 = eta2 * eta
    eta4 = eta2 * eta2
    tme = 2.0 - eta
    c1 = 1.0 / (
        1.0
        + m_bar * (8.0 * eta - 2.0 * eta2) * (inv_omz2 * inv_omz2)
        + (1.0 - m_bar)
        * (20.0 * eta - 27.0 * eta2 + 12.0 * eta3 - 2.0 * eta4)
        / ((omz * tme) * (omz * tme))
    )

    rho1 = _ad_zero(phi_hs)
    rho2 = _ad_zero(phi_hs)
    for i in range(n):
        rm_i = rho_vec[i] * pars.m[i]
        for j in range(n):
            rm_j = rho_vec[j] * pars.m[j]
            kij = pars.k0[i, j] + pars.k1[i, j] * T
            eps_ij_t = pars.e_k_ij[i, j] * (1.0 - kij) * t_inv
            sig3 = pars.sigma_ij[i, j] ** 3
            term1 = rm_i * rm_j * eps_ij_t * sig3
            rho1 = rho1 + term1
            rho2 = rho2 + term1 * eps_ij_t

    phi_disp = -_PI * (2.0 * i1 * rho1 + m_bar * c1 * i2 * rho2)
    phi = phi_hs + phi_hc + phi_disp

    # Polar contributions
    nd = len(pars.dip_idx)
    nq = len(pars.q_idx)
    if nd or nq:
        etas = (1.0, eta, eta2, eta3, eta4)
        t_inv2 = t_inv * t_inv
        t_inv3 = t_inv2 * t_inv

        if nd:
            p2 = _ad_zero(phi_hs)
            p3 = _ad_zero(phi_hs)
            for a in range(nd):
                ia = pars.dip_idx[a]
                ra = rho_vec[ia]
                for b in range(a, nd):
                    ib = pars.dip_idx[b]
                    rb = rho_vec[ib]
                    p2 = p2 - ra * rb * pars.dip_f2[a, b] * _pair_integral(
                        pars.dip_mij1[a, b], pars.dip_mij2[a, b], etas, _AD, _BD,
                        t_inv * pars.e_k_ij[ia, ib],
                    )
                    for c in range(b, nd):
                        ic = pars.dip_idx[c]
                        p3 = p3 - ra * rb * rho_vec[ic] * pars.dip_f3[a, b, c] * _triplet_integral(
                            pars.dip_mijk1[a, b, c], pars.dip_mijk2[a, b, c], etas, _CD,
                        )
            phi = phi + _pade(p2 * (t_inv2 * _PI), p3 * (t_inv3 * _PI_SQ_43))

        if nq:
            p2 = _ad_zero(phi_hs)
            p3 = _ad_zero(phi_hs)
            for a in range(nq):
                ia = pars.q_idx[a]
                ra = rho_vec[ia]
                for b in range(a, nq):
                    ib = pars.q_idx[b]
                    rb = rho_vec[ib]
                    p2 = p2 - ra * rb * pars.quad_f2[a, b] * _pair_integral(
                        pars.quad_mij1[a, b], pars.quad_mij2[a, b], etas, _AQ, _BQ,
                        t_inv * pars.e_k_ij[ia, ib],
                    )
                    for c in range(b, nq):
                        ic = pars.q_idx[c]
                        p3 = p3 + ra * rb * rho_vec[ic] * pars.quad_f3[a, b, c] * _triplet_integral(
                            pars.quad_mijk1[a, b, c], pars.quad_mijk2[a, b, c], etas, _CQ,
                        )
            phi = phi + _pade(p2 * (t_inv2 * (_PI * 0.5625)), p3 * (t_inv3 * (_PI * _PI * 0.5625)))

        if nd and nq:
            p2 = _ad_zero(phi_hs)
            p3 = _ad_zero(phi_hs)
            for a in range(nd):
                ia = pars.dip_idx[a]
                ra = rho_vec[ia]
                for b in range(nq):
                    ib = pars.q_idx[b]
                    rb = rho_vec[ib]
                    p2 = p2 - ra * rb * pars.dq_f2[a, b] * _pair_integral(
                        pars.dq_mij1[a, b], pars.dq_mij2[a, b], etas, _ADQ, _BDQ,
                        t_inv * pars.e_k_ij[ia, ib],
                    )
                    for c in range(nd):
                        ic = pars.dip_idx[c]
                        p3 = p3 + ra * rb * rho_vec[ic] * pars.dq_f3d[a, b, c] * _triplet_integral_dq(
                            pars.dq_mdqd[a, b, c], etas, _CDQ,
                        )
                    for c in range(nq):
                        ic = pars.q_idx[c]
                        p3 = p3 + ra * rb * rho_vec[ic] * pars.dq_f3q[a, b, c] * _triplet_integral_dq(
                            pars.dq_mdqq[a, b, c], etas, _CDQ,
                        )
            phi = phi + _pade(p2 * (t_inv2 * (_PI * 2.25)), p3 * (t_inv3 * (_PI * _PI)))

    return phi, d, z2, z3


def _lookup_cross_assoc(cross_assoc: dict | None, i: int, j: int, components: list | None):
    if not cross_assoc or components is None:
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


def _assoc_matrices(
    T: float,
    rho: float,
    x: np.ndarray,
    pars: _MixturePars,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None,
           np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute association ``X_all``, ``phi_ass``, and requested exact derivatives.

    ``mode`` is one of ``"val"``, ``"rho"`` (d/drho, d2/drho2), ``"full"`` (d/drho, d2/drho2,
    d/dT, d2/dT2, d2/dTdrho, plus dPhi/drho_i).
    """
    m_tot = len(pars.site_comp)
    w_bar = x[pars.site_comp] * pars.site_mult
    active = w_bar > 0.0
    n_act = int(np.sum(active))
    if m_tot == 0 or n_act == 0:
        zeros = np.ones(m_tot, dtype=float)
        return (zeros, 0.0, None, None, None, None, None, None, None)

    act_idx = np.flatnonzero(active)
    w_bar_a = w_bar[act_idx]
    w_a = rho * w_bar_a
    d_T = pars.sigma * (1.0 - 0.12 * np.exp(-3.0 * pars.eps_k / T))
    z2_0 = _PI_6 * rho * float(np.sum(x * pars.m * d_T * d_T))
    z3_0 = _PI_6 * rho * float(np.sum(x * pars.m * d_T * d_T * d_T))
    omz = 1.0 - z3_0
    inv1 = 1.0 / omz
    inv2 = inv1 * inv1
    inv3 = inv2 * inv1

    # Pure bond strength d_tilde(a, b) = (sig_i*sig_j)^1.5 * kap_ab * (exp(eps_ab/T) - 1)
    # and g_hs(i, j)
    def _pair_eps_kap(a: int, b: int) -> tuple[float, float, float]:
        ia, ib = int(pars.site_comp[a]), int(pars.site_comp[b])
        ov = None if ia == ib else _lookup_cross_assoc(pars.cross_assoc, ia, ib, pars.components)
        if ov is not None:
            eps_ov, kap_ov = ov
            eps_ab = 0.5 * (pars.site_eps[a] + pars.site_eps[b]) if eps_ov is None else float(eps_ov)
            kap_ab = float(kap_ov)
        else:
            eps_ab = 0.5 * (pars.site_eps[a] + pars.site_eps[b])
            kap_ab = math.sqrt(pars.site_kap[a] * pars.site_kap[b])
        s32 = (pars.sigma[ia] * pars.sigma[ib]) ** 1.5
        return eps_ab, kap_ab, s32

    D0_all = np.zeros((m_tot, m_tot), dtype=float)
    eps_ab_mat = np.zeros((n_act, n_act), dtype=float)
    kap_ab_mat = np.zeros((n_act, n_act), dtype=float)
    s32_mat = np.zeros((n_act, n_act), dtype=float)
    bond_act = np.zeros((n_act, n_act), dtype=bool)
    pos_map = {int(g): loc for loc, g in enumerate(act_idx)}

    for a in range(m_tot):
        ia = int(pars.site_comp[a])
        ka = pars.site_kind[a]
        da = d_T[ia]
        for b in range(a, m_tot):
            kb = pars.site_kind[b]
            if (ka, kb) not in _BONDING_PAIRS:
                continue
            ib = int(pars.site_comp[b])
            db = d_T[ib]
            eps_ab, kap_ab, s32 = _pair_eps_kap(a, b)
            d_ij = da * db / (da + db)
            g_hs = inv1 + 3.0 * d_ij * z2_0 * inv2 + 2.0 * d_ij * d_ij * z2_0 * z2_0 * inv3
            delta = g_hs * s32 * kap_ab * math.expm1(eps_ab / T)
            D0_all[a, b] = D0_all[b, a] = delta
            if a in pos_map and b in pos_map:
                la, lb = pos_map[a], pos_map[b]
                eps_ab_mat[la, lb] = eps_ab_mat[lb, la] = eps_ab
                kap_ab_mat[la, lb] = kap_ab_mat[lb, la] = kap_ab
                s32_mat[la, lb] = s32_mat[lb, la] = s32
                bond_act[la, lb] = bond_act[lb, la] = True

    if not np.any(D0_all[np.ix_(act_idx, act_idx)] > 0.0):
        return (np.ones(m_tot, dtype=float), 0.0, None, None, None, None, None, None, None)

    D0_a = D0_all[np.ix_(act_idx, act_idx)]
    ww_bar_a = np.outer(w_bar_a, w_bar_a)
    ww_a = (rho * rho) * ww_bar_a
    K0 = ww_a * D0_a
    X_a = _solve_active_X(w_a, K0)
    X_all = np.ones(m_tot, dtype=float)
    X_all[act_idx] = X_a
    inact_idx = np.flatnonzero(~active)
    if len(inact_idx):
        X_all[inact_idx] = 1.0 / (1.0 + D0_all[np.ix_(inact_idx, act_idx)] @ (w_a * X_a))

    phi_ass = float(w_a @ (np.log(X_a) - 0.5 * X_a + 0.5))
    if mode == "val":
        return (X_all, phi_ass, None, None, None, None, None, None, None)

    M = K0.copy()
    M[np.diag_indices(n_act)] += w_a / (X_a * X_a)

    def _solve_M(rhs: np.ndarray) -> np.ndarray:
        return rhs / M[0, 0] if n_act == 1 else np.linalg.solve(M, rhs)

    # Exact rho-derivatives of K(rho, T) = rho^2 * ww_bar_a * g_hs(rho) * d_tilde(T)
    r_j = Jet2(rho, 1.0, 0.0)
    z2_r = _PI_6 * r_j * float(np.sum(x * pars.m * d_T * d_T))
    z3_r = _PI_6 * r_j * float(np.sum(x * pars.m * d_T * d_T * d_T))
    omz_r = 1.0 - z3_r
    inv1_r = 1.0 / omz_r
    inv2_r = inv1_r * inv1_r
    inv3_r = inv2_r * inv1_r
    r2_j = r_j * r_j
    K_r1 = np.zeros((n_act, n_act), dtype=float)
    K_r2 = np.zeros((n_act, n_act), dtype=float)
    d_tilde_0 = np.where(bond_act, s32_mat * kap_ab_mat * np.expm1(eps_ab_mat / T), 0.0)
    for la in range(n_act):
        da = d_T[pars.site_comp[act_idx[la]]]
        for lb in range(la, n_act):
            if not bond_act[la, lb]:
                continue
            db = d_T[pars.site_comp[act_idx[lb]]]
            d_ij = da * db / (da + db)
            g_j = inv1_r + (3.0 * d_ij) * z2_r * inv2_r + (2.0 * d_ij * d_ij) * (z2_r * z2_r) * inv3_r
            kv = r2_j * g_j * (ww_bar_a[la, lb] * d_tilde_0[la, lb])
            K_r1[la, lb] = K_r1[lb, la] = float(kv.d1)
            K_r2[la, lb] = K_r2[lb, la] = float(kv.d2)

    inv_X_m1 = 1.0 / X_a - 1.0
    r_rho = w_bar_a * inv_X_m1 - K_r1 @ X_a
    dX_drho = _solve_M(r_rho)
    # Envelope theorem: Phi_r = w_bar @ (log(X) - X + 1) - 0.5 X^T K_r X
    phi_r = float(w_bar_a @ (np.log(X_a) - X_a + 1.0)) - 0.5 * float(X_a @ (K_r1 @ X_a))
    # d/drho (Phi_r) = r_rho^T dX_drho - 0.5 X^T K_rr X
    phi_rr = float(r_rho @ dX_drho) - 0.5 * float(X_a @ (K_r2 @ X_a))

    if mode == "rho":
        return (X_all, phi_ass, phi_r, phi_rr, None, None, None, None, None)

    # Full mode: exact T, TT, Tr derivatives + exact composition gradient dPhi/drho_i
    T_j = Jet2(T, 1.0, 0.0)
    d_Tj = [pars.sigma[i] * (1.0 - 0.12 * _ad_exp(-3.0 * pars.eps_k[i] / T_j)) for i in range(pars.n)]
    z2_T = Jet2(0.0, 0.0, 0.0)
    z3_T = Jet2(0.0, 0.0, 0.0)
    for i in range(pars.n):
        rm = _PI_6 * rho * x[i] * pars.m[i]
        di = d_Tj[i]
        z2_T = z2_T + rm * (di * di)
        z3_T = z3_T + rm * (di * di * di)
    omz_T = 1.0 - z3_T
    inv1_T = 1.0 / omz_T
    inv2_T = inv1_T * inv1_T
    inv3_T = inv2_T * inv1_T

    # Bivariate hyper-dual for K_Tr
    T_d = _Dual2D(T, 1.0, 0.0, 0.0)
    r_d = _Dual2D(rho, 0.0, 1.0, 0.0)
    d_Td = [pars.sigma[i] * (1.0 - 0.12 * _ad_exp(-3.0 * pars.eps_k[i] / T_d)) for i in range(pars.n)]
    z2_d = _Dual2D(0.0, 0.0, 0.0, 0.0)
    z3_d = _Dual2D(0.0, 0.0, 0.0, 0.0)
    for i in range(pars.n):
        rm = r_d * (_PI_6 * x[i] * pars.m[i])
        di = d_Td[i]
        z2_d = z2_d + rm * (di * di)
        z3_d = z3_d + rm * (di * di * di)
    omz_d = 1.0 - z3_d
    inv1_d = 1.0 / omz_d
    inv2_d = inv1_d * inv1_d
    inv3_d = inv2_d * inv1_d
    r2_d = r_d * r_d

    K_T1 = np.zeros((n_act, n_act), dtype=float)
    K_T2 = np.zeros((n_act, n_act), dtype=float)
    K_Tr = np.zeros((n_act, n_act), dtype=float)
    rho2_val = rho * rho
    for la in range(n_act):
        ia = int(pars.site_comp[act_idx[la]])
        da_j = d_Tj[ia]
        da_d = d_Td[ia]
        for lb in range(la, n_act):
            if not bond_act[la, lb]:
                continue
            ib = int(pars.site_comp[act_idx[lb]])
            db_j = d_Tj[ib]
            db_d = d_Td[ib]
            dij_j = (da_j * db_j) / (da_j + db_j)
            g_Tj = inv1_T + 3.0 * dij_j * z2_T * inv2_T + 2.0 * (dij_j * dij_j) * (z2_T * z2_T) * inv3_T
            dt_Tj = (s32_mat[la, lb] * kap_ab_mat[la, lb]) * (_ad_exp(eps_ab_mat[la, lb] / T_j) - 1.0)
            k_Tj = g_Tj * dt_Tj * (rho2_val * ww_bar_a[la, lb])
            K_T1[la, lb] = K_T1[lb, la] = float(k_Tj.d1)
            K_T2[la, lb] = K_T2[lb, la] = float(k_Tj.d2)

            dij_d = (da_d * db_d) / (da_d + db_d)
            g_d = inv1_d + 3.0 * dij_d * z2_d * inv2_d + 2.0 * (dij_d * dij_d) * (z2_d * z2_d) * inv3_d
            dt_d = (s32_mat[la, lb] * kap_ab_mat[la, lb]) * (_ad_exp(eps_ab_mat[la, lb] / T_d) - 1.0)
            k_d = r2_d * g_d * dt_d * ww_bar_a[la, lb]
            K_Tr[la, lb] = K_Tr[lb, la] = float(k_d.dTr)

    r_T = -(K_T1 @ X_a)
    dX_dT = _solve_M(r_T)
    phi_T = -0.5 * float(X_a @ (K_T1 @ X_a))
    phi_TT = float(r_T @ dX_dT) - 0.5 * float(X_a @ (K_T2 @ X_a))
    phi_Tr = float(r_T @ dX_drho) - 0.5 * float(X_a @ (K_Tr @ X_a))

    # Exact composition gradient dPhi_ass / drho_i
    dphi_ass_drhoi = np.zeros(pars.n, dtype=float)
    np.add.at(dphi_ass_drhoi, pars.site_comp, pars.site_mult * np.log(X_all))
    s2 = 0.0
    s3 = 0.0
    for la in range(n_act):
        ia = int(pars.site_comp[act_idx[la]])
        da = d_T[ia]
        xa = X_a[la]
        for lb in range(n_act):
            if not bond_act[la, lb]:
                continue
            ib = int(pars.site_comp[act_idx[lb]])
            db = d_T[ib]
            d_ij = da * db / (da + db)
            g_hs = inv1 + 3.0 * d_ij * z2_0 * inv2 + 2.0 * d_ij * d_ij * z2_0 * z2_0 * inv3
            dg_dz2 = 3.0 * d_ij * inv2 + 4.0 * d_ij * d_ij * z2_0 * inv3
            dg_dz3 = inv2 + 6.0 * d_ij * z2_0 * inv3 + 6.0 * d_ij * d_ij * z2_0 * z2_0 * inv3 * inv1
            weight = xa * X_a[lb] * K0[la, lb] / g_hs
            s2 += weight * dg_dz2
            s3 += weight * dg_dz3
    dphi_ass_drhoi -= 0.5 * (s2 * (_PI_6 * pars.m * d_T * d_T) + s3 * (_PI_6 * pars.m * d_T * d_T * d_T))

    return (X_all, phi_ass, phi_r, phi_rr, phi_T, phi_TT, phi_Tr, dphi_ass_drhoi, None)


def _phi_and_dP(rho: float, T: float, x: np.ndarray, pars: _MixturePars) -> tuple[float, float, float]:
    """Return ``(P [Pa], dP/drho [Pa*A^3], Z)`` at number density ``rho`` [A^-3]."""
    r_j = Jet2(rho, 1.0, 0.0)
    rho_vec = [r_j * float(x[i]) for i in range(pars.n)]
    phi_na, _, _, _ = _phi_nonassoc(T, rho_vec, pars)
    phi_v = float(phi_na.v)
    phi_r = float(phi_na.d1)
    phi_rr = float(phi_na.d2)
    if pars.has_assoc:
        _, p_a, p_ar, p_arr, *_ = _assoc_matrices(T, rho, x, pars, "rho")
        phi_v += p_a
        phi_r += p_ar or 0.0
        phi_rr += p_arr or 0.0
    Z = 1.0 + phi_r - phi_v / rho
    P = (rho / _RHO_CONV) * R * T * Z
    dP_drho = (R * T / _RHO_CONV) * (1.0 + rho * phi_rr)
    return P, dP_drho, Z


def _eta_factor(T: float, x: np.ndarray, pars: _MixturePars) -> float:
    d = pars.sigma * (1.0 - 0.12 * np.exp(-3.0 * pars.eps_k / T))
    return _PI_6 * float(np.sum(x * pars.m * d * d * d))


def _eval_eta(eta: float, P_spec: float, T: float, x: np.ndarray, pars: _MixturePars, ef: float) -> tuple[float, float]:
    rho = eta / ef
    P, dP_drho, _ = _phi_and_dP(rho, T, x, pars)
    return P - P_spec, dP_drho / ef


def _find_liquid_root(P_spec: float, T: float, x: np.ndarray, pars: _MixturePars, ef: float) -> float | None:
    hi = 0.55
    for _ in range(30):
        f_hi, df_hi = _eval_eta(hi, P_spec, T, x, pars, ef)
        if f_hi > 0.0 and df_hi > 0.0:
            break
        hi = 0.5 * (hi + _MAX_ETA)
    else:
        return None

    lo = 0.0
    eta = hi
    tol_f = 1e-12 * max(P_spec, 1.0)
    for _ in range(80):
        f, df = _eval_eta(eta, P_spec, T, x, pars, ef)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(eta, 1.0)):
            return eta
        if df > 0.0:
            if f > 0.0:
                hi = min(hi, eta)
            else:
                lo = max(lo, eta)
            cand = eta - f / df
            if lo > 0.0:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            else:
                if not (0.0 < cand < hi):
                    cand = 0.5 * eta
            if abs(cand - eta) <= 1e-14 * max(eta, 1.0):
                return cand
            eta = cand
        else:
            if f < 0.0:
                lo = max(lo, eta)
                eta = 0.5 * (lo + hi)
            else:
                def df_fn(z: float) -> float:
                    return _eval_eta(z, P_spec, T, x, pars, ef)[1]

                try:
                    eta_spin = brentq(df_fn, eta, hi, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                if _eval_eta(eta_spin, P_spec, T, x, pars, ef)[0] > 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_eta(z, P_spec, T, x, pars, ef)[0],
                    eta_spin, hi, xtol=1e-13, rtol=1e-13,
                ))
    return eta


def _find_vapor_root(
    P_spec: float, T: float, x: np.ndarray, pars: _MixturePars, ef: float, eta_max: float
) -> float | None:
    lo = 0.0
    hi = eta_max
    eta = min(max(ef * _RHO_CONV * P_spec / (R * T), 1e-30), 0.5 * eta_max)
    tol_f = 1e-12 * max(P_spec, 1.0)
    for _ in range(80):
        f, df = _eval_eta(eta, P_spec, T, x, pars, ef)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(eta, 1.0)):
            return eta
        if df > 0.0:
            if f < 0.0:
                lo = max(lo, eta)
            else:
                hi = min(hi, eta)
            cand = eta - f / df
            if hi == eta_max:
                if not (lo < cand <= 0.5 * (eta + hi)):
                    cand = 0.5 * (eta + hi)
            else:
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
            if abs(cand - eta) <= 1e-14 * max(eta, 1.0):
                return cand
            eta = cand
        else:
            if f > 0.0:
                hi = min(hi, eta)
                eta = 0.5 * (lo + hi)
            else:
                left = max(lo, 1e-14 * eta)

                def df_fn(z: float) -> float:
                    return _eval_eta(z, P_spec, T, x, pars, ef)[1]

                try:
                    eta_spin = brentq(df_fn, left, eta, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                if _eval_eta(eta_spin, P_spec, T, x, pars, ef)[0] < 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_eta(z, P_spec, T, x, pars, ef)[0],
                    lo, eta_spin, xtol=1e-13, rtol=1e-13,
                ))
    return eta


def _solve_roots_eta(P_spec: float, T: float, x: np.ndarray, pars: _MixturePars) -> tuple[float, float, float, float]:
    """Return ``(z_liq, z_vap, rho_liq, rho_vap)`` with ``z_liq <= z_vap``."""
    ef = _eta_factor(T, x, pars)
    eta_L = _find_liquid_root(P_spec, T, x, pars, ef)
    eta_max = eta_L if eta_L is not None else 0.72
    eta_V = _find_vapor_root(P_spec, T, x, pars, ef, eta_max)

    if eta_L is not None and (eta_V is None or abs(eta_V - eta_L) <= 1e-9 * max(eta_L, 1.0)):
        eta_mid = 0.5 * eta_L
        if eta_mid > 0.0 and _eval_eta(eta_mid, P_spec, T, x, pars, ef)[1] <= 0.0:
            left = 1e-14 * eta_mid

            def df_fn(z: float) -> float:
                return _eval_eta(z, P_spec, T, x, pars, ef)[1]

            try:
                eta_spin = brentq(df_fn, left, eta_mid, xtol=1e-12, rtol=1e-12)
                if _eval_eta(eta_spin, P_spec, T, x, pars, ef)[0] >= 0.0:
                    eta_V = float(brentq(
                        lambda z: _eval_eta(z, P_spec, T, x, pars, ef)[0],
                        0.0, eta_spin, xtol=1e-13, rtol=1e-13,
                    ))
            except ValueError:
                pass

    if eta_L is None:
        eta_L = eta_V
    if eta_V is None:
        eta_V = eta_L
    if eta_L is None or eta_V is None:
        raise ValueError(f"PC-SAFT: failed to find density root at T={T} K, P={P_spec} Pa")

    rho_L = eta_L / ef
    rho_V = eta_V / ef
    z_L = _RHO_CONV * P_spec / (rho_L * R * T)
    z_V = _RHO_CONV * P_spec / (rho_V * R * T)
    if z_L > z_V:
        z_L, z_V, rho_L, rho_V = z_V, z_L, rho_V, rho_L
    return float(z_L), float(z_V), float(rho_L), float(rho_V)


# ---------------------------------------------------------------------------
# Pure-component vapor pressure & EOS critical point estimation
# ---------------------------------------------------------------------------

def _resolve_component_params(comp, prefer_gc: bool, use_gc_fallback: bool) -> PCSAFTParameters:
    pure_p = getattr(comp, "pcsaft", None)
    if pure_p is not None and not prefer_gc:
        return pure_p
    if prefer_gc or use_gc_fallback:
        gc_groups = _component_gc_groups(comp)
        if gc_groups is not None:
            return gc_pcsaft_parameters(gc_groups)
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


def _pure_pars(params: PCSAFTParameters, dq_variant: str = "DQ35") -> _MixturePars:
    z1 = np.zeros((1, 1), dtype=float)
    return _MixturePars([params], z1, z1, dq_variant)


def _pure_ln_phi(rho: float, T: float, pars: _MixturePars, P_spec: float) -> float:
    x1 = np.ones(1, dtype=float)
    dv = _DualVec(rho, np.ones(1, dtype=float))
    phi_na, _, _, _ = _phi_nonassoc(T, [dv], pars)
    dphi = float(phi_na.g[0])
    if pars.has_assoc:
        _, _, _, _, _, _, _, dphi_a, _ = _assoc_matrices(T, rho, x1, pars, "full")
        if dphi_a is not None:
            dphi += float(dphi_a[0])
    Z = _RHO_CONV * P_spec / (rho * R * T)
    return dphi - math.log(Z)


def _spinodal_bracket(T: float, pars: _MixturePars) -> tuple[float, float, float, float] | None:
    """Return ``(eta_sV, P_sV, eta_sL, P_sL)`` if subcritical at ``T``, else ``None``."""
    x1 = np.ones(1, dtype=float)
    ef = _eta_factor(T, x1, pars)
    grid = np.linspace(1e-5, 0.68, 64)
    p_vals = np.empty_like(grid)
    dp_vals = np.empty_like(grid)
    for idx, eta in enumerate(grid):
        p_vals[idx], dpr, _ = _phi_and_dP(float(eta / ef), T, x1, pars)
        dp_vals[idx] = dpr / ef
    neg = np.flatnonzero(dp_vals < 0.0)
    if len(neg) == 0:
        return None
    i0, i1 = int(neg[0]), int(neg[-1])

    def df(eta: float) -> float:
        return _phi_and_dP(float(eta / ef), T, x1, pars)[1] / ef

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
    P_sV = _phi_and_dP(float(eta_sV / ef), T, x1, pars)[0]
    P_sL = _phi_and_dP(float(eta_sL / ef), T, x1, pars)[0]
    return eta_sV, float(P_sV), eta_sL, float(P_sL)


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
    pars = _pure_pars(params, dq_variant)
    sp = _spinodal_bracket(T, pars)
    if sp is None:
        raise ValueError(f"PC-SAFT: T={T} K is at or above the EOS critical temperature")
    eta_sV, P_high, eta_sL, P_sL = sp
    P_low = max(P_sL, 0.0)
    x1 = np.ones(1, dtype=float)
    ef = _eta_factor(T, x1, pars)

    # Initial pressure guess: if P_sL <= 0, use the P = 0 liquid root chemical potential
    if P_low <= 0.0:
        eta_0 = _find_liquid_root(0.0, T, x1, pars, ef)
        if eta_0 is None:
            P = 0.5 * P_high
        else:
            rho_0 = eta_0 / ef
            dv = _DualVec(rho_0, np.ones(1, dtype=float))
            phi_na, _, _, _ = _phi_nonassoc(T, [dv], pars)
            dphi_0 = float(phi_na.g[0])
            if pars.has_assoc:
                _, _, _, _, _, _, _, dphi_a, _ = _assoc_matrices(T, rho_0, x1, pars, "full")
                if dphi_a is not None:
                    dphi_0 += float(dphi_a[0])
            ln_P0 = math.log(rho_0 * R * T / _RHO_CONV) + dphi_0
            P = min(max(math.exp(max(ln_P0, -300.0)), 1e-120), 0.99 * P_high)
    else:
        P = math.sqrt(P_low * P_high)

    ln_lo = math.log(P_low) if P_low > 0.0 else -math.inf
    ln_hi = math.log(P_high)
    ln_P = math.log(P)

    for _ in range(max_iter):
        P = math.exp(ln_P)
        z_L, z_V, rho_L, rho_V = _solve_roots_eta(P, T, x1, pars)
        if abs(z_V - z_L) <= 1e-12 * max(z_V, 1e-30):
            # Collapse back into bracket
            if (rho_L * ef) > 0.5 * (eta_sV + eta_sL):
                ln_hi = min(ln_hi, ln_P)
            else:
                ln_lo = max(ln_lo, ln_P)
            ln_P = (ln_hi - 1.0) if math.isinf(ln_lo) else 0.5 * (ln_lo + ln_hi)
            continue

        ln_phi_L = _pure_ln_phi(rho_L, T, pars, P)
        ln_phi_V = _pure_ln_phi(rho_V, T, pars, P)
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
    pars = _pure_pars(params, dq_variant)
    x1 = np.ones(1, dtype=float)

    def has_van_der_waals_loop(T: float) -> bool:
        return _spinodal_bracket(T, pars) is not None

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
    sp = _spinodal_bracket(T_lo, pars)
    if sp is not None:
        Pc = 0.5 * (sp[1] + sp[3])
    else:
        ef = _eta_factor(Tc, x1, pars)
        grid = np.linspace(0.05, 0.45, 64)
        dps = [_phi_and_dP(float(eta / ef), Tc, x1, pars)[1] / ef for eta in grid]
        eta_c = float(grid[int(np.argmin(dps))])
        Pc = float(_phi_and_dP(float(eta_c / ef), Tc, x1, pars)[0])

    try:
        Psat_07 = _pure_vp_from_params(params, 0.7 * Tc, tol=1e-8, dq_variant=dq_variant)
        omega = -1.0 - math.log10(Psat_07 / Pc)
    except ValueError:
        omega = 0.2
    return float(Tc), float(Pc), float(omega)


# ---------------------------------------------------------------------------
# Full evaluation & EOS model factory
# ---------------------------------------------------------------------------

def _evaluate_pcsaft(
    mixture: Mixture,
    thermo: ThermoModel,
    *,
    prefer_gc: bool = False,
    use_gc_fallback: bool = True,
    use_gc_kij: bool = False,
    dq_variant: str = "DQ35",
    cross_assoc: dict | None = None,
) -> tuple[float, float, np.ndarray, float, dict, np.ndarray]:
    T = float(mixture.temperature)
    P_spec = float(mixture.pressure)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"PC-SAFT: temperature must be positive and finite, got {T!r}")
    if not (math.isfinite(P_spec) and P_spec > 0.0):
        raise ValueError(f"PC-SAFT: pressure must be positive and finite, got {P_spec!r}")

    components = mixture.components
    n = len(components)
    x = np.asarray(mixture.mole_fraction, dtype=float)
    params_list = [_resolve_component_params(c, prefer_gc, use_gc_fallback) for c in components]

    bip = mixture.bip
    k0 = 0.5 * (bip.eos_cons + bip.eos_cons.T)
    k1 = 0.5 * (bip.eos_tdep + bip.eos_tdep.T)
    if use_gc_kij and n > 1:
        _fill_gc_kij(components, k0, k1)

    pars = _MixturePars(params_list, k0, k1, dq_variant, components=components, cross_assoc=cross_assoc)
    z_liq, z_vap, rho_liq, rho_vap = _solve_roots_eta(P_spec, T, x, pars)
    Z = z_liq if thermo.phase == 1 else z_vap
    rho = rho_liq if thermo.phase == 1 else rho_vap
    v = _RHO_CONV / rho

    need_phi = thermo.fugacity_switch == 1
    need_res = thermo.residual_switch == 1

    fugacity = np.zeros(n, dtype=float)
    X_all = np.ones(len(pars.site_comp), dtype=float)
    assoc_res = None

    if need_phi:
        rho_f = [rho * float(x[i]) for i in range(n)]
        eye = np.eye(n, dtype=float)
        rho_vec = [_DualVec(rho_f[i], eye[i]) for i in range(n)]
        phi_dv, _, _, _ = _phi_nonassoc(T, rho_vec, pars)
        dphi_drhoi = phi_dv.g.copy()
        if pars.has_assoc:
            assoc_res = _assoc_matrices(T, rho, x, pars, "full")
            X_all = assoc_res[0]
            if assoc_res[7] is not None:
                dphi_drhoi += assoc_res[7]
        fugacity = np.exp(dphi_drhoi - math.log(Z))

    if not need_res:
        props = dict.fromkeys(PROPERTIES, float("nan"))
        return z_liq, z_vap, fugacity, props["HR"], props, X_all

    # Exact residual properties from Jet2(T), Jet2(rho), _Dual2D(T, rho)
    T_j = Jet2(T, 1.0, 0.0)
    rho_const = [rho * float(x[i]) for i in range(n)]
    phi_Tj, _, _, _ = _phi_nonassoc(T_j, rho_const, pars)

    r_j = Jet2(rho, 1.0, 0.0)
    phi_rj, _, _, _ = _phi_nonassoc(T, [r_j * float(x[i]) for i in range(n)], pars)

    T_d = _Dual2D(T, 1.0, 0.0, 0.0)
    r_d = _Dual2D(rho, 0.0, 1.0, 0.0)
    phi_d, _, _, _ = _phi_nonassoc(T_d, [r_d * float(x[i]) for i in range(n)], pars)

    phi = float(phi_Tj.v)
    phi_T = float(phi_Tj.d1)
    phi_TT = float(phi_Tj.d2)
    phi_r = float(phi_rj.d1)
    phi_rr = float(phi_rj.d2)
    phi_Tr = float(phi_d.dTr)

    if pars.has_assoc:
        if assoc_res is None:
            assoc_res = _assoc_matrices(T, rho, x, pars, "full")
        X_all, p_a, p_ar, p_arr, p_aT, p_aTT, p_aTr, _, _ = assoc_res
        phi += p_a
        phi_r += p_ar or 0.0
        phi_rr += p_arr or 0.0
        phi_T += p_aT or 0.0
        phi_TT += p_aTT or 0.0
        phi_Tr += p_aTr or 0.0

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
    props = {
        "HR": HR, "SR": SR, "GR": GR, "VR": VR,
        "Cp_R": Cp_R, "Cv_R": Cv_R, "dP_dT": dP_dT, "dP_dv": dP_dv,
    }
    return z_liq, z_vap, fugacity, HR, props, X_all


def pcsaft_model(
    *,
    prefer_gc: bool = False,
    use_gc_fallback: bool = True,
    use_gc_kij: bool = False,
    dq_variant: str = "DQ35",
    cross_assoc: dict | None = None,
) -> Callable[[Mixture, ThermoModel], tuple[float, float, np.ndarray, float, dict]]:
    """Build a PC(P)-SAFT or homosegmented GC-PC-SAFT equation-of-state function.

    Parameters
    ----------
    prefer_gc : bool
        If True, prefer GC-PC-SAFT group parameters over pure-component ``Component.pcsaft``.
        A component that the groups do not cover (water, methanol) takes the latter, with a
        ``RuntimeWarning``.
    use_gc_fallback : bool
        If True (default), fall back to GC-PC-SAFT groups/SMILES when ``Component.pcsaft`` is None.
    use_gc_kij : bool
        If True, fill zero ``bip.eos_cons`` entries with Rehner et al. (2023) group ``k_ij``.
        Entries of a component that the groups do not cover stay 0, with a ``RuntimeWarning``.
    dq_variant : {"DQ35", "DQ44"}
        Dipole–quadrupole combining rule variant (default ``"DQ35"``).
    cross_assoc : dict, optional
        Optional per-pair overrides ``{(key_i, key_j): (epsilon_k_ab, kappa_ab)}``.

    Notes
    -----
    Groups are read from ``Component.unifac_groups["GC-PC-SAFT"]``, else found from ``Component.smiles``
    by RDKit.  Where they are needed and RDKit is not installed, the equation raises an ``ImportError``.
    """
    if dq_variant not in ("DQ35", "DQ44"):
        raise ValueError(f"pcsaft_model: unknown dq_variant {dq_variant!r}; expected 'DQ35' or 'DQ44'")
    overrides = dict(cross_assoc) if cross_assoc is not None else None

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> tuple[float, float, np.ndarray, float, dict]:
        """PC(P)-SAFT / homosegmented GC-PC-SAFT equation of state."""
        return _evaluate_pcsaft(
            mixture,
            thermo,
            prefer_gc=prefer_gc,
            use_gc_fallback=use_gc_fallback,
            use_gc_kij=use_gc_kij,
            dq_variant=dq_variant,
            cross_assoc=overrides,
        )[:5]

    def _pure_vp_hook(component, T: float, *, tol: float = 1e-10, max_iter: int = 200) -> float:
        params = _resolve_component_params(component, prefer_gc, use_gc_fallback)
        return _pure_vp_from_params(params, T, tol=tol, max_iter=max_iter, dq_variant=dq_variant)

    def _est_crit_hook(component) -> tuple[float, float, float]:
        params = _resolve_component_params(component, prefer_gc, use_gc_fallback)
        return _estimate_critical_from_params(params, dq_variant)

    eos.__name__ = "gcpcsafteos" if prefer_gc else "pcsafteos"
    eos.prefer_gc = prefer_gc
    eos.use_gc_fallback = use_gc_fallback
    eos.use_gc_kij = use_gc_kij
    eos.dq_variant = dq_variant
    eos.cross_assoc = overrides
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
    phase: int | None = None,
    *,
    prefer_gc: bool | None = None,
    use_gc_fallback: bool | None = None,
    dq_variant: str | None = None,
    cross_assoc: dict | None = None,
) -> np.ndarray:
    """Fraction of each component's molecules that are unbonded (monomers)."""
    if thermo is not None:
        eos_fn = thermo.eos
        p_gc = prefer_gc if prefer_gc is not None else getattr(eos_fn, "prefer_gc", False)
        u_fb = use_gc_fallback if use_gc_fallback is not None else getattr(eos_fn, "use_gc_fallback", True)
        dq_v = dq_variant if dq_variant is not None else getattr(eos_fn, "dq_variant", "DQ35")
        ca = cross_assoc if cross_assoc is not None else getattr(eos_fn, "cross_assoc", None)
        ph = phase if phase is not None else thermo.phase
    else:
        p_gc = False if prefer_gc is None else prefer_gc
        u_fb = True if use_gc_fallback is None else use_gc_fallback
        dq_v = "DQ35" if dq_variant is None else dq_variant
        ca = cross_assoc
        ph = 1 if phase is None else phase

    th = ThermoModel(eos=pcsafteos, phase=ph, fugacity_switch=1, residual_switch=0)
    _, _, _, _, _, X_all = _evaluate_pcsaft(
        mixture, th, prefer_gc=p_gc, use_gc_fallback=u_fb, dq_variant=dq_v, cross_assoc=ca,
    )
    params_list = [_resolve_component_params(c, p_gc, u_fb) for c in mixture.components]
    x_mono = np.ones(len(params_list), dtype=float)
    pos = 0
    for i, p in enumerate(params_list):
        for _, mult, _, _ in p.resolved_sites():
            x_mono[i] *= X_all[pos] ** mult
            pos += 1
    return x_mono
