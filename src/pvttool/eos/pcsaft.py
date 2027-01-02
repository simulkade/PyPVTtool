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
import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence
import warnings

import numpy as np
from scipy.optimize import brentq

from pvttool._constants import R
from pvttool._jet import Jet2, jet_exp, jet_log
from pvttool.classes.bip import BIP
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PROPERTIES
from pvttool.eos._roots import DensityRootError
from pvttool.eos._association import BONDING_PAIRS, SCHEMES, lookup_cross_assoc, solve_spd, solve_unbonded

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
#: Relative Newton step in the density after which the error, its square, is at rounding level.
_NEWTON_TOL = 1e-9

#: Supported association site schemes (shared with sCPA).
PCSAFT_SCHEMES = SCHEMES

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

_A = np.array([_A0, _A1, _A2])
_B = np.array([_B0, _B1, _B2])

#: ``1 / (eta (1 - eta)^2) + ln(1 - eta) / eta^2`` as a power series, for eta below ``_ETA_SERIES``.
_PSI = [n * (n + 2.0) / (n + 1.0) for n in range(1, 8)]
_ETA_SERIES = 1e-4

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
        elif na == 1.0 and nb == 2.0 and nc == 0.0:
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

class _Polar:
    """One polar contribution, ``p2^2 / (p2 - p3)`` with

    ``p2 = (rho / T)^2 sum_ab x_a x_b sum_k (a2 + b2 / T)_abk eta^k`` and
    ``p3 = (rho / T)^3 sum_abc x_a x_b x_c sum_k c3_abck eta^k``,

    with coefficients that are symmetric in the components ``idx``.
    """

    __slots__ = ("idx", "a2", "b2", "c3")

    def __init__(self, idx, w2, w3, m, eps, a_tab, b_tab, c_tab):
        m = np.minimum(m[idx], 2.0)
        mij = np.sqrt(np.outer(m, m))
        mijk = np.cbrt(m[:, None, None] * m[:, None] * m)
        w2 = 0.5 * (w2 + w2.T)
        w3 = sum(w3.transpose(p) for p in itertools.permutations(range(3))) / 6.0

        def basis(mm):
            f = (mm - 1.0) / mm
            return np.stack([np.ones_like(mm), f, f * (mm - 2.0) / mm], axis=-1)

        n, c = len(idx), np.array(c_tab)
        self.idx = idx
        self.a2 = w2[..., None] * (basis(mij) @ np.array(a_tab).T)
        self.b2 = (w2 * eps[np.ix_(idx, idx)])[..., None] * (basis(mij) @ np.array(b_tab).T)
        self.c3 = (w3[..., None] * (basis(mijk)[..., :c.shape[1]] @ c.T)).reshape(n, n * n, len(c))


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
        self.polar = self._polar_terms(params_list, sigma_ij, dq_variant)
        self._set_sites(params_list, dict(cross))

    def _polar_terms(self, params_list, sigma_ij, dq_variant) -> list[_Polar]:
        mu2 = np.array([p.mu for p in params_list]) ** 2 / self.m * C_POL
        q2 = np.array([p.q for p in params_list]) ** 2 / self.m * C_POL
        dip, quad = np.flatnonzero(mu2), np.flatnonzero(q2)

        def triple(idx):
            s = sigma_ij[np.ix_(idx, idx)]
            return s[:, :, None] * s[:, None, :] * s[None, :, :]

        out = []
        if len(dip):
            u, s = mu2[dip], sigma_ij[np.ix_(dip, dip)]
            out.append(_Polar(dip, -_PI * np.outer(u, u) / s**3,
                              -_PI_SQ_43 * np.einsum("a,b,c->abc", u, u, u) / triple(dip),
                              self.m, self.e_k_ij, _AD, _BD, _CD))
        if len(quad):
            q, s = q2[quad], sigma_ij[np.ix_(quad, quad)]
            out.append(_Polar(quad, -0.5625 * _PI * np.outer(q, q) / s**7,
                              0.5625 * _PI**2 * np.einsum("a,b,c->abc", q, q, q) / triple(quad)**3,
                              self.m, self.e_k_ij, _AQ, _BQ, _CQ))
        if len(dip) and len(quad):
            idx = np.union1d(dip, quad)
            u, q, s = mu2[idx], q2[idx], sigma_ij[np.ix_(idx, idx)]
            us, qs = u * self.sigma[idx], q / self.sigma[idx]
            w2 = np.outer(u, q) if dq_variant == "DQ35" else np.outer(us, qs)
            w3 = np.einsum("a,b,c->abc", us, qs, us + _ALPHA_DQ * qs)
            out.append(_Polar(idx, -2.25 * _PI * w2 / s**5, _PI**2 * w3 / triple(idx)**2,
                              self.m, self.e_k_ij, _ADQ, _BDQ, _CDQ))
        return out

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
    exp, log = (lambda u: jet_exp(u) if isinstance(u, Jet2) else math.exp(u),
                lambda u: jet_log(u) if isinstance(u, Jet2) else math.log(u))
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
    tol_f = 1e-12 * max(P_spec, 1.0)
    for it in range(80):
        if it:
            f, df = _eval_eta(eta, P_spec, iso)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(eta, 1.0)):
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
            if abs(cand - eta) <= 1e-14 * max(eta, 1.0):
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
    tol_f = 1e-12 * max(P_spec, 1.0)
    for _ in range(80):
        f, df = _eval_eta(eta, P_spec, iso)
        if abs(f) <= tol_f or (lo > 0.0 and hi - lo <= 1e-14 * max(eta, 1.0)):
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
                    return _eval_eta(z, P_spec, iso)[1]

                try:
                    eta_spin = brentq(df_fn, left, eta, xtol=1e-12, rtol=1e-12)
                except ValueError:
                    return None
                if _eval_eta(eta_spin, P_spec, iso)[0] < 0.0:
                    return None
                return float(brentq(
                    lambda z: _eval_eta(z, P_spec, iso)[0],
                    lo, eta_spin, xtol=1e-13, rtol=1e-13,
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
    if not single and None not in (eta_L, eta_V) and abs(eta_V - eta_L) <= 1e-9 * max(eta_L, 1.0):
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
                        0.0, eta_spin, xtol=1e-13, rtol=1e-13,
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

    pars = _mixture_pars(params_list, k0, k1, dq_variant, components, cross_assoc)
    iso = _Isotherm(T, x, pars)
    z_liq, z_vap, rho_liq, rho_vap = _solve_roots_eta(P_spec, iso)
    Z = z_liq if thermo.phase == 1 else z_vap
    rho = rho_liq if thermo.phase == 1 else rho_vap
    v = _RHO_CONV / rho

    fugacity = np.zeros(n, dtype=float)
    X_all = np.ones(0)
    if thermo.fugacity_switch == 1:
        dphi_dn, X_sites = iso.dphi_dn(rho)
        fugacity = np.exp(dphi_dn - math.log(Z))
        X_all = X_sites[pars.site_map]

    if thermo.residual_switch != 1:
        props = dict.fromkeys(PROPERTIES, float("nan"))
        return z_liq, z_vap, fugacity, props["HR"], props, X_all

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
