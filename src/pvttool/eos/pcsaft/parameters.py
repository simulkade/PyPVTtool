"""Pure-component PC(P)-SAFT and GC-PC-SAFT parameters and database loaders."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
from typing import Any

from pvttool._constants import R
from pvttool.eos._association import SCHEMES

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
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
        multi-group GC molecules or general ``(na, nb, nc)`` schemes (overrides ``scheme``
        when non-empty).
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
                if na > 0.0:
                    out.append(("P", na, eps_ab, kap_ab))
                if nb > 0.0:
                    out.append(("N", nb, eps_ab, kap_ab))
                if nc > 0.0:
                    out.append(("A", nc, eps_ab, kap_ab))
        elif self.scheme is not None:
            for kind, mult in PCSAFT_SCHEMES[self.scheme]:
                out.append((kind, float(mult), self.epsilon_k_ab, self.kappa_ab))
        return tuple(out)


@dataclass(frozen=True)
class GCPCSAFTParameters:
    """Homosegmented GC-PC-SAFT functional-group parameter table.

    Parameters
    ----------
    variant : str
        Name of the table (e.g. ``"GC-PC-SAFT"`` or a custom extended variant).
    groups : dict[str, dict[str, Any]]
        Mapping ``group_id -> spec`` with keys ``m``, ``sigma``, ``epsilon_k``,
        ``molarweight``, ``mu``, ``q``, ``association_sites``, and optional
        ``smarts`` / ``max``.
    binary : dict[tuple[str, str], float]
        Symmetric binary group interaction parameters keyed by sorted ``(id1, id2)``.
    smarts_order : tuple[str, ...]
        Priority order of group IDs when fragmenting SMILES with RDKit.
    references : tuple[str, ...], optional
        Literature references for the parameter table.
    """

    variant: str
    groups: dict[str, dict[str, Any]]
    binary: dict[tuple[str, str], float]
    smarts_order: tuple[str, ...]
    references: tuple[str, ...] = ()

    def binary_kij(self, a: str, b: str) -> float:
        """Return the binary interaction parameter ``k_ab`` (0.0 if absent)."""
        key = (a, b) if a <= b else (b, a)
        return self.binary.get(key, 0.0)


@functools.lru_cache(maxsize=1)
def _pure_table() -> dict[str, dict[str, Any]]:
    with open(_PURE_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


@functools.lru_cache(maxsize=1)
def _gc_raw_table() -> dict[str, Any]:
    with open(_GC_DATA, encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def gc_pcsaft_table() -> GCPCSAFTParameters:
    """Return the built-in homosegmented GC-PC-SAFT parameter table."""
    raw = _gc_raw_table()
    binary: dict[tuple[str, str], float] = {}
    for row in raw["binary"]:
        a, b, kij = str(row["id1"]), str(row["id2"]), float(row["k_ij"])
        key = (a, b) if a <= b else (b, a)
        binary[key] = kij
    return GCPCSAFTParameters(
        variant="GC-PC-SAFT",
        groups=raw["groups"],
        binary=binary,
        smarts_order=tuple(raw["smarts_order"]),
        references=tuple(raw.get("references", ())),
    )


def pcsaft_parameters(cas: str) -> PCSAFTParameters | None:
    """Look up published PC(P)-SAFT parameters by CAS registry number.

    Returns ``None`` if ``cas`` is not present in ``data/pcsaft.json``.
    """
    row = _pure_table().get(cas)
    if row is None:
        return None
    raw_sites = row.get("sites") or ()
    sites = tuple(tuple(float(v) for v in s) for s in raw_sites)
    return PCSAFTParameters(
        m=float(row["m"]),
        sigma=float(row["sigma"]),
        epsilon_k=float(row["epsilon_k"]),
        mu=float(row.get("mu", 0.0)),
        q=float(row.get("q", 0.0)),
        epsilon_k_ab=float(row.get("epsilon_k_ab", 0.0)),
        kappa_ab=float(row.get("kappa_ab", 0.0)),
        scheme=row.get("scheme"),
        sites=sites,
    )
