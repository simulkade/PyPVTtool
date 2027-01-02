"""SAFT-gamma-Mie group and parameter-table dataclasses and loader."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SGM_DATA = _DATA_DIR / "saft_gamma_mie.json"

#: Valid association site labels in SAFT-gamma-Mie.
VALID_SITES = frozenset({"H", "e1", "e2"})


@dataclass(frozen=True)
class SAFTGammaMieGroup:
    """Parameters for a single neutral SAFT-gamma-Mie functional group.

    Parameters
    ----------
    name : str
        Group identifier (e.g. ``"CH3"``, ``"aCH"``, ``"H2O"``).
    vst : int
        Number of identical segments in the group (``nu_k^*``).
    S : float
        Segment shape factor (``S_k``) [-].
    sigma : float
        Segment diameter [Å].
    epsilon : float
        Dispersion energy parameter ``epsilon / k_B`` [K].
    lambda_r : float
        Repulsive Mie exponent [-].
    lambda_a : float, optional
        Attractive Mie exponent [-] (default 6.0).
    molarweight : float, optional
        Group molar mass [g/mol] (default 0.0).
    sites : tuple, optional
        Association site multiplicities ``((site_name, count), ...)`` with
        ``site_name`` in ``{"H", "e1", "e2"}``.
    smarts : str or None, optional
        Optional RDKit SMARTS pattern matching this group.
    """

    name: str
    vst: int
    S: float
    sigma: float
    epsilon: float
    lambda_r: float
    lambda_a: float = 6.0
    molarweight: float = 0.0
    sites: tuple[tuple[str, int], ...] = ()
    smarts: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"SAFTGammaMieGroup: name must be a non-empty string, got {self.name!r}")
        if isinstance(self.vst, bool) or not isinstance(self.vst, int) or self.vst < 1:
            raise ValueError(f"SAFTGammaMieGroup {self.name!r}: vst must be an int >= 1, got {self.vst!r}")
        if not (math.isfinite(self.S) and self.S > 0.0):
            raise ValueError(f"SAFTGammaMieGroup {self.name!r}: S must be positive and finite, got {self.S!r}")
        if not (math.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(f"SAFTGammaMieGroup {self.name!r}: sigma must be positive and finite, got {self.sigma!r}")
        if not (math.isfinite(self.epsilon) and self.epsilon > 0.0):
            raise ValueError(f"SAFTGammaMieGroup {self.name!r}: epsilon must be positive and finite, got {self.epsilon!r}")
        if not (math.isfinite(self.lambda_a) and self.lambda_a > 4.0):
            raise ValueError(
                f"SAFTGammaMieGroup {self.name!r}: lambda_a must be finite and > 4, got {self.lambda_a!r}"
            )
        if not (math.isfinite(self.lambda_r) and self.lambda_r > self.lambda_a):
            raise ValueError(
                f"SAFTGammaMieGroup {self.name!r}: lambda_r must be finite and > lambda_a "
                f"({self.lambda_a}), got {self.lambda_r!r}"
            )
        if not (math.isfinite(self.molarweight) and self.molarweight >= 0.0):
            raise ValueError(
                f"SAFTGammaMieGroup {self.name!r}: molarweight must be non-negative and finite, got {self.molarweight!r}"
            )
        norm_sites: list[tuple[str, int]] = []
        for sname, count in self.sites:
            if sname not in VALID_SITES:
                raise ValueError(
                    f"SAFTGammaMieGroup {self.name!r}: unknown site {sname!r}; expected one of {sorted(VALID_SITES)}"
                )
            c = int(count)
            if c < 1:
                raise ValueError(f"SAFTGammaMieGroup {self.name!r}: site count must be >= 1, got {count!r}")
            norm_sites.append((sname, c))
        object.__setattr__(self, "sites", tuple(norm_sites))


@dataclass(frozen=True, eq=False)
class SAFTGammaMieParameters:
    """SAFT-gamma-Mie group-contribution parameter table.

    Tables are compared and hashed by identity, so that they can be keys of a cache.

    Parameters
    ----------
    variant : str
        Table name (e.g. ``"SAFT-gamma-Mie"``).
    groups : dict[str, SAFTGammaMieGroup]
        Group definitions keyed by group ID.
    unlike : dict[tuple[str, str], tuple[float | None, float | None, float | None]]
        Symmetric unlike Mie overrides keyed by sorted ``(id1, id2)`` mapping to
        ``(epsilon [K] or None, lambda_r or None, lambda_a or None)``.
    assoc : dict[tuple[str, str, str, str], tuple[float, float]]
        Symmetric association overrides keyed by sorted ``(g1, s1, g2, s2)``
        (with ``(g1, s1) <= (g2, s2)``) mapping to ``(epsilon_assoc [K], bondvol [m^3])``.
    smarts_order : tuple[str, ...]
        Priority order of group IDs for RDKit SMARTS fragmentation.
    references : tuple[str, ...], optional
        Literature references.
    """

    variant: str
    groups: dict[str, SAFTGammaMieGroup]
    unlike: dict[tuple[str, str], tuple[float | None, float | None, float | None]]
    assoc: dict[tuple[str, str, str, str], tuple[float, float]]
    smarts_order: tuple[str, ...]
    references: tuple[str, ...] = ()


def _assoc_key(g1: str, s1: str, g2: str, s2: str) -> tuple[str, str, str, str]:
    p1, p2 = (g1, s1), (g2, s2)
    return (*p1, *p2) if p1 <= p2 else (*p2, *p1)


@functools.lru_cache(maxsize=1)
def saft_gamma_mie_parameters() -> SAFTGammaMieParameters:
    """Return the built-in neutral organic SAFT-gamma-Mie parameter table."""
    with open(_SGM_DATA, encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)

    groups: dict[str, SAFTGammaMieGroup] = {}
    for gid, spec in raw["groups"].items():
        groups[gid] = SAFTGammaMieGroup(
            name=gid,
            vst=int(spec["vst"]),
            S=float(spec["S"]),
            sigma=float(spec["sigma"]),
            epsilon=float(spec["epsilon"]),
            lambda_r=float(spec["lambda_r"]),
            lambda_a=float(spec.get("lambda_a", 6.0)),
            molarweight=float(spec.get("molarweight", 0.0)),
            sites=tuple((str(s[0]), int(s[1])) for s in spec.get("sites", ())),
            smarts=spec.get("smarts"),
        )

    unlike: dict[tuple[str, str], tuple[float | None, float | None, float | None]] = {}
    for row in raw.get("unlike", ()):
        a, b = str(row["id1"]), str(row["id2"])
        key = (a, b) if a <= b else (b, a)
        eps = None if row.get("epsilon") is None else float(row["epsilon"])
        lr = None if row.get("lambda_r") is None else float(row["lambda_r"])
        la = None if row.get("lambda_a") is None else float(row["lambda_a"])
        unlike[key] = (eps, lr, la)

    assoc: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    for row in raw.get("assoc", ()):
        key = _assoc_key(str(row["id1"]), str(row["site1"]), str(row["id2"]), str(row["site2"]))
        assoc[key] = (float(row["epsilon_assoc"]), float(row["bondvol"]))

    return SAFTGammaMieParameters(
        variant="SAFT-gamma-Mie",
        groups=groups,
        unlike=unlike,
        assoc=assoc,
        smarts_order=tuple(raw["smarts_order"]),
        references=tuple(raw.get("references", ())),
    )
