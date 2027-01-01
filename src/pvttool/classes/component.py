"""Pure-component thermodynamic properties."""

from __future__ import annotations

import difflib
import functools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Correlation functions (translated directly from MATLAB function handles)
# ---------------------------------------------------------------------------

def _vapor_pressure(T: float, coef: list[float]) -> float:
    """Extended Antoine: Psat = exp(c0 + c1/T + c2*ln(T) + c3*T^c4) [Pa]."""
    return math.exp(coef[0] + coef[1] / T + coef[2] * math.log(T) + coef[3] * T ** coef[4])


def _dh_vap(Tr: float, coef: list[float]) -> float:
    """Watson-type: dh = c0*(1-Tr)^(c1+c2*Tr+c3*Tr^2) / 1000 [J/mol]."""
    exp = coef[1] + coef[2] * Tr + coef[3] * Tr ** 2
    return coef[0] * (1.0 - Tr) ** exp / 1000.0


def _cp_liq_1(T: float, coef: list[float]) -> float:
    """DIPPR-100 polynomial in T: (c0 + c1*T + c2*T^2 + c3*T^3 + c4*T^4) / 1000 [J/(mol*K)]."""
    return (coef[0] + coef[1] * T + coef[2] * T**2 + coef[3] * T**3 + coef[4] * T**4) / 1000.0


def _cp_liq_2(Tr: float, coef: list[float]) -> float:
    """DIPPR-114 form in t = 1 - Tr:

    (c0^2/t + c1 - 2*c0*c2*t - c0*c3*t^2 - c2^2*t^3/3 - c2*c3*t^4/2 - c3^2*t^5/5) / 1000
    [J/(mol*K)].
    """
    if Tr >= 1.0:
        return math.nan
    dt = 1.0 - Tr
    val = (
        coef[0] ** 2 / dt
        + coef[1]
        - 2.0 * coef[0] * coef[2] * dt
        - coef[0] * coef[3] * dt**2
        - coef[2] ** 2 / 3.0 * dt**3
        - coef[2] * coef[3] / 2.0 * dt**4
        - coef[3] ** 2 / 5.0 * dt**5
    )
    return val / 1000.0


def _cp_ig_1(T: float, coef: list[float]) -> float:
    """DIPPR 107 hyperbolic: (c0 + c1*(c2/T/sinh(c2/T))^2 + c3*(c4/T/cosh(c4/T))^2) / 1000."""
    t1 = coef[2] / T
    t2 = coef[4] / T
    term1 = 1.0 if t1 == 0.0 else (0.0 if abs(t1) > 700.0 else (t1 / math.sinh(t1)) ** 2)
    term2 = 0.0 if (t2 == 0.0 or abs(t2) > 700.0) else (t2 / math.cosh(t2)) ** 2
    val = coef[0] + coef[1] * term1 + coef[3] * term2
    return val / 1000.0


def _cp_ig_2(T: float, coef: list[float]) -> float:
    """Polynomial in T: (c0 + c1*T + c2*T^2 + c3*T^3 + c4*T^4) / 1000 [J/(mol*K)]."""
    return (coef[0] + coef[1] * T + coef[2] * T**2 + coef[3] * T**3 + coef[4] * T**4) / 1000.0


def _cp_ig_3(T: float, coef: list[float]) -> float:
    """Log form: (c0 + c1*ln(T) + c2/T + c3*T) / 1000 [J/(mol*K)]."""
    return (coef[0] + coef[1] * math.log(T) + coef[2] / T + coef[3] * T) / 1000.0


# ---------------------------------------------------------------------------
# Database loader
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load_database() -> dict:
    """Load puredata.json (cached after first call)."""
    db_path = Path(__file__).parent.parent / "data" / "puredata.json"
    with open(db_path) as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def _identifiers() -> dict:
    """SMILES, other names and groups by CAS number."""
    with open(Path(__file__).parent.parent / "data" / "identifiers.json", encoding="utf-8") as f:
        return json.load(f)["components"]


@functools.lru_cache(maxsize=1)
def _synonyms() -> dict[str, int]:
    """Rows by other names, in lower case."""
    rows = _database_index()[1]
    return {name: rows[cas] for cas, r in _identifiers().items() for name in r["names"]}


@functools.lru_cache(maxsize=1)
def _database_index() -> tuple[dict, dict, dict]:
    """Rows by lower-case name, by CAS number, and by lower-case formula (a list of rows)."""
    db = _load_database()
    names = {s.strip().lower(): i for i, s in enumerate(db["component_name"])}
    cas = {s: i for i, s in enumerate(db["cas"]) if s}
    formulas: dict[str, list[int]] = {}
    for i, s in enumerate(db["component_formula"]):
        formulas.setdefault(s.strip().lower(), []).append(i)
    return names, cas, formulas


def _find(name: str) -> int:
    """The database row of a name, a CAS number, an unambiguous formula or another name."""
    names, cas, formulas = _database_index()
    key = name.strip().lower()
    for table in (names, cas):
        if key in table:
            return table[key]
    rows = formulas.get(key, [])
    if not rows and key in _synonyms():
        return _synonyms()[key]
    if not rows:
        close = difflib.get_close_matches(key, [*names, *_synonyms()], n=5, cutoff=0.75)
        db_names = _load_database()["component_name"]
        close = list(dict.fromkeys(db_names[names[c] if c in names else _synonyms()[c]] for c in close))
        raise KeyError(f"Component '{name}' not found in database."
                       + (f" Similar: {', '.join(close)}." if close else "")
                       + " See Component.search and pvttool.groups.estimate_component.")
    if len(rows) > 1:
        db_names = _load_database()["component_name"]
        raise ValueError(f"The formula '{name}' is shared by {len(rows)} components; give a name or "
                         f"a CAS number instead: {', '.join(db_names[i] for i in rows)}.")
    return rows[0]


def _number(x: float | None) -> float:
    """A missing value (null in the database) as NaN."""
    return math.nan if x is None else x


def _component_groups(groups: dict) -> dict:
    """``Component.unifac_groups`` from the file's groups, whose keys are strings."""
    out = {variant: dict(g) if variant == "E-PPR78" else {int(k): n for k, n in g.items()}
           for variant, g in groups.items()}
    for variant in ("UNIFAC", "Dortmund"):
        if variant in out:
            out[f"{variant} 2.0"] = dict(out[variant])
    return out


#: R and Q of the alcohols' OH for UNIQUAC (Bondi).  UNIFAC's own OH (1.0, 1.2) is fitted to UNIFAC; published
#: UNIQUAC parameters go with these: ethanol r = 2.1055, q = 1.972.
_UNIQUAC_OH = (0.53, 0.584)


def _size(groups: dict) -> tuple[float, float]:
    """UNIQUAC's r and q: the sums of the subgroups' R and Q (but :data:`_UNIQUAC_OH`); zeros without
    groups."""
    from pvttool.activity.unifac import unifac_parameters

    for variant in ("UNIFAC", "PSRK"):
        if variant in groups:
            table = unifac_parameters(variant).subgroups
            sizes = [(n, _UNIQUAC_OH if k == 14 else (table[k].R, table[k].Q))
                     for k, n in groups[variant].items()]
            return sum(n * s[0] for n, s in sizes), sum(n * s[1] for n, s in sizes)
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# Component dataclass
# ---------------------------------------------------------------------------

@dataclass
class Component:
    """Pure-component thermodynamic properties.

    Parameters
    ----------
    name : str
        Full component name (e.g. "Methane").
    formula : str
        Chemical formula (e.g. "CH4").
    MW : float
        Molar mass [kg/mol].
    Tc : float
        Critical temperature [K].
    Pc : float
        Critical pressure [Pa].
    Vc : float
        Critical molar volume [m³/mol].
    Zc : float
        Critical compressibility factor [-].
    acentric_factor : float
        Pitzer acentric factor [-].
    psat_coefs : list[float]
        Coefficients for the extended-Antoine vapor-pressure equation (5 values).
    psat_T_range : list[float]
        Valid temperature range [T_min, T_max] [K] for vapor pressure.
    dh_vap_coefs : list[float]
        Watson-type dHvap correlation coefficients (4 values).
    dh_vap_T_range : list[float]
        Valid temperature range [T_min, T_max] [K] for dHvap.
    cp_liq_eq_num : int
        Which liquid Cp equation to use (1 or 2).
    cp_liq_coefs : list[float]
        Liquid heat-capacity correlation coefficients (5 values).
    cp_liq_T_range : list[float]
        Valid temperature range [T_min, T_max] [K] for liquid Cp.
    cp_ig_eq_num : int
        Which ideal-gas Cp equation to use (1, 2, or 3).
    cp_ig_coefs : list[float]
        Ideal-gas heat-capacity correlation coefficients (5 values).
    cp_ig_T_range : list[float]
        Valid temperature range [T_min, T_max] [K] for ideal-gas Cp.
    dhf_ig : float
        Standard ideal-gas enthalpy of formation [J/mol].
    dgf_ig : float
        Standard ideal-gas Gibbs energy of formation [J/mol].
    ds_ig : float
        Standard ideal-gas entropy [J/(mol*K)].
    dh_comb : float
        Standard enthalpy of combustion [J/mol].

    The last four are NaN where the database has no value.
    """

    name: str
    formula: str
    MW: float
    Tc: float
    Pc: float
    Vc: float
    Zc: float
    acentric_factor: float
    psat_coefs: list
    psat_T_range: list
    dh_vap_coefs: list
    dh_vap_T_range: list
    cp_liq_eq_num: int
    cp_liq_coefs: list
    cp_liq_T_range: list
    cp_ig_eq_num: int
    cp_ig_coefs: list
    cp_ig_T_range: list
    dhf_ig: float
    dgf_ig: float
    ds_ig: float
    dh_comb: float

    # Size and surface for UNIQUAC; for a component of the database, from its UNIFAC or PSRK groups
    uniquacR: float = 0.0
    uniquacQ: float = 0.0
    # CAS registry number, where known
    cas: str = ""
    # UNIFAC subgroups by variant: {"UNIFAC": {subgroup number: count}, ...}, and the groups of ppr78eos:
    # {"E-PPR78": {group name: count}}; filled in for a component of the database, where they exist
    unifac_groups: dict = field(default_factory=dict)
    # Mathias-Copeman constants (c1, c2, c3) of the SRK alpha function, for PSRK;
    # set from the CAS number for a component of the database, unless they are poor
    mathias_copeman: Optional[tuple] = None
    smiles: str = ""

    def vapor_pressure(self, T: float) -> float:
        """Return saturation pressure [Pa] at temperature T [K].

        Parameters
        ----------
        T : float
            Temperature [K].

        Returns
        -------
        float
            Saturation pressure [Pa].
        """
        return _vapor_pressure(T, self.psat_coefs)

    def dh_vap(self, T: float) -> float:
        """Return molar enthalpy of vaporization [J/mol] at T [K].

        Parameters
        ----------
        T : float
            Temperature [K].

        Returns
        -------
        float
            Enthalpy of vaporization [J/mol]; 0 at Tc and NaN above it.
        """
        Tr = T / self.Tc
        if Tr > 1.0:
            return math.nan
        return _dh_vap(Tr, self.dh_vap_coefs)

    def cp_liq(self, T: float) -> float:
        """Return liquid molar heat capacity [J/(mol*K)] at T [K].

        Parameters
        ----------
        T : float
            Temperature [K].

        Returns
        -------
        float
            Liquid heat capacity [J/(mol*K)]; NaN at or above Tc for DIPPR-114.
        """
        if self.cp_liq_eq_num == 1:
            # DIPPR-100: polynomial in absolute temperature T.
            return _cp_liq_1(T, self.cp_liq_coefs)
        # DIPPR-114 (Riedel form): polynomial in reduced temperature.
        Tr = T / self.Tc
        return _cp_liq_2(Tr, self.cp_liq_coefs)

    def cp_ig(self, T: float) -> float:
        """Return ideal-gas molar heat capacity [J/(mol*K)] at T [K].

        Parameters
        ----------
        T : float
            Temperature [K].

        Returns
        -------
        float
            Ideal-gas heat capacity [J/(mol*K)].
        """
        if self.cp_ig_eq_num == 1:
            return _cp_ig_1(T, self.cp_ig_coefs)
        elif self.cp_ig_eq_num == 2:
            return _cp_ig_2(T, self.cp_ig_coefs)
        return _cp_ig_3(T, self.cp_ig_coefs)

    @classmethod
    def from_critical(
        cls,
        name: str,
        Tc: float,
        Pc: float,
        acentric_factor: float,
        *,
        MW: float = math.nan,
        formula: str = "",
        cas: str = "",
        unifac_groups: dict | None = None,
        mathias_copeman: tuple | None = None,
    ) -> "Component":
        """A component known by its critical constants only (for a cubic
        equation of state); its temperature-dependent correlations are
        absent (NaN).

        Parameters
        ----------
        name : str
        Tc : float
            Critical temperature [K].
        Pc : float
            Critical pressure [Pa].
        acentric_factor : float
        MW : float, optional
            Molar mass [kg/mol].
        formula, cas : str, optional
        unifac_groups : dict, optional
            UNIFAC subgroups by variant.
        mathias_copeman : tuple, optional
            ``(c1, c2, c3)`` for PSRK.
        """
        nan5 = [math.nan] * 5
        return cls(name=name, formula=formula, MW=MW, Tc=Tc, Pc=Pc, Vc=math.nan,
                   Zc=math.nan, acentric_factor=acentric_factor, psat_coefs=nan5,
                   psat_T_range=[math.nan, math.nan], dh_vap_coefs=nan5[:4],
                   dh_vap_T_range=[math.nan, math.nan], cp_liq_eq_num=1,
                   cp_liq_coefs=nan5, cp_liq_T_range=[math.nan, math.nan], cp_ig_eq_num=2,
                   cp_ig_coefs=nan5, cp_ig_T_range=[math.nan, math.nan], dhf_ig=math.nan,
                   dgf_ig=math.nan, ds_ig=math.nan, dh_comb=math.nan, cas=cas,
                   unifac_groups=dict(unifac_groups or {}), mathias_copeman=mathias_copeman)

    @classmethod
    def from_database(cls, name: str) -> "Component":
        """Load a single component from the built-in database.

        Parameters
        ----------
        name : str
            Component name, CAS number, chemical formula or another name such as "isopropanol"
            (case-insensitive), tried in this order.

        Returns
        -------
        Component
            The matching component.

        Raises
        ------
        KeyError
            If the component is not found in the database.
        ValueError
            If `name` is a formula that several components share (such as
            ``C8H16``); the message lists them.
        """
        return cls._from_db_index(_load_database(), _find(name))

    @staticmethod
    def search(text: str) -> list[str]:
        """The names of the database components whose name, other names, formula or CAS number contain
        ``text`` (case-insensitive)."""
        db, key = _load_database(), text.strip().lower()
        other = _identifiers()
        return [name for name, formula, cas in zip(db["component_name"], db["component_formula"], db["cas"])
                if any(key in s.lower() for s in (name, formula, cas or "", *other.get(cas, {"names": []})["names"]))]

    @classmethod
    def from_database_array(cls, names: list[str]) -> list["Component"]:
        """Load multiple components from the built-in database.

        Parameters
        ----------
        names : list[str]
            Component names, CAS numbers or chemical formulae; see
            :meth:`from_database`.

        Returns
        -------
        list[Component]
            List of matched components (in the order of `names`).

        Raises
        ------
        KeyError
            If any name is not found.
        ValueError
            If any name is a formula that several components share.
        """
        return [cls.from_database(name) for name in names]

    @classmethod
    def _from_db_index(cls, db: dict, i: int) -> "Component":
        """Construct a Component from database dict at row index i.

        Lists are copied, so that changing a component leaves the cached database intact.
        """
        # here, because eos imports this module
        from pvttool.eos.psrk import POOR_MATHIAS_COPEMAN, mathias_copeman

        cas = db["cas"][i]
        known = _identifiers().get(cas, {"smiles": "", "groups": {}})
        groups = _component_groups(known["groups"])
        r, q = _size(groups)
        return cls(
            name=db["component_name"][i],
            formula=db["component_formula"][i],
            MW=db["MW"][i],
            Tc=db["Tc"][i],
            Pc=db["Pc"][i],
            Vc=db["Vc"][i],
            Zc=db["Zc"][i],
            acentric_factor=db["acentric_factor"][i],
            psat_coefs=list(db["vapor_pressure_coefs"][i]),
            psat_T_range=list(db["vapor_pressure_T_range"][i]),
            dh_vap_coefs=list(db["dh_vaporization_coefs"][i]),
            dh_vap_T_range=list(db["dh_vaporization_T_range"][i]),
            cp_liq_eq_num=db["liquid_heat_capacity_equation_num"][i],
            cp_liq_coefs=list(db["liquid_heat_capacity_coef"][i]),
            cp_liq_T_range=list(db["liquid_heat_capacity_T_range"][i]),
            cp_ig_eq_num=db["ideal_gas_heat_capacity_equation_num"][i],
            cp_ig_coefs=list(db["ideal_gas_heat_capacity_coefs"][i]),
            cp_ig_T_range=list(db["ideal_gas_heat_capacity_T_range"][i]),
            dhf_ig=_number(db["dh_formation_ig"][i]),
            dgf_ig=_number(db["dg_formation_ig"][i]),
            ds_ig=_number(db["ds_ideal_gas"][i]),
            dh_comb=_number(db["dh_combustion"][i]),
            cas=cas,
            uniquacR=r,
            uniquacQ=q,
            unifac_groups=groups,
            smiles=known["smiles"],
            mathias_copeman=None if cas in POOR_MATHIAS_COPEMAN else mathias_copeman(cas),
        )
