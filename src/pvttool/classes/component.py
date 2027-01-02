"""Pure-component thermodynamic properties."""

from __future__ import annotations

import difflib
import functools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING
import warnings

import numpy as np

if TYPE_CHECKING:
    from pvttool.eos.cpa import CPAParameters
    from pvttool.eos.pcsaft import PCSAFTParameters


# ---------------------------------------------------------------------------
# Correlation functions (translated directly from MATLAB function handles)
# ---------------------------------------------------------------------------

def _lee_kesler_psat_coefs(Tc: float, Pc: float, omega: float) -> list[float]:
    """Extended-Antoine coefficients matching the Lee-Kesler vapor-pressure correlation."""
    f0 = (5.92714, 6.09648, 1.28862, 0.169347)
    f1 = (15.2518, 15.6875, 13.4721, 0.43577)
    a = [x + omega * y for x, y in zip(f0, f1)]
    return [math.log(Pc) + a[0] + a[2] * math.log(Tc), -a[1] * Tc, -a[2], a[3] / Tc**6, 6.0]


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
def _smiles_index() -> dict[str, int]:
    """Rows by exact SMILES string from ``identifiers.json``."""
    rows = _database_index()[1]
    return {r["smiles"]: rows[cas] for cas, r in _identifiers().items() if r["smiles"] and cas in rows}


@functools.lru_cache(maxsize=1)
def _canonical_smiles_index() -> dict[str, int]:
    """Rows by RDKit canonical SMILES (called only when ``rdkit`` is installed)."""
    from rdkit import Chem

    out: dict[str, int] = {}
    for smi, idx in _smiles_index().items():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canon = Chem.MolToSmiles(mol, canonical=True)
            out.setdefault(canon, idx)
    return out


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
    """``Component.groups`` from the file's groups, whose keys are strings."""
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
    uniquac_r: float = 0.0
    uniquac_q: float = 0.0
    # CAS registry number, where known
    cas: str = ""
    # Group decompositions by system/variant: e.g. {"UNIFAC": {subgroup: count}, ...},
    # {"E-PPR78": {group: count}}, {"GC-PC-SAFT": ...}, {"SAFT-gamma-Mie": ...}
    groups: dict = field(default_factory=dict)
    # Mathias-Copeman constants (c1, c2, c3) of the SRK alpha function, for PSRK;
    # set from the CAS number for a component of the database, unless they are poor
    mathias_copeman: Optional[tuple] = None
    # Twu (1991) PR alpha constants (L, M, N) and volume translation c [m³/mol], for VTPR;
    # set from the CAS number for a component of the database, unless they are poor
    twu_pr: Optional[tuple] = None
    volume_translation: Optional[float] = None
    # Simplified CPA (sCPA) parameters, for cpaeos; set from the CAS number where published
    cpa: Optional["CPAParameters"] = None
    # PC(P)-SAFT parameters, for pcsafteos; set from the CAS number where published
    pcsaft: Optional["PCSAFTParameters"] = None
    smiles: str = ""
    # Normal melting temperature [K] and enthalpy of fusion at Tm [J/mol]; NaN if unknown.  Some dH_fus of the
    # database are estimates: "Hfus:Joback(est)" in its thermal_source column
    Tm: float = math.nan
    dH_fus: float = math.nan

    def solid_fugacity_ratio(self, T: float, dCp: float | str = 0.0) -> float:
        """Natural logarithm of the pure solid/liquid fugacity ratio ``ln(f_S / f_L)`` at ``T`` [K].

        ``dCp`` may be a constant ``Cp_L - Cp_S`` [J/(mol K)] or ``"entropy"``
        (setting ``dCp = dH_fus / Tm``).
        """
        from pvttool.activity.solubility import solid_fugacity_ratio

        return float(solid_fugacity_ratio(T, self.Tm, self.dH_fus, dCp=dCp))

    def solid_vapor_pressure(self, T: float, dCp: float | str = 0.0) -> float:
        """Solid (sublimation) vapor pressure [Pa] at ``T`` [K] from liquid vapor pressure and fusion data."""
        from pvttool.activity.solubility import solid_vapor_pressure

        return float(solid_vapor_pressure(T, self.vapor_pressure(T), self.Tm, self.dH_fus, dCp=dCp))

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
        groups: dict | None = None,
        mathias_copeman: tuple | None = None,
        Vc: float = math.nan,
        Tm: float = math.nan,
        dH_fus: float = math.nan,
        smiles: str = "",
        cpa: Any = None,
        pcsaft: Any = None,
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
        groups : dict, optional
            Group decompositions by system/variant.
        mathias_copeman : tuple, optional
            ``(c1, c2, c3)`` for PSRK.
        Vc : float, optional
            Critical molar volume [m³/mol].
        Tm : float, optional
            Normal melting temperature [K].
        dH_fus : float, optional
            Enthalpy of fusion at ``Tm`` [J/mol].
        smiles : str, optional
            SMILES string.
        cpa : CPAParameters, optional
            Pure-component sCPA parameters for :func:`~pvttool.cpaeos`.
        pcsaft : PCSAFTParameters, optional
            Pure-component PC(P)-SAFT parameters for :func:`~pvttool.pcsafteos`.
        """
        from pvttool._constants import R

        nan5 = [math.nan] * 5
        Zc = (Pc * Vc / (R * Tc)) if (math.isfinite(Vc) and Vc > 0.0 and math.isfinite(Tc) and Tc > 0.0
                                       and math.isfinite(Pc) and Pc > 0.0) else math.nan
        return cls(name=name, formula=formula, MW=MW, Tc=Tc, Pc=Pc, Vc=Vc,
                   Zc=Zc, acentric_factor=acentric_factor, psat_coefs=nan5,
                   psat_T_range=[math.nan, math.nan], dh_vap_coefs=nan5[:4],
                   dh_vap_T_range=[math.nan, math.nan], cp_liq_eq_num=1,
                   cp_liq_coefs=nan5, cp_liq_T_range=[math.nan, math.nan], cp_ig_eq_num=2,
                   cp_ig_coefs=nan5, cp_ig_T_range=[math.nan, math.nan], dhf_ig=math.nan,
                   dgf_ig=math.nan, ds_ig=math.nan, dh_comb=math.nan, cas=cas,
                   groups=dict(groups or {}), mathias_copeman=mathias_copeman,
                   cpa=cpa, pcsaft=pcsaft, smiles=smiles, Tm=Tm, dH_fus=dH_fus)

    @classmethod
    def from_pcsaft(
        cls,
        name: str,
        pcsaft: "PCSAFTParameters",
        *,
        MW: float = math.nan,
        formula: str = "",
        cas: str = "",
        smiles: str = "",
        Tm: float = math.nan,
        dH_fus: float = math.nan,
    ) -> "Component":
        """Create a component defined by PC(P)-SAFT parameters without critical constants."""
        return cls.from_critical(
            name,
            math.nan,
            math.nan,
            math.nan,
            MW=MW,
            formula=formula,
            cas=cas,
            smiles=smiles,
            Tm=Tm,
            dH_fus=dH_fus,
            pcsaft=pcsaft,
        )

    @classmethod
    def from_smiles(
        cls,
        smiles: str,
        name: str | None = None,
        *,
        estimate: bool = True,
        Tb: float | None = None,
        Tc: float | None = None,
        Pc: float | None = None,
        acentric_factor: float | None = None,
        Vc: float | None = None,
        Tm: float | None = None,
        dH_fus: float | None = None,
        MW: float | None = None,
        estimate_psat: bool = True,
    ) -> "Component":
        """Resolve a component from a SMILES string.

        Checks the built-in database first (by exact SMILES, and by RDKit canonical SMILES when
        ``rdkit`` is installed).  On a database miss, uses user-supplied ``(Tc, Pc, acentric_factor)``
        if all three are given (also assigning group decompositions and RDKit MW/formula when
        ``ugropy`` / ``rdkit`` are available, and Lee–Kesler ``psat_coefs`` when
        ``estimate_psat=True``), otherwise falls back to :func:`pvttool.groups.estimate_component`
        when ``estimate=True`` (with the values given here in place of its estimates), or raises ``KeyError``
        when ``estimate=False``.

        For a compound of the database, a given ``Tc``, ``Pc`` or ``acentric_factor`` leaves the measured
        vapour pressure and enthalpy of vaporization as they are, up to ``Tc`` at most.  ``Tb`` serves only for
        the estimates; where it is not used, there is a ``UserWarning``.  Pass ``estimate_psat=False``
        to leave ``psat_coefs`` as NaN when supplying all three critical constants for a non-database
        compound.

        Raises
        ------
        ValueError
            If ``smiles`` is empty or invalid (when ``rdkit`` is installed).
        KeyError
            If not in the database and ``estimate=False`` without full critical constants.
        """
        from pvttool._constants import R

        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("from_smiles: smiles must be a non-empty string")
        smi = smiles.strip()

        idx = _smiles_index().get(smi)
        if idx is None:
            try:
                from rdkit import Chem
            except ImportError:
                Chem = None
            if Chem is not None:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"from_smiles: invalid SMILES {smiles!r}")
                canon = Chem.MolToSmiles(mol, canonical=True)
                idx = _canonical_smiles_index().get(canon)

        def _apply_overrides(comp: "Component") -> "Component":
            changed_crit = False
            if name is not None:
                comp.name = name
            if Tc is not None:
                comp.Tc = float(Tc)
                changed_crit = True
            if Pc is not None:
                comp.Pc = float(Pc)
                changed_crit = True
            if acentric_factor is not None:
                comp.acentric_factor = float(acentric_factor)
            if Vc is not None:
                comp.Vc = float(Vc)
                changed_crit = True
            if Tm is not None:
                comp.Tm = float(Tm)
            if dH_fus is not None:
                comp.dH_fus = float(dH_fus)
            if MW is not None:
                comp.MW = float(MW)
            if changed_crit or acentric_factor is not None:
                comp.mathias_copeman = None
                comp.twu_pr = None
                comp.volume_translation = None
                comp.cpa = None
                comp.pcsaft = None
            if Tc is not None:
                # The correlations are measured, and stay, but not above the critical temperature
                comp.psat_T_range[1] = min(comp.psat_T_range[1], comp.Tc)
                comp.dh_vap_T_range[1] = min(comp.dh_vap_T_range[1], comp.Tc)
            if changed_crit:
                comp.Zc = (comp.Pc * comp.Vc / (R * comp.Tc)
                           if (math.isfinite(comp.Vc) and comp.Vc > 0.0
                               and math.isfinite(comp.Tc) and comp.Tc > 0.0
                               and math.isfinite(comp.Pc) and comp.Pc > 0.0)
                           else math.nan)
            return comp

        if Tb is not None and (idx is not None or None not in (Tc, Pc, acentric_factor)):
            warnings.warn(
                "from_smiles: Tb is not used: it serves to estimate the critical constants, and "
                + ("the component is in the database" if idx is not None else "Tc, Pc and acentric_factor are given"),
                UserWarning, stacklevel=2)

        if idx is not None:
            return _apply_overrides(cls._from_db_index(_load_database(), idx))

        if Tc is not None and Pc is not None and acentric_factor is not None:
            mw_val = float(MW) if MW is not None else math.nan
            formula = ""
            groups: dict = {}
            r_val, q_val = 0.0, 0.0
            try:
                from rdkit import Chem
                from rdkit.Chem.Descriptors import MolWt
                from rdkit.Chem.rdMolDescriptors import CalcMolFormula

                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"from_smiles: invalid SMILES {smiles!r}")
                formula = CalcMolFormula(mol)
                if MW is None:
                    mw_val = float(MolWt(mol)) / 1e3
            except ImportError:
                pass
            try:
                from pvttool.groups import NoGroups, _UGROPY_MODEL, unifac_groups

                for variant in _UGROPY_MODEL:
                    try:
                        groups[variant] = unifac_groups(smi, variant)
                    except NoGroups:
                        pass
                r_val, q_val = _size(groups)
            except ImportError:
                pass
            comp = cls.from_critical(
                name or smi,
                float(Tc),
                float(Pc),
                float(acentric_factor),
                MW=mw_val,
                formula=formula,
                groups=groups,
                Vc=math.nan if Vc is None else float(Vc),
                Tm=math.nan if Tm is None else float(Tm),
                dH_fus=math.nan if dH_fus is None else float(dH_fus),
                smiles=smi,
            )
            comp.uniquac_r, comp.uniquac_q = r_val, q_val
            if (
                estimate_psat
                and math.isfinite(comp.Tc)
                and comp.Tc > 0.0
                and math.isfinite(comp.Pc)
                and comp.Pc > 0.0
                and math.isfinite(comp.acentric_factor)
            ):
                comp.psat_coefs = _lee_kesler_psat_coefs(comp.Tc, comp.Pc, comp.acentric_factor)
                comp.psat_T_range = [0.5 * comp.Tc, comp.Tc]
            return comp

        if estimate:
            from pvttool.groups import estimate_component

            comp = estimate_component(smi, name=name, Tb=Tb, Tc=Tc, Pc=Pc, acentric_factor=acentric_factor,
                                      Vc=Vc, Tm=Tm, dH_fus=dH_fus)
            if MW is not None:
                comp.MW = float(MW)
            return comp

        raise KeyError(f"SMILES {smiles!r} not found in database")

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
        from pvttool.eos.cpa import cpa_parameters
        from pvttool.eos.pcsaft import pcsaft_parameters
        from pvttool.eos.psrk import POOR_MATHIAS_COPEMAN, mathias_copeman
        from pvttool.eos.vtpr import POOR_TWU_PR, twu_pr

        cas = db["cas"][i]
        known = _identifiers().get(cas, {"smiles": "", "groups": {}})
        groups = _component_groups(known["groups"])
        r, q = _size(groups)
        tp = None if cas in POOR_TWU_PR else twu_pr(cas)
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
            uniquac_r=r,
            uniquac_q=q,
            groups=groups,
            smiles=known["smiles"],
            mathias_copeman=None if cas in POOR_MATHIAS_COPEMAN else mathias_copeman(cas),
            twu_pr=None if tp is None else tp[:3],
            volume_translation=None if tp is None else tp[3],
            cpa=cpa_parameters(cas),
            pcsaft=pcsaft_parameters(cas),
            Tm=_number(db["Tm"][i]) if "Tm" in db else math.nan,
            dH_fus=_number(db["dH_fus"][i]) if "dH_fus" in db else math.nan,
        )
