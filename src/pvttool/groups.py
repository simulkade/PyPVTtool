"""UNIFAC subgroups of a molecule from its SMILES string, by ugropy.

ugropy (Brandolín et al., https://github.com/ipqa-research/ugropy) finds the
subgroups of the original UNIFAC, modified UNIFAC (Dortmund) and PSRK by
integer programming on the molecule's graph.  It is an optional dependency
(``pip install pvttool[groups]``).

UNIFAC 2.0 and Dortmund 2.0 share their parent's groups.  The liquid-liquid
table (Magnussen et al. 1981) has its own numbering: the original's subgroups are
found in it by name, except three whose names differ or are ambiguous
(:data:`_LLE_BY_NUMBER`).

Some molecules have several decompositions with the same number of groups: 2-butanone is
CH3 + CH2 + CH3CO or 2 CH3 + CH2CO.  The choice matters (its activity coefficient in water is
32 or 55), so it is not left to the solver: see :func:`_solver`.

:func:`estimate_component` makes a :class:`~pvttool.Component` of a molecule that is not in the
database, with properties by Joback and Reid's group contributions.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np

from pvttool._constants import R
from pvttool.activity.unifac import UnifacError, unifac_parameters
from pvttool.classes.component import Component, _size
from pvttool.eos.pure import P_ATM

#: The ugropy model whose groups each variant takes.
_UGROPY_MODEL = {
    "UNIFAC": "unifac",
    "UNIFAC 2.0": "unifac",
    "UNIFAC-LLE": "unifac",
    "Dortmund": "dortmund",
    "Dortmund 2.0": "dortmund",
    "NIST": "dortmund",
    "VTPR": "dortmund",
    "PSRK": "psrk",
}

#: Single-group VTPR gases/halocarbons not covered by Dortmund (RDKit canonical SMILES and common variants).
_VTPR_SINGLE_GROUPS: dict[str, int] = {
    "C": 307,                # CH4
    "C=C": 250,              # H2C=CH2
    "C=C=C": 97,             # Allene
    "N": 300,                # NH3
    "[C-]#[O+]": 301,        # CO
    "[H][H]": 302,           # H2
    "[HH]": 302,             # H2
    "S": 303,                # H2S
    "N#N": 304,              # N2
    "[Ar]": 305,             # Ar
    "O=C=O": 306,            # CO2
    "O=O": 308,              # O2
    "[2H][2H]": 309,         # D2
    "O=S=O": 310,            # SO2
    "[N-]=[N+]=O": 312,      # N2O
    "N#[N+][O-]": 312,       # N2O
    "[He]": 314,             # He
    "[Ne]": 315,             # Ne
    "Cl": 319,               # HCl
    "[Hg]": 345,             # Hg
    "FCF": 140,              # CF2H2
    "FC(F)(Cl)Cl": 143,      # CF2Cl2
    "FC(F)(F)F": 146,        # CF4
    "FC(F)(F)Br": 148,       # CF3Br
}


@functools.lru_cache(maxsize=None)
def _dortmund_to_nist() -> dict[int, int]:
    """``{Dortmund subgroup number: NIST subgroup number}`` for unambiguous mappings.

    Dortmund IDs ``1..114`` match NIST directly where present (all except 91 and 108);
    aliphatic sulfides (122..124) map to NIST 134..136.  Dortmund IDs >= 119 collide with
    unrelated NIST groups and are intentionally excluded.
    """
    nist = unifac_parameters("NIST").subgroups
    out = {k: k for k in range(1, 115) if k in nist}
    out.update({122: 134, 123: 135, 124: 136})
    return out


def _canonical_smiles(smiles: str) -> str:
    try:
        from rdkit import Chem
    except ImportError:
        return smiles.strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles.strip()
    return Chem.MolToSmiles(mol, canonical=True)


#: Original UNIFAC subgroups whose name does not identify them in the LLE table: ``CHO`` is
#: the aldehyde (20) and the secondary ether (26) in both, and the original's ``THF`` (27)
#: is ``FCH2O`` there.
_LLE_BY_NUMBER = {20: 21, 26: 29, 27: 30}

#: Ranks of the subgroups that do not rank by their number, by ugropy model; see :func:`_solver`.  The
#: alkane groups 1 to 4 rank 0 (after Dortmund's ring CH2, CH and C there), ring ethers before the open-chain
#: ones (24 to 26), and Si-O last, so that an alkoxysilane keeps its CH3O.
_RANK = {
    "unifac": {27: 23.0, 82: 200.0, 83: 200.0, 84: 200.0},
    "psrk": {27: 23.0, 82: 200.0, 83: 200.0, 84: 200.0},
    "dortmund": {2: 0.25, 3: 0.25, 4: 0.25, 27: 23.0, 78: 0.0, 79: 0.0, 80: 0.0, 83: 23.0, 84: 23.0},
}


class NoGroups(UnifacError):
    """A molecule that the variant's subgroups do not cover."""


def _ugropy():
    try:
        import ugropy
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("UNIFAC groups from SMILES need ugropy: "
                          "pip install 'pvttool[groups]'") from e
    return ugropy


@functools.lru_cache(maxsize=None)
def _lle_numbers() -> dict[int, int]:
    """``{original subgroup number: UNIFAC-LLE number}``, for the subgroups both have."""
    original, lle = unifac_parameters("UNIFAC"), unifac_parameters("UNIFAC-LLE")
    by_name = {g.name.replace(" ", "").upper(): n for n, g in lle.subgroups.items()}
    out = {}
    for n, g in original.subgroups.items():
        m = _LLE_BY_NUMBER.get(n) or by_name.get(g.name.replace(" ", "").upper())
        if m is None:
            continue
        h = lle.subgroups[m]
        if abs(g.R - h.R) > 1e-3 or abs(g.Q - h.Q) > 1e-3:
            raise RuntimeError(f"UNIFAC {n} ({g.name}) and UNIFAC-LLE {m} ({h.name}) "
                               "differ in size")
        out[n] = m
    return out


@functools.lru_cache(maxsize=None)
def _solver(model_name: str):
    """ugropy's solver with a second objective: of the decompositions with the fewest groups, the one
    whose functional subgroups have the lowest numbers.

    That is the convention of the published assignments: the methyl next to a functional group belongs
    to it (CH3CO, 18, before CH2CO, 19; CH3O, 24, before CH2O, 25).  ugropy takes whichever it finds
    first."""
    import pulp

    ug = _ugropy()
    table = getattr(ug, model_name).subgroups_info["subgroup_number"]
    special = _RANK[model_name]
    rank = {name: special.get(int(n), 0.0 if int(n) <= 4 else float(n)) for name, n in table.items()}

    class TieBreak(ug.DefaultSolver):
        def solve_one_problem(self, not_valid_solutions=()):
            fragments = list(self.overlapped_fragments.items())
            problem = pulp.LpProblem("Set_Cover_Problem", pulp.LpMinimize)
            x = problem.add_variable_dicts("x", indices=range(len(fragments)), cat="Binary")
            # The ranks sum to less than one group
            problem += pulp.lpSum((1.0 + 1e-5 * rank[name.rsplit("_", 1)[0]]) * x[i]
                                  for i, (name, _) in enumerate(fragments))
            for atom in self.universe:
                problem += pulp.lpSum(x[i] for i, (_, atoms) in enumerate(fragments)
                                      if atom in atoms) == 1
            if not_valid_solutions:
                opt = int(np.sum(np.array(not_valid_solutions[0], dtype=int)))
                if not self.search_nonoptimal:
                    problem += pulp.lpSum(x[i] for i in range(len(fragments))) == opt
                for solution in not_valid_solutions:
                    problem += (
                        pulp.lpSum(x[i] * solution[i] for i in range(len(fragments)))
                        <= sum(solution) - 1
                    )
            stats = problem.solve(pulp.getSolver("COIN_CMD", msg=False, gapRel=0.0, gapAbs=0.0))
            if not stats.has_solution:
                return None
            self.selected_fragments.append([name for i, (name, _) in enumerate(fragments)
                                            if x[i].varValue > 0.5])
            return [int(round(x[i].varValue)) for i in range(len(fragments))]

    return TieBreak


@functools.lru_cache(maxsize=4096)
def _raw_groups(smiles: str, model_name: str) -> tuple[tuple[int, int], ...]:
    ug = _ugropy()
    model = getattr(ug, model_name)
    try:
        result = model.get_groups(smiles, "smiles", solver=_solver(model_name))
    except Exception as e:  # rdkit cannot read it, or ugropy fails on it
        raise NoGroups(f"ugropy cannot fragment {smiles!r} ({e})") from e
    numbers = dict(result.subgroups_num or {})
    if not numbers:
        raise NoGroups(f"the subgroups do not cover {smiles!r}")
    return tuple(sorted((int(k), int(v)) for k, v in numbers.items()))


@functools.lru_cache(maxsize=4096)
def _groups(smiles: str, variant: str) -> tuple:
    if variant == "VTPR":
        key = _canonical_smiles(smiles)
        sg = _VTPR_SINGLE_GROUPS.get(key) or _VTPR_SINGLE_GROUPS.get(smiles.strip())
        if sg is not None:
            return ((sg, 1),)
    name = _UGROPY_MODEL[variant]
    try:
        numbers = dict(_raw_groups(smiles, name))
    except NoGroups as e:
        raise NoGroups(f"{variant}: {e}") from e
    if variant == "UNIFAC-LLE":
        lle = _lle_numbers()
        lacking = [unifac_parameters("UNIFAC").subgroups[int(k)].name
                   for k in numbers if int(k) not in lle]
        if lacking:
            raise NoGroups(f"{variant}: {smiles!r} has subgroups the LLE table lacks "
                           f"({', '.join(lacking)})")
        numbers = {lle[int(k)]: n for k, n in numbers.items()}
    elif variant == "NIST":
        mapping = _dortmund_to_nist()
        dort = unifac_parameters("Dortmund").subgroups
        lacking = [dort[int(k)].name if int(k) in dort else str(k)
                   for k in numbers if int(k) not in mapping]
        if lacking:
            raise NoGroups(f"{variant}: {smiles!r} has subgroups without an unambiguous NIST mapping "
                           f"({', '.join(lacking)})")
        numbers = {mapping[int(k)]: n for k, n in numbers.items()}
    elif variant == "VTPR":
        vtpr = unifac_parameters("VTPR").subgroups
        dort = unifac_parameters("Dortmund").subgroups
        lacking = [dort[int(k)].name if int(k) in dort else str(k)
                   for k in numbers if int(k) not in vtpr]
        if lacking:
            raise NoGroups(f"{variant}: {smiles!r} has subgroups the VTPR table lacks "
                           f"({', '.join(lacking)})")
    return tuple(sorted((int(k), int(v)) for k, v in numbers.items()))


def unifac_groups(smiles: str, variant: str = "UNIFAC") -> dict[int, int]:
    """The subgroups of the molecule ``smiles`` for the UNIFAC ``variant``.

    Parameters
    ----------
    smiles : str
        The molecule's SMILES string.
    variant : str
        One of :data:`pvttool.activity.unifac.UNIFAC_VARIANTS`.

    Returns
    -------
    dict[int, int]
        ``{subgroup number: count}`` in the variant's numbering.

    Raises
    ------
    NoGroups
        If the variant's subgroups do not cover the molecule (an atom or a
        structure no subgroup describes, e.g. a triazine ring, or an ion).
    ImportError
        If ugropy is not installed.
    """
    if variant not in _UGROPY_MODEL:
        raise KeyError(f"no UNIFAC variant {variant!r}")
    return dict(_groups(smiles, variant))


def estimate_component(
    smiles: str,
    name: str | None = None,
    Tb: float | None = None,
    *,
    Tc: float | None = None,
    Pc: float | None = None,
    acentric_factor: float | None = None,
    Vc: float | None = None,
    Tm: float | None = None,
    dH_fus: float | None = None,
) -> Component:
    """A component that is not in the database, with properties estimated from its structure.

    Joback and Reid's group contributions (Chem. Eng. Commun. 57 (1987) 233-243) give Tc, Pc, Vc, the
    ideal-gas heat capacity (good for 280 to 1100 K), enthalpy and Gibbs energy of formation, and the
    enthalpy of vaporisation at the boiling point, which follows Watson's equation elsewhere.  The acentric factor and
    the vapour pressure are Lee and Kesler's; the latter is 1 atm at the boiling point.  The UNIFAC groups are those
    of :func:`unifac_groups`, for the variants that cover the molecule.

    The boiling point matters most: **give a measured one if you can**.  Over the 463
    components of the database that the method covers, the median error and the 90 % quantile are

    ==================================  ==============  ==============
    property                            with Tb         without
    ==================================  ==============  ==============
    Tc                                  0.6, 2.7 %      2.8, 10 %
    Pc                                  3.4, 14 %       3.4, 14 %
    Vc                                  1.8, 7.6 %      1.8, 7.6 %
    vapour pressure at 298 K            5, 41 %         35, 124 %
    enthalpy of vaporisation at Tb      3.3, 16 %       4.7, 21 %
    ideal-gas Cp at 400 K               1.4, 6.4 %      1.4, 6.4 %
    enthalpy of formation               5, 57 kJ/mol    5, 57 kJ/mol
    ==================================  ==============  ==============

    Joback and Reid fitted the method to many of the same compounds, so expect less of it for others.

    Parameters
    ----------
    smiles : str
        The molecule's SMILES string.
    name : str, optional
        The component's name (default: the SMILES).
    Tb : float, optional
        Measured normal boiling point [K] (default: Joback and Reid's estimate).
    Tc, Pc, acentric_factor, Vc : float, optional
        Measured critical temperature [K], pressure [Pa], acentric factor and critical volume [m³/mol].  They
        replace the estimates, also in the vapour pressure and the enthalpy of vaporization.  Without
        ``acentric_factor`` it follows from ``Tb``, ``Tc`` and ``Pc``.
    Tm : float, optional
        Measured melting temperature [K] (default: NaN).
    dH_fus : float, optional
        Measured enthalpy of fusion at ``Tm`` [J/mol] (default: NaN).

    Returns
    -------
    Component
        With NaN for the liquid's heat capacity and the standard entropy, which the method does not give, and for
        the ideal gas's heat capacity if a group has no contribution to it.

    Raises
    ------
    ValueError
        If a value is given and is not positive and finite.
    NoGroups
        If the method's groups do not cover the molecule, or it lies outside the method's plausible
        domain (e.g. past the parabolic turnaround of Joback's ``Tc`` formula, implausible ``Zc`` or
        ``omega``).
    ImportError
        If ugropy is not installed.
    """
    if Tb is not None:
        Tb = float(Tb)
        if not (math.isfinite(Tb) and Tb > 0.0):
            raise ValueError(f"estimate_component: Tb must be a positive finite temperature [K] (got {Tb!r})")
    for what, value in (("Tc", Tc), ("Pc", Pc), ("Vc", Vc)):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"estimate_component: {what} must be positive and finite (got {value!r})")
    if acentric_factor is not None and not math.isfinite(acentric_factor):
        raise ValueError(f"estimate_component: acentric_factor must be finite (got {acentric_factor!r})")
    if Tm is not None:
        Tm = float(Tm)
        if not (math.isfinite(Tm) and Tm > 0.0):
            raise ValueError(f"estimate_component: Tm must be a positive finite temperature [K] (got {Tm!r})")
    if dH_fus is not None:
        dH_fus = float(dH_fus)
        if not (math.isfinite(dH_fus) and dH_fus >= 0.0):
            raise ValueError(f"estimate_component: dH_fus must be a non-negative finite enthalpy [J/mol] (got {dH_fus!r})")
    ug = _ugropy()
    try:
        with np.errstate(invalid="ignore"):
            j = ug.joback.get_groups(smiles, "smiles", normal_boiling_point=Tb)
    except Exception as e:
        raise NoGroups(f"Joback: ugropy cannot fragment {smiles!r} ({e})") from e
    if not j.subgroups:
        raise NoGroups(f"Joback: the groups do not cover {smiles!r}")
    Tb_val = float(j.normal_boiling_point.magnitude) if Tb is None else Tb
    if not (math.isfinite(Tb_val) and Tb_val > 0.0):
        raise NoGroups(f"Joback: no plausible boiling point for {smiles!r} (Tb = {Tb_val:.4g} K)")
    contrib = ug.joback.properties_contributions["Tc"]
    sum_dt = float(sum(count * contrib.loc[g] for g, count in j.subgroups.items()))
    estimated_Tc = Tc is None
    Tc = float(j.critical_temperature.magnitude if Tc is None else Tc)
    Pc = float(j.critical_pressure.magnitude * 1e5 if Pc is None else Pc)
    Vc = float(j.critical_volume.magnitude * 1e-6 if Vc is None else Vc)
    Zc = Pc * Vc / (R * Tc)
    if estimated_Tc and sum_dt > 0.4825:
        raise NoGroups(f"Joback: no plausible critical temperature for {smiles!r} "
                       f"(sum(dT) = {sum_dt:.4g} exceeds 0.4825 turnaround limit)")
    if not (math.isfinite(Tc) and Tc > 0.0 and 0.4 < Tb_val / Tc < 0.9):
        raise NoGroups(f"Joback: no plausible critical temperature for {smiles!r} (Tb = {Tb_val:.4g} K, "
                       f"Tc = {Tc:.4g} K)")
    if not (math.isfinite(Pc) and Pc > 0.0):
        raise NoGroups(f"Joback: no plausible critical pressure for {smiles!r} (Pc = {Pc:.4g} Pa)")
    if math.isfinite(Vc) and (Vc <= 0.0 or not 0.12 <= Zc <= 0.36):
        raise NoGroups(f"Joback: no plausible critical compressibility for {smiles!r} "
                       f"(Vc = {Vc:.4g} m3/mol, Zc = {Zc:.4g})")

    # Lee and Kesler: ln(P/Pc) = a0 - a1/Tr - a2 ln Tr + a3 Tr^6, each a = f0 + omega f1
    f0, f1 = (5.92714, 6.09648, 1.28862, 0.169347), (15.2518, 15.6875, 13.4721, 0.43577)
    terms = (1.0, -Tc / Tb_val, -math.log(Tb_val / Tc), (Tb_val / Tc) ** 6)
    omega = ((math.log(P_ATM / Pc) - sum(f * t for f, t in zip(f0, terms)))
             / sum(f * t for f, t in zip(f1, terms))) if acentric_factor is None else float(acentric_factor)
    if not (math.isfinite(omega) and -0.4 <= omega <= 2.5):
        raise NoGroups(f"Joback: no plausible acentric factor for {smiles!r} (omega = {omega:.4g})")
    if omega > 1.0 or (estimated_Tc and sum_dt > 0.40):
        warnings.warn(
            f"estimate_component: {smiles!r} is near the upper size limit of Joback's method "
            f"(sum(dT)={sum_dt:.3f}, omega={omega:.3f}); critical and vapour-pressure estimates may be inaccurate",
            UserWarning,
            stacklevel=2,
        )
    a = [x + omega * y for x, y in zip(f0, f1)]
    psat = [math.log(Pc) + a[0] + a[2] * math.log(Tc), -a[1] * Tc, -a[2], a[3] / Tc**6, 6.0]

    c = Component.from_critical(
        name or smiles, Tc, Pc, omega, MW=float(j.molecular_weight.magnitude) / 1e3,
        formula=_formula(j.molecule))
    c.smiles = smiles
    c.Vc = Vc
    c.Zc = Zc
    if Tm is not None:
        c.Tm = Tm
    if dH_fus is not None:
        c.dH_fus = dH_fus
    c.psat_coefs, c.psat_T_range = psat, [0.5 * Tc, Tc]
    dh = float(j.vaporization_enthalpy.magnitude) * 1e3
    c.dh_vap_coefs, c.dh_vap_T_range = [1e3 * dh / (1.0 - Tb_val / Tc) ** 0.38, 0.38, 0.0, 0.0], [0.5 * Tc, Tc]
    cp = [float(v) for v in j.heat_capacity_ideal_gas_params]
    if cp:
        c.cp_ig_coefs, c.cp_ig_T_range = [1e3 * v for v in cp] + [0.0], [280.0, 1100.0]
    c.dhf_ig = float(j.ig_enthalpy_formation.magnitude) * 1e3
    c.dgf_ig = float(j.ig_gibbs_formation.magnitude) * 1e3
    for variant in _UGROPY_MODEL:
        try:
            c.unifac_groups[variant] = unifac_groups(smiles, variant)
        except NoGroups:
            pass
    c.uniquacR, c.uniquacQ = _size(c.unifac_groups)
    return c


def _formula(molecule) -> str:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    return CalcMolFormula(molecule)
