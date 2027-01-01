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
    "PSRK": "psrk",
}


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
            stats = problem.solve(pulp.getSolver("COIN_CMD", msg=False, gapRel=0.0, gapAbs=0.0))
            if not stats.has_solution:
                return None
            self.selected_fragments.append([name for i, (name, _) in enumerate(fragments)
                                            if x[i].varValue > 0.5])
            return [int(round(x[i].varValue)) for i in range(len(fragments))]

    return TieBreak


@functools.lru_cache(maxsize=4096)
def _groups(smiles: str, variant: str) -> tuple:
    ug = _ugropy()
    name = _UGROPY_MODEL[variant]
    model = getattr(ug, name)
    try:
        result = model.get_groups(smiles, "smiles", solver=_solver(name))
    except Exception as e:  # rdkit cannot read it, or ugropy fails on it
        raise NoGroups(f"{variant}: ugropy cannot fragment {smiles!r} ({e})") from e
    numbers = dict(result.subgroups_num or {})
    if not numbers:
        raise NoGroups(f"{variant}: the subgroups do not cover {smiles!r}")
    if variant == "UNIFAC-LLE":
        lle = _lle_numbers()
        lacking = [unifac_parameters("UNIFAC").subgroups[int(k)].name
                   for k in numbers if int(k) not in lle]
        if lacking:
            raise NoGroups(f"{variant}: {smiles!r} has subgroups the LLE table lacks "
                           f"({', '.join(lacking)})")
        numbers = {lle[int(k)]: n for k, n in numbers.items()}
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


def estimate_component(smiles: str, name: str | None = None, Tb: float | None = None) -> Component:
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

    Returns
    -------
    Component
        With NaN for the liquid's heat capacity and the standard entropy, which the method does not give, and for
        the ideal gas's heat capacity if a group has no contribution to it.

    Raises
    ------
    NoGroups
        If the method's groups do not cover the molecule, or it is too large for the method: Tc no longer
        exceeds Tb by a plausible ratio.
    ImportError
        If ugropy is not installed.
    """
    ug = _ugropy()
    try:
        with np.errstate(invalid="ignore"):
            j = ug.joback.get_groups(smiles, "smiles", normal_boiling_point=Tb)
    except Exception as e:
        raise NoGroups(f"Joback: ugropy cannot fragment {smiles!r} ({e})") from e
    if not j.subgroups:
        raise NoGroups(f"Joback: the groups do not cover {smiles!r}")
    Tb = float(Tb or j.normal_boiling_point.magnitude)
    Tc, Pc = float(j.critical_temperature.magnitude), float(j.critical_pressure.magnitude) * 1e5
    if not 0.4 < Tb / Tc < 0.9:
        raise NoGroups(f"Joback: no plausible critical temperature for {smiles!r} (Tb = {Tb:.4g} K, "
                       f"Tc = {Tc:.4g} K)")

    # Lee and Kesler: ln(P/Pc) = a0 - a1/Tr - a2 ln Tr + a3 Tr^6, each a = f0 + omega f1
    f0, f1 = (5.92714, 6.09648, 1.28862, 0.169347), (15.2518, 15.6875, 13.4721, 0.43577)
    terms = (1.0, -Tc / Tb, -math.log(Tb / Tc), (Tb / Tc) ** 6)
    omega = ((math.log(P_ATM / Pc) - sum(f * t for f, t in zip(f0, terms)))
             / sum(f * t for f, t in zip(f1, terms)))
    a = [x + omega * y for x, y in zip(f0, f1)]
    psat = [math.log(Pc) + a[0] + a[2] * math.log(Tc), -a[1] * Tc, -a[2], a[3] / Tc**6, 6.0]

    c = Component.from_critical(
        name or smiles, Tc, Pc, omega, MW=float(j.molecular_weight.magnitude) / 1e3,
        formula=_formula(j.molecule))
    c.smiles = smiles
    c.Vc = float(j.critical_volume.magnitude) * 1e-6
    c.Zc = Pc * c.Vc / (R * Tc)
    c.psat_coefs, c.psat_T_range = psat, [0.5 * Tc, Tc]
    dh = float(j.vaporization_enthalpy.magnitude) * 1e3
    c.dh_vap_coefs, c.dh_vap_T_range = [1e3 * dh / (1.0 - Tb / Tc) ** 0.38, 0.38, 0.0, 0.0], [0.5 * Tc, Tc]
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
