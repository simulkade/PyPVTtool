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
"""

from __future__ import annotations

import functools

from pvttool.activity.unifac import UnifacError, unifac_parameters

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
