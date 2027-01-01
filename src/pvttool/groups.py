"""UNIFAC subgroups of a molecule from its SMILES string, by ugropy.

ugropy (Brandolín et al., https://github.com/ipqa-research/ugropy) finds the
subgroups of the original UNIFAC, modified UNIFAC (Dortmund) and PSRK by
integer programming on the molecule's graph.  It is an optional dependency
(``pip install pvttool[groups]``).

UNIFAC 2.0 and Dortmund 2.0 share their parent's groups.  The liquid-liquid
table (Magnussen et al. 1981) has its own numbering: the original's subgroups are
found in it by name, except three whose names differ or are ambiguous
(:data:`_LLE_BY_NUMBER`).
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


@functools.lru_cache(maxsize=4096)
def _groups(smiles: str, variant: str) -> tuple:
    ug = _ugropy()
    model = getattr(ug, _UGROPY_MODEL[variant])
    try:
        result = model.get_groups(smiles, "smiles")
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
