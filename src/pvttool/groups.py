"""UNIFAC subgroups of a molecule from its SMILES string, by ugropy.

ugropy (Brandolín et al., https://github.com/ipqa-research/ugropy) finds the
subgroups of the original UNIFAC, modified UNIFAC (Dortmund) and PSRK by
integer programming on the molecule's graph.  It is an optional dependency
(``pip install pvttool[groups]``).

UNIFAC 2.0 and Dortmund 2.0 share their parent's groups.  The liquid-liquid
table (Magnussen et al. 1981) has its own numbering: its subgroups are the
original's by name.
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


class NoGroups(UnifacError):
    """A molecule that the variant's subgroups do not cover."""


def _ugropy():
    try:
        import ugropy
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("UNIFAC groups from SMILES need ugropy: "
                          "pip install 'pvttool[groups]'") from e
    return ugropy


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
        p = unifac_parameters(variant)
        names = dict(result.subgroups)
        try:
            numbers = {p.subgroup_by_name(n).number: k for n, k in names.items()}
        except UnifacError as e:
            raise NoGroups(f"{variant}: {smiles!r} has a subgroup the LLE table lacks "
                           f"({e})") from e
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
