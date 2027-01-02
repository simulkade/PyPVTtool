"""SAFT-gamma-Mie SMILES fragmentation, parameter extension, and component builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import math
from typing import Any

from .parameters import (
    SAFTGammaMieGroup,
    SAFTGammaMieParameters,
    _assoc_key,
    saft_gamma_mie_parameters,
)


def _resolve_table(table: SAFTGammaMieParameters | None) -> SAFTGammaMieParameters:
    return saft_gamma_mie_parameters() if table is None else table


def extend_saft_gamma_mie(
    base: SAFTGammaMieParameters | None = None,
    groups: Mapping[str, SAFTGammaMieGroup | Mapping[str, Any]] | None = None,
    unlike: Mapping[tuple[str, str], Any] | None = None,
    assoc: Mapping[tuple[tuple[str, str], tuple[str, str]], tuple[float, float]] | None = None,
    smarts_order: Sequence[str] | None = None,
    *,
    variant: str | None = None,
) -> SAFTGammaMieParameters:
    """Return a new :class:`SAFTGammaMieParameters` extended with custom groups/interactions.

    Does not mutate ``base``.  Newly added groups with a ``smarts`` pattern are prepended
    ahead of ``base.smarts_order`` unless an explicit ``smarts_order`` is provided.

    Parameters
    ----------
    base : SAFTGammaMieParameters, optional
        Base parameter table (defaults to :func:`saft_gamma_mie_parameters`).
    groups : mapping, optional
        ``{group_id: SAFTGammaMieGroup | dict}``.
    unlike : mapping, optional
        ``{(g1, g2): {"epsilon": ..., "lambda_r": ..., "lambda_a": ...}}`` or tuples
        ``(epsilon, lambda_r)`` / ``(epsilon, lambda_r, lambda_a)``.
    assoc : mapping, optional
        ``{((g1, s1), (g2, s2)): (epsilon_assoc [K], bondvol [m^3])}``.
    smarts_order : sequence of str, optional
        Explicit SMARTS matching priority order.
    variant : str, optional
        Name for the extended table (defaults to ``f"{base.variant} (extended)"``).
    """
    src = _resolve_table(base)
    new_groups = dict(src.groups)
    added_smarts: list[str] = []
    removed_smarts: set[str] = set()

    if groups:
        for gid, spec in groups.items():
            if isinstance(spec, SAFTGammaMieGroup):
                grp = spec if spec.name == gid else SAFTGammaMieGroup(
                    name=gid,
                    vst=spec.vst,
                    S=spec.S,
                    sigma=spec.sigma,
                    epsilon=spec.epsilon,
                    lambda_r=spec.lambda_r,
                    lambda_a=spec.lambda_a,
                    molarweight=spec.molarweight,
                    sites=spec.sites,
                    smarts=spec.smarts,
                )
            elif isinstance(spec, Mapping):
                grp = SAFTGammaMieGroup(
                    name=gid,
                    vst=int(spec.get("vst", 1)),
                    S=float(spec["S"]),
                    sigma=float(spec["sigma"]),
                    epsilon=float(spec["epsilon"]),
                    lambda_r=float(spec["lambda_r"]),
                    lambda_a=float(spec.get("lambda_a", 6.0)),
                    molarweight=float(spec.get("molarweight", 0.0)),
                    sites=tuple((str(s[0]), int(s[1])) for s in spec.get("sites", ())),
                    smarts=spec.get("smarts"),
                )
            else:
                raise TypeError(f"extend_saft_gamma_mie: group spec for {gid!r} must be SAFTGammaMieGroup or dict")
            new_groups[gid] = grp
            if grp.smarts:
                if gid not in src.smarts_order:
                    added_smarts.append(gid)
            elif gid in src.smarts_order:
                removed_smarts.add(gid)

    new_unlike = dict(src.unlike)
    if unlike:
        for (a, b), val in unlike.items():
            key = (a, b) if a <= b else (b, a)
            if isinstance(val, Mapping):
                eps = None if val.get("epsilon") is None else float(val["epsilon"])
                lr = None if val.get("lambda_r") is None else float(val["lambda_r"])
                la = None if val.get("lambda_a") is None else float(val["lambda_a"])
            elif isinstance(val, (tuple, list)):
                if len(val) == 2:
                    eps, lr = (None if val[0] is None else float(val[0]),
                               None if val[1] is None else float(val[1]))
                    la = None
                elif len(val) == 3:
                    eps = None if val[0] is None else float(val[0])
                    lr = None if val[1] is None else float(val[1])
                    la = None if val[2] is None else float(val[2])
                else:
                    raise ValueError(f"extend_saft_gamma_mie: unlike tuple for {key!r} must have 2 or 3 elements")
            else:
                raise TypeError(f"extend_saft_gamma_mie: unlike entry for {key!r} must be dict or tuple")
            new_unlike[key] = (eps, lr, la)

    new_assoc = dict(src.assoc)
    if assoc:
        for ((g1, s1), (g2, s2)), (eps_a, bv) in assoc.items():
            eps_f = float(eps_a)
            bv_f = float(bv)
            if not (math.isfinite(eps_f) and eps_f >= 0.0):
                raise ValueError(f"extend_saft_gamma_mie: invalid epsilon_assoc {eps_a!r}")
            if not (math.isfinite(bv_f) and bv_f >= 0.0):
                raise ValueError(f"extend_saft_gamma_mie: invalid bondvol {bv!r}")
            new_assoc[_assoc_key(g1, s1, g2, s2)] = (eps_f, bv_f)

    if smarts_order is not None:
        order: list[str] = []
        for gid in smarts_order:
            if gid not in new_groups:
                raise ValueError(f"extend_saft_gamma_mie: smarts_order references unknown group {gid!r}")
            if not new_groups[gid].smarts:
                raise ValueError(f"extend_saft_gamma_mie: group {gid!r} in smarts_order has no SMARTS pattern")
            order.append(gid)
        new_order = tuple(order)
    else:
        kept_base = [gid for gid in src.smarts_order if gid not in removed_smarts and new_groups[gid].smarts]
        new_order = tuple(added_smarts + kept_base)

    return SAFTGammaMieParameters(
        variant=variant or f"{src.variant} (extended)",
        groups=new_groups,
        unlike=new_unlike,
        assoc=new_assoc,
        smarts_order=new_order,
        references=src.references,
    )


@functools.lru_cache(maxsize=64)
def _compile_smarts_entries(chem_mod, entries: tuple[tuple[str, str], ...]) -> list[tuple[str, Any]]:
    compiled = []
    for gid, smarts in entries:
        pat = chem_mod.MolFromSmarts(smarts)
        if pat is None:
            raise RuntimeError(f"Invalid SMARTS pattern for SAFT-gamma-Mie group {gid!r}: {smarts!r}")
        compiled.append((gid, pat))
    return compiled


@functools.lru_cache(maxsize=1)
def _compile_smarts_cached(chem_mod) -> list[tuple[str, Any]]:
    table = saft_gamma_mie_parameters()
    entries = tuple((gid, table.groups[gid].smarts or "") for gid in table.smarts_order)
    return _compile_smarts_entries(chem_mod, entries)


def _compiled_for_table(chem_mod, table: SAFTGammaMieParameters) -> list[tuple[str, Any]]:
    if table is saft_gamma_mie_parameters():
        return _compile_smarts_cached(chem_mod)
    entries = tuple((gid, table.groups[gid].smarts or "") for gid in table.smarts_order)
    return _compile_smarts_entries(chem_mod, entries)


def saft_gamma_mie_groups(
    smiles: str,
    *,
    table: SAFTGammaMieParameters | None = None,
) -> dict[str, int]:
    """Fragment a SMILES string into SAFT-gamma-Mie functional groups.

    Requires RDKit (``pip install 'pvttool[groups]'``), imported lazily here.

    Raises
    ------
    ImportError
        If RDKit is not installed.
    ValueError
        If ``smiles`` is invalid, empty, uncovered by the parameter table, or fails
        the molecular-weight check.
    """
    try:
        from rdkit import Chem
    except ImportError as e:
        raise ImportError(
            "SAFT-gamma-Mie groups from SMILES need RDKit: pip install 'pvttool[groups]' "
            "(or set Component.groups['SAFT-gamma-Mie'])"
        ) from e

    tbl = _resolve_table(table)
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("saft_gamma_mie_groups: smiles must be a non-empty string")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"saft_gamma_mie_groups: invalid SMILES {smiles!r}")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy == 0:
        raise ValueError(f"saft_gamma_mie_groups: SMILES {smiles!r} has no heavy atoms")

    covered: set[int] = set()
    counts: dict[str, int] = {}
    for gid, pat in _compiled_for_table(Chem, tbl):
        matches = mol.GetSubstructMatches(pat, uniquify=True)
        n_gid = 0
        for match in matches:
            if any(idx in covered for idx in match):
                continue
            covered.update(match)
            n_gid += 1
        if n_gid:
            counts[gid] = n_gid

    if len(covered) != n_heavy:
        uncovered = sorted(
            f"{atom.GetSymbol()}(idx={atom.GetIdx()})"
            for atom in mol.GetAtoms()
            if atom.GetIdx() not in covered
        )
        raise ValueError(
            f"saft_gamma_mie_groups: {smiles!r} is not covered by the {len(tbl.groups)} {tbl.variant} "
            f"groups; uncovered atoms: {', '.join(uncovered)}"
        )

    if all(tbl.groups[gid].molarweight > 0.0 for gid in counts):
        pt = Chem.GetPeriodicTable()
        mass = sum(pt.GetAtomicWeight(a.GetAtomicNum()) + a.GetTotalNumHs() * pt.GetAtomicWeight(1)
                   for a in mol.GetAtoms())
        mass_groups = sum(n * tbl.groups[gid].molarweight for gid, n in counts.items())
        if abs(mass_groups - mass) > 0.2:
            raise ValueError(
                f"saft_gamma_mie_groups: the groups of {smiles!r}, {counts}, have a mass of "
                f"{mass_groups:.2f} g/mol, but the molecule {mass:.2f} g/mol"
            )
    return counts


def _as_groups(
    groups_or_smiles: Mapping[str, int | float] | str,
    table: SAFTGammaMieParameters | None = None,
) -> dict[str, int]:
    tbl = _resolve_table(table)
    if isinstance(groups_or_smiles, str):
        raw: Mapping[str, int | float] = saft_gamma_mie_groups(groups_or_smiles, table=tbl)
    elif isinstance(groups_or_smiles, Mapping):
        raw = groups_or_smiles
    else:
        raise TypeError(f"expected dict or SMILES str, got {type(groups_or_smiles).__name__}")
    if not raw:
        raise ValueError("SAFT-gamma-Mie group dictionary must not be empty")
    out: dict[str, int] = {}
    for gid, cnt in raw.items():
        if gid not in tbl.groups:
            raise ValueError(f"unknown SAFT-gamma-Mie group {gid!r}")
        c = int(cnt)
        if c != cnt or c <= 0:
            raise ValueError(f"SAFT-gamma-Mie group count for {gid!r} must be a positive integer, got {cnt!r}")
        out[gid] = c
    return out


@functools.lru_cache(maxsize=1024)
def _smiles_sgm_groups(smiles: str) -> dict[str, int] | None:
    try:
        return saft_gamma_mie_groups(smiles)
    except ValueError:
        return None


def _component_sgm_groups(comp, table: SAFTGammaMieParameters | None = None) -> dict[str, int] | None:
    ug = getattr(comp, "groups", None) or {}
    groups = None
    if table is not None and table is not saft_gamma_mie_parameters():
        groups = ug.get(table.variant)
    if not groups:
        groups = ug.get("SAFT-gamma-Mie")
    if not groups:
        smi = getattr(comp, "smiles", "") or ""
        if smi:
            if table is None or table is saft_gamma_mie_parameters():
                groups = _smiles_sgm_groups(smi)
            else:
                try:
                    groups = saft_gamma_mie_groups(smi, table=table)
                except ValueError:
                    groups = None
    return {str(k): int(v) for k, v in groups.items()} if groups else None


def saft_gamma_mie_component(
    groups_or_smiles: Mapping[str, int | float] | str,
    name: str | None = None,
    *,
    MW: float | None = None,
    Tm: float = math.nan,
    dH_fus: float = math.nan,
    table: SAFTGammaMieParameters | None = None,
):
    """Create a critical-constant-free :class:`~pvttool.Component` from SAFT-gamma-Mie groups or SMILES."""
    from pvttool.classes.component import Component

    tbl = _resolve_table(table)
    is_smi = isinstance(groups_or_smiles, str)
    groups = _as_groups(groups_or_smiles, table=tbl)
    if MW is None:
        mw_kg = sum(n * tbl.groups[g].molarweight for g, n in groups.items()) * 1e-3
    else:
        mw_kg = float(MW)

    comp_name = name or (groups_or_smiles.strip() if is_smi else "+".join(
        f"{g}({v})" for g, v in groups.items()
    ))
    comp = Component.from_critical(
        comp_name,
        math.nan,
        math.nan,
        math.nan,
        MW=mw_kg,
        smiles=(groups_or_smiles.strip() if is_smi else ""),
        Tm=Tm,
        dH_fus=dH_fus,
        groups={tbl.variant: dict(groups)},
    )
    return comp
