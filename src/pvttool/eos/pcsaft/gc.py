"""Homosegmented GC-PC-SAFT fragmentation, parameter extension, and combining rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import functools
import math
from typing import Any
import warnings

import numpy as np

from pvttool.classes.bip import BIP
from .parameters import GCPCSAFTParameters, PCSAFTParameters, gc_pcsaft_table


def _resolve_table(table: GCPCSAFTParameters | None) -> GCPCSAFTParameters:
    return gc_pcsaft_table() if table is None else table


def extend_gc_pcsaft(
    base: GCPCSAFTParameters | None = None,
    groups: Mapping[str, Mapping[str, Any]] | None = None,
    binary: Mapping[tuple[str, str], float] | None = None,
    smarts_order: Sequence[str] | None = None,
    *,
    variant: str | None = None,
) -> GCPCSAFTParameters:
    """Return a new :class:`GCPCSAFTParameters` extended with custom groups and/or ``k_ab``.

    Does not mutate ``base``.  Newly added groups that include a ``"smarts"`` pattern are
    prepended ahead of ``base.smarts_order`` unless an explicit ``smarts_order`` is passed.

    Parameters
    ----------
    base : GCPCSAFTParameters, optional
        Base parameter table (defaults to the built-in :func:`gc_pcsaft_table`).
    groups : mapping, optional
        ``{group_id: spec}`` where ``spec`` must provide finite ``m``, ``sigma``, and
        ``epsilon_k`` (note that individual groups such as ``>C<`` may have negative ``m`` or
        ``sigma``; positivity is enforced on the assembled molecule).  Optional keys:
        ``molarweight``, ``mu``, ``q``, ``association_sites``, ``smarts``, ``max``.
    binary : mapping, optional
        ``{(id1, id2): k_ij}`` overrides or new binary group interaction parameters.
    smarts_order : sequence of str, optional
        Explicit SMARTS matching priority order.
    variant : str, optional
        Name for the extended table (defaults to ``f"{base.variant} (extended)"``).
    """
    src = _resolve_table(base)
    new_groups = {gid: copy.deepcopy(spec) for gid, spec in src.groups.items()}
    added_smarts: list[str] = []
    removed_smarts: set[str] = set()

    if groups:
        for gid, spec in groups.items():
            if not isinstance(gid, str) or not gid:
                raise ValueError(f"extend_gc_pcsaft: group ID must be a non-empty string, got {gid!r}")
            if not isinstance(spec, Mapping):
                raise TypeError(f"extend_gc_pcsaft: group spec for {gid!r} must be a mapping")
            for req in ("m", "sigma", "epsilon_k"):
                if req not in spec:
                    raise ValueError(f"extend_gc_pcsaft: group {gid!r} is missing required field {req!r}")
                val = float(spec[req])
                if not math.isfinite(val):
                    raise ValueError(f"extend_gc_pcsaft: group {gid!r} field {req!r} must be finite, got {spec[req]!r}")
            norm_sites: list[dict[str, float]] = []
            for s in spec.get("association_sites", ()):
                norm_sites.append({
                    "na": float(s.get("na", 0.0)),
                    "nb": float(s.get("nb", 0.0)),
                    "nc": float(s.get("nc", 0.0)),
                    "epsilon_k_ab": float(s["epsilon_k_ab"]),
                    "kappa_ab": float(s["kappa_ab"]),
                })
            entry: dict[str, Any] = {
                "molarweight": float(spec.get("molarweight", 0.0)),
                "m": float(spec["m"]),
                "sigma": float(spec["sigma"]),
                "epsilon_k": float(spec["epsilon_k"]),
                "mu": float(spec.get("mu", 0.0)),
                "q": float(spec.get("q", 0.0)),
                "association_sites": norm_sites,
            }
            if "smarts" in spec and spec["smarts"] is not None:
                entry["smarts"] = str(spec["smarts"])
                if gid not in src.smarts_order:
                    added_smarts.append(gid)
            elif "smarts" in spec and spec["smarts"] is None:
                removed_smarts.add(gid)
            elif gid in src.groups and "smarts" in src.groups[gid]:
                entry["smarts"] = src.groups[gid]["smarts"]
            if "max" in spec and spec["max"] is not None:
                entry["max"] = int(spec["max"])
            elif "max" not in spec and gid in src.groups and "max" in src.groups[gid]:
                entry["max"] = src.groups[gid]["max"]
            new_groups[gid] = entry

    new_binary = dict(src.binary)
    if binary:
        for (a, b), val in binary.items():
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"extend_gc_pcsaft: binary k_ij for ({a!r}, {b!r}) must be finite, got {val!r}")
            key = (a, b) if a <= b else (b, a)
            new_binary[key] = fval

    if smarts_order is not None:
        order: list[str] = []
        for gid in smarts_order:
            if gid not in new_groups:
                raise ValueError(f"extend_gc_pcsaft: smarts_order references unknown group {gid!r}")
            if not new_groups[gid].get("smarts"):
                raise ValueError(f"extend_gc_pcsaft: group {gid!r} in smarts_order has no SMARTS pattern")
            order.append(gid)
        new_order = tuple(order)
    else:
        kept_base = [gid for gid in src.smarts_order if gid not in removed_smarts and new_groups[gid].get("smarts")]
        new_order = tuple(added_smarts + kept_base)

    return GCPCSAFTParameters(
        variant=variant or f"{src.variant} (extended)",
        groups=new_groups,
        binary=new_binary,
        smarts_order=new_order,
        references=src.references,
    )


@functools.lru_cache(maxsize=64)
def _compile_smarts_entries(
    chem_mod,
    entries: tuple[tuple[str, str, int | None], ...],
) -> list[tuple[str, Any, int | None]]:
    compiled = []
    for gid, smarts, max_count in entries:
        pat = chem_mod.MolFromSmarts(smarts)
        if pat is None:
            raise RuntimeError(f"Invalid SMARTS pattern for GC-PC-SAFT group {gid!r}: {smarts!r}")
        compiled.append((gid, pat, max_count))
    return compiled


@functools.lru_cache(maxsize=1)
def _compile_smarts_cached(chem_mod) -> list[tuple[str, Any, int | None]]:
    table = gc_pcsaft_table()
    entries = tuple((gid, table.groups[gid]["smarts"], table.groups[gid].get("max")) for gid in table.smarts_order)
    return _compile_smarts_entries(chem_mod, entries)


def _compiled_for_table(chem_mod, table: GCPCSAFTParameters) -> list[tuple[str, Any, int | None]]:
    if table is gc_pcsaft_table():
        return _compile_smarts_cached(chem_mod)
    entries = tuple((gid, table.groups[gid]["smarts"], table.groups[gid].get("max")) for gid in table.smarts_order)
    return _compile_smarts_entries(chem_mod, entries)


def gc_pcsaft_groups(
    smiles: str,
    *,
    table: GCPCSAFTParameters | None = None,
) -> dict[str, int]:
    """Fragment a SMILES string into homosegmented GC-PC-SAFT groups.

    Requires RDKit (``pip install 'pvttool[groups]'``), imported lazily here.

    Raises
    ------
    ImportError
        If RDKit is not installed.
    ValueError
        If ``smiles`` is invalid, empty, exceeds a group's ``max`` limit, contains
        atoms not covered by the parameter table's groups, or has another mass
        than the groups found.
    """
    try:
        from rdkit import Chem
    except ImportError as e:
        raise ImportError(
            "GC-PC-SAFT groups from SMILES need RDKit: pip install 'pvttool[groups]' "
            "(or set Component.groups['GC-PC-SAFT'])"
        ) from e

    tbl = _resolve_table(table)
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("gc_pcsaft_groups: smiles must be a non-empty string")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"gc_pcsaft_groups: invalid SMILES {smiles!r}")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy == 0:
        raise ValueError(f"gc_pcsaft_groups: SMILES {smiles!r} has no heavy atoms")

    covered: set[int] = set()
    counts: dict[str, int] = {}
    for gid, pat, max_count in _compiled_for_table(Chem, tbl):
        matches = mol.GetSubstructMatches(pat, uniquify=True)
        n_gid = 0
        for match in matches:
            if any(idx in covered for idx in match):
                continue
            covered.update(match)
            n_gid += 1
        if n_gid:
            if max_count is not None and n_gid > max_count:
                raise ValueError(
                    f"gc_pcsaft_groups: {smiles!r} matched {n_gid} copies of group "
                    f"{gid!r} (maximum allowed is {max_count})"
                )
            counts[gid] = n_gid

    if len(covered) != n_heavy:
        uncovered = sorted(
            f"{atom.GetSymbol()}(idx={atom.GetIdx()})"
            for atom in mol.GetAtoms()
            if atom.GetIdx() not in covered
        )
        raise ValueError(
            f"gc_pcsaft_groups: {smiles!r} is not covered by the {len(tbl.groups)} {tbl.variant} "
            f"groups; uncovered atoms: {', '.join(uncovered)}"
        )

    # Check group mass sum when every matched group supplies a positive molarweight.
    if all(tbl.groups[gid].get("molarweight", 0.0) > 0.0 for gid in counts):
        pt = Chem.GetPeriodicTable()
        mass = sum(pt.GetAtomicWeight(a.GetAtomicNum()) + a.GetTotalNumHs() * pt.GetAtomicWeight(1)
                   for a in mol.GetAtoms())
        mass_groups = sum(n * float(tbl.groups[gid]["molarweight"]) for gid, n in counts.items())
        if abs(mass_groups - mass) > 0.15:
            raise ValueError(
                f"gc_pcsaft_groups: the groups of {smiles!r}, {counts}, have a mass of "
                f"{mass_groups:.2f} g/mol, but the molecule {mass:.2f} g/mol"
            )
    return counts


def _as_groups(
    groups_or_smiles: dict[str, int | float] | str,
    table: GCPCSAFTParameters | None = None,
) -> dict[str, float]:
    tbl = _resolve_table(table)
    if isinstance(groups_or_smiles, str):
        raw = gc_pcsaft_groups(groups_or_smiles, table=tbl)
    elif isinstance(groups_or_smiles, dict):
        raw = groups_or_smiles
    else:
        raise TypeError(f"expected dict or SMILES str, got {type(groups_or_smiles).__name__}")
    if not raw:
        raise ValueError("GC-PC-SAFT group dictionary must not be empty")
    out: dict[str, float] = {}
    for gid, cnt in raw.items():
        if gid not in tbl.groups:
            raise ValueError(f"unknown GC-PC-SAFT group {gid!r}")
        c = float(cnt)
        if not (math.isfinite(c) and c > 0.0):
            raise ValueError(f"GC-PC-SAFT group count for {gid!r} must be positive and finite, got {cnt!r}")
        out[gid] = c
    return out


def gc_pcsaft_parameters(
    groups_or_smiles: dict[str, int | float] | str,
    *,
    table: GCPCSAFTParameters | None = None,
) -> PCSAFTParameters:
    """Compute homosegmented GC-PC-SAFT parameters from functional groups or SMILES.

    Uses the Sauer, Stavrou & Gross (2014) combining rules:
    ``m = sum n_g m_g``, ``m * sigma^3 = sum n_g m_g sigma_g^3``,
    ``m * eps_k = sum n_g m_g eps_k_g``, ``mu = sum n_g mu_g``, ``q = sum n_g q_g``.
    """
    tbl = _resolve_table(table)
    groups = _as_groups(groups_or_smiles, table=tbl)

    m = 0.0
    msigma3 = 0.0
    meps = 0.0
    mu = 0.0
    q = 0.0
    site_list: list[tuple[float, float, float, float, float]] = []

    for gid, n in groups.items():
        g = tbl.groups[gid]
        mg = float(g["m"])
        sig_g = float(g["sigma"])
        eps_g = float(g["epsilon_k"])
        m += n * mg
        msigma3 += n * mg * sig_g * sig_g * sig_g
        meps += n * mg * eps_g
        mu += n * float(g.get("mu", 0.0))
        q += n * float(g.get("q", 0.0))
        for s in g.get("association_sites", ()):
            site_list.append((
                n * float(s.get("na", 0.0)),
                n * float(s.get("nb", 0.0)),
                n * float(s.get("nc", 0.0)),
                float(s["epsilon_k_ab"]),
                float(s["kappa_ab"]),
            ))

    if not (math.isfinite(m) and m > 0.0):
        raise ValueError(f"gc_pcsaft_parameters: resulting segment number m={m!r} must be positive")
    if not (math.isfinite(msigma3) and msigma3 > 0.0):
        raise ValueError(
            f"gc_pcsaft_parameters: resulting m*sigma^3={msigma3!r} must be positive"
        )
    sigma = (msigma3 / m) ** (1.0 / 3.0)
    epsilon_k = meps / m
    if not (math.isfinite(epsilon_k) and epsilon_k > 0.0):
        raise ValueError(
            f"gc_pcsaft_parameters: resulting epsilon_k={epsilon_k!r} must be positive"
        )

    scheme: str | None = None
    eps_ab = 0.0
    kap_ab = 0.0
    sites: tuple[tuple[float, float, float, float, float], ...] = ()
    if len(site_list) == 1:
        na, nb, nc, eps_ab, kap_ab = site_list[0]
        if na == 1.0 and nb == 1.0 and nc == 0.0:
            scheme = "2B"
        elif na == 2.0 and nb == 2.0 and nc == 0.0:
            scheme = "4C"
        elif na == 1.0 and nb == 2.0 and nc == 0.0:
            scheme = "3B"
        elif na == 0.0 and nb == 0.0 and nc == 1.0:
            scheme = "1A"
        elif na == 0.0 and nb == 1.0 and nc == 0.0:
            scheme = "1N"
        elif na == 0.0 and nb == 2.0 and nc == 0.0:
            scheme = "2N"
        elif na == 1.0 and nb == 0.0 and nc == 0.0:
            scheme = "1P"
        else:
            sites = tuple(site_list)
    elif len(site_list) > 1:
        sites = tuple(site_list)

    return PCSAFTParameters(
        m=m,
        sigma=sigma,
        epsilon_k=epsilon_k,
        mu=mu,
        q=q,
        epsilon_k_ab=eps_ab,
        kappa_ab=kap_ab,
        scheme=scheme,
        sites=sites,
    )


def gc_pcsaft_kij(
    groups_i: dict[str, int | float] | str,
    groups_j: dict[str, int | float] | str,
    binary_overrides: dict[tuple[str, str], float] | None = None,
    *,
    table: GCPCSAFTParameters | None = None,
) -> float:
    """Compute homosegmented binary interaction parameter ``k_ij`` (Rehner et al. 2023)."""
    tbl = _resolve_table(table)
    gi = _as_groups(groups_i, table=tbl)
    gj = _as_groups(groups_j, table=tbl)
    bmap = tbl.binary
    if binary_overrides is not None:
        bmap = dict(bmap)
        for (a, b), val in binary_overrides.items():
            key = (a, b) if a <= b else (b, a)
            bmap[key] = float(val)

    num = 0.0
    den = 0.0
    for a, na in gi.items():
        for b, nb in gj.items():
            nab = na * nb
            key = (a, b) if a <= b else (b, a)
            num += nab * bmap.get(key, 0.0)
            den += nab
    return num / den if den > 0.0 else 0.0


@functools.lru_cache(maxsize=1024)
def _smiles_gc_groups(smiles: str) -> dict[str, int] | None:
    """:func:`gc_pcsaft_groups` with the built-in table, or ``None`` if uncovered."""
    try:
        return gc_pcsaft_groups(smiles)
    except ValueError:
        return None


def _smiles_gc_groups_table(smiles: str, table: GCPCSAFTParameters | None) -> dict[str, int] | None:
    if table is None or table is gc_pcsaft_table():
        return _smiles_gc_groups(smiles)
    try:
        return gc_pcsaft_groups(smiles, table=table)
    except ValueError:
        return None


def _component_gc_groups(comp, table: GCPCSAFTParameters | None = None) -> dict[str, float] | None:
    """Groups stored on ``comp``, else fragmented from its SMILES; ``None`` if uncovered.

    Raises ``ImportError`` if groups must come from SMILES and RDKit is not installed.
    """
    ug = getattr(comp, "groups", None) or {}
    groups = None
    if table is not None and table is not gc_pcsaft_table():
        groups = ug.get(table.variant)
    if not groups:
        groups = ug.get("GC-PC-SAFT")
    if not groups:
        smi = getattr(comp, "smiles", "") or ""
        groups = _smiles_gc_groups_table(smi, table) if smi else None
    return {k: float(v) for k, v in groups.items()} if groups else None


def _fill_gc_kij(
    components: list,
    k0: np.ndarray,
    k1: np.ndarray,
    table: GCPCSAFTParameters | None = None,
) -> None:
    """Set zero ``k0``/``k1`` pairs to group-contribution ``k_ij`` values in place."""
    tbl = _resolve_table(table)
    groups = [_component_gc_groups(c, table=table) for c in components]
    missing = set()
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            if k0[i, j] != 0.0 or k1[i, j] != 0.0:
                continue
            if groups[i] is None or groups[j] is None:
                missing.update(k for k in (i, j) if groups[k] is None)
                continue
            k0[i, j] = k0[j, i] = gc_pcsaft_kij(groups[i], groups[j], table=tbl)
    for k in sorted(missing):
        warnings.warn(
            f"GC-PC-SAFT: the groups do not cover {getattr(components[k], 'name', components[k])!r}; "
            "k_ij = 0 is used for its pairs without a value in the BIP",
            RuntimeWarning,
            stacklevel=3,
        )


def gc_pcsaft_bip(
    components: list,
    *,
    table: GCPCSAFTParameters | None = None,
) -> BIP:
    """Build a :class:`~pvttool.BIP` populated with GC-PC-SAFT ``k_ij`` values.

    Pairs involving a component that the groups do not cover stay 0, with a ``RuntimeWarning``.
    """
    bip = BIP(len(components))
    _fill_gc_kij(components, bip.eos_cons, bip.eos_tdep, table=table)
    return bip


def gc_pcsaft_component(
    groups_or_smiles: dict[str, int | float] | str,
    name: str | None = None,
    *,
    MW: float | None = None,
    Tm: float = math.nan,
    dH_fus: float = math.nan,
    table: GCPCSAFTParameters | None = None,
):
    """Create a critical-constant-free :class:`~pvttool.Component` from GC-PC-SAFT groups or SMILES."""
    from pvttool.classes.component import Component

    tbl = _resolve_table(table)
    is_smi = isinstance(groups_or_smiles, str)
    groups_f = _as_groups(groups_or_smiles, table=tbl)
    params = gc_pcsaft_parameters(groups_f, table=tbl)
    if MW is None:
        mw_kg = sum(n * float(tbl.groups[g].get("molarweight", 0.0)) for g, n in groups_f.items()) * 1e-3
    else:
        mw_kg = float(MW)

    groups_stored = {g: (int(n) if n.is_integer() else n) for g, n in groups_f.items()}
    comp_name = name or (groups_or_smiles.strip() if is_smi else "+".join(
        f"{g}({v})" for g, v in groups_stored.items()
    ))
    comp = Component.from_pcsaft(
        comp_name,
        params,
        MW=mw_kg,
        smiles=(groups_or_smiles.strip() if is_smi else ""),
        Tm=Tm,
        dH_fus=dH_fus,
    )
    comp.groups[tbl.variant] = groups_stored
    return comp
