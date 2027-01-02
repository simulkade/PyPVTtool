"""Write the data that make the models work from a component's name.

Three files in ``src/pvttool/data``, all keyed by CAS number:

* ``identifiers.json``: SMILES, other names and group assignments (UNIFAC, UNIFAC-LLE, Dortmund, PSRK and
  E-PPR78) of the components of ``puredata.json``;
* ``interactions.json``: fitted binary parameters of Peng-Robinson, NRTL and UNIQUAC, from ChemSep;
* ``ppr78.json``: the group interactions of E-PPR78.

It needs the ``data`` and ``groups`` extras.  Run it again after adding components:

    python scripts/build_identifiers.py

Sources: SMILES and names from the ``chemicals`` package (PubChem).  UNIFAC, Dortmund and PSRK groups from
DDBST's published assignments (shipped with ``thermo``), else from :func:`pvttool.groups.unifac_groups`.
UNIFAC-LLE groups from the latter.  E-PPR78 groups by ``thermo``'s fragmentation, and its parameters as
``thermo`` ships them.  ``thermo`` fills the group pairs that have no published parameters with zeros; they
are left out here, so that a mixture that needs one is an error.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path(__file__).parent.parent / "src" / "pvttool" / "data"

#: Groups that neither source gives: gases/halocarbons whose SMILES ugropy cannot read.
BY_HAND = {
    "74-82-8": {"VTPR": {307: 1}},          # methane
    "74-85-1": {"VTPR": {250: 1}},          # ethylene
    "463-49-0": {"VTPR": {97: 1}},          # allene
    "7664-41-7": {"VTPR": {300: 1}},        # ammonia
    "630-08-0": {"VTPR": {301: 1}},         # carbon monoxide
    "1333-74-0": {"PSRK": {113: 1}, "VTPR": {302: 1}},  # hydrogen
    "7783-06-4": {"VTPR": {303: 1}},        # hydrogen sulfide
    "7727-37-9": {"VTPR": {304: 1}},        # nitrogen
    "7440-37-1": {"VTPR": {305: 1}},        # argon
    "124-38-9": {"VTPR": {306: 1}},         # carbon dioxide
    "7782-44-7": {"VTPR": {308: 1}},        # oxygen
    "7446-09-5": {"VTPR": {310: 1}},        # sulfur dioxide
    "10024-97-2": {"PSRK": {123: 1}, "VTPR": {312: 1}}, # nitrous oxide
    "7440-59-7": {"VTPR": {314: 1}},        # helium
    "7440-01-9": {"VTPR": {315: 1}},        # neon
    "7647-01-0": {"VTPR": {319: 1}},        # hydrogen chloride
    "75-10-5": {"VTPR": {140: 1}},          # difluoromethane
    "75-71-8": {"VTPR": {143: 1}},          # dichlorodifluoromethane
    "75-73-0": {"PSRK": {147: 1}, "VTPR": {146: 1}},    # tetrafluoromethane
}
#: E-PPR78 groups that the fragmentation does not find, because of how the SMILES is written.
PPR78_BY_HAND = {
    "7446-09-5": {"SO2": 1},
    "10024-97-2": {"N2O": 1},
}


def _names(meta) -> list[str]:
    """The first ten names of up to 40 characters, in lower case.  PubChem's lists go on with trade names,
    codes and some names of other substances (aluminium isopropoxide for 2-propanol)."""
    out = []
    for s in (meta.common_name, meta.iupac_name, *meta.synonyms):
        s = (s or "").strip().lower()
        if s and len(s) <= 40 and any(c.isalpha() for c in s) and not set(s) & set("[({") and s not in out:
            out.append(s)
    return out[:10]


def _ppr78_groups(cas, smiles):
    from rdkit import Chem
    from thermo.group_contribution.ppr78 import fragment_PPR78

    if cas in PPR78_BY_HAND:
        return PPR78_BY_HAND[cas]
    mol = Chem.MolFromSmiles(smiles)
    groups = fragment_PPR78([mol], version="extended")[0]
    # NO2/N2O4 is a group for those gases, not for the nitro group of an organic molecule
    if not groups or ("NO2N2O4" in groups and mol.GetNumAtoms() > 3 and "C" in smiles.upper()):
        return None
    return {k: int(v) for k, v in groups.items()}


def component(cas: str) -> tuple[str, dict]:
    """The record of one component."""
    from chemicals.identifiers import search_chemical
    from rdkit import RDLogger
    from thermo import unifac as ddbst

    from pvttool.activity.unifac import UnifacError, unifac_parameters
    from pvttool.groups import _dortmund_to_nist, unifac_groups

    RDLogger.DisableLog("rdApp.*")
    ddbst.load_group_assignments_DDBST()
    published = {"UNIFAC": ddbst.DDBST_UNIFAC_assignments,
                 "Dortmund": ddbst.DDBST_MODIFIED_UNIFAC_assignments,
                 "PSRK": ddbst.DDBST_PSRK_assignments}
    meta = search_chemical(cas)
    groups = {}
    for variant in ("UNIFAC", "UNIFAC-LLE", "Dortmund", "PSRK"):
        g = BY_HAND.get(cas, {}).get(variant) or published.get(variant, {}).get(meta.InChI_key)
        if not g:
            try:
                g = unifac_groups(meta.smiles, variant)
            except UnifacError:
                continue
        groups[variant] = {str(k): int(v) for k, v in sorted(g.items())}
    dort = groups.get("Dortmund")
    nist_map = _dortmund_to_nist()
    vtpr_sgs = unifac_parameters("VTPR").subgroups
    for variant in ("NIST", "VTPR"):
        g = BY_HAND.get(cas, {}).get(variant)
        if not g and dort:
            dort_int = {int(k): v for k, v in dort.items()}
            if variant == "NIST" and all(k in nist_map for k in dort_int):
                g = {nist_map[k]: v for k, v in dort_int.items()}
            elif variant == "VTPR" and all(k in vtpr_sgs for k in dort_int):
                g = dort_int
        if not g:
            try:
                g = unifac_groups(meta.smiles, variant)
            except UnifacError:
                continue
        groups[variant] = {str(k): int(v) for k, v in sorted(g.items())}
    g = _ppr78_groups(cas, meta.smiles)
    if g:
        groups["E-PPR78"] = g
    return cas, {"smiles": meta.smiles, "names": _names(meta), "groups": groups}


def identifiers() -> dict:
    db = json.loads((DATA / "puredata.json").read_text(encoding="utf-8"))
    cas = [c for c in db["cas"] if c]
    with ProcessPoolExecutor(max_workers=10) as pool:
        records = dict(pool.map(component, cas, chunksize=8))
    # A name that two components share, or that is another's own name or a formula, identifies neither
    own = {n.strip().lower(): c for n, c in zip(db["component_name"], db["cas"])}
    formulas = {f.strip().lower() for f in db["component_formula"]}
    count: dict[str, int] = {}
    for r in records.values():
        for n in r["names"]:
            count[n] = count.get(n, 0) + 1
    for c, r in records.items():
        r["names"] = [n for n in r["names"] if count[n] == 1 and n not in own and n not in formulas]
    return {"sources": ["chemicals (PubChem)", "DDBST group assignments (thermo)", "ugropy"],
            "components": records}


def interactions() -> dict:
    import thermo

    folder = Path(thermo.__file__).parent / "Interaction Parameters" / "ChemSep"

    def load(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))["data"]

    out = {"source": "ChemSep (H. Kooijman and R. Taylor; Artistic License 2.0), from the DECHEMA "
                     "Chemistry Data Series; converted by the thermo package",
           "form": {"PR": "kij", "NRTL": "[b_ij, b_ji, alpha], tau_ij = b_ij / T",
                    "UNIQUAC": "[b_ij, b_ji], tau_ij = exp(b_ij / T)"},
           "PR": {k: v["kij"] for k, v in sorted(load("pr").items())}, "NRTL": {}, "UNIQUAC": {}}
    for name in ("nrtl", "uniquac"):
        data = load(name)
        for key, v in sorted(data.items()):
            i, j = key.split()
            if f"{j} {i}" in out[name.upper()]:
                continue
            row = [v["bij"], data[f"{j} {i}"]["bij"]]
            out[name.upper()][key] = row + [v["alphaij"]] if name == "nrtl" else row
        for key, why in _implausible(name.upper(), out[name.upper()]).items():
            print(f"left out: {name.upper()} {key}: {why}")
            del out[name.upper()][key]
    return out


#: Rows that pass single-model checks but disagree badly with the other model and LLE data.
KNOWN_BAD_INTERACTIONS = {
    ("NRTL", "108-20-3 7732-18-5"): "disagrees with UNIQUAC and LLE data (gE/RT = 0.32 vs 0.87)",
}


def _implausible(model: str, rows: dict) -> dict[str, str]:
    """Rows that cannot be right, and why: an NRTL alpha outside 0.05 to 1 (ChemSep's methanol/DMF has 9.2, a
    shifted column), or an activity coefficient at infinite dilution outside 1e-3 to 1e5 at 350 K."""
    import numpy as np

    from pvttool import Component, nrtl, uniquac
    from pvttool.classes.bip import _bip

    out = {}
    for key, row in rows.items():
        if (model, key) in KNOWN_BAD_INTERACTIONS:
            out[key] = KNOWN_BAD_INTERACTIONS[(model, key)]
            continue
        if model == "NRTL" and not 0.05 <= row[2] <= 1.0:
            out[key] = f"alpha = {row[2]}"
            continue
        try:
            pair = [Component.from_database(c) for c in key.split()]
        except KeyError:
            continue
        bip, f = _bip(model, pair, {key: row})[0], {"NRTL": nrtl, "UNIQUAC": uniquac}[model]
        if model == "UNIQUAC" and not all(c.uniquac_r for c in pair):
            continue
        gamma = [f(350.0, np.array(x), pair, bip)[1][i] for i, x in enumerate(([0.0, 1.0], [1.0, 0.0]))]
        if not (min(gamma) > 1e-3 and max(gamma) < 1e5):
            out[key] = f"activity coefficients {gamma[0]:.2g} and {gamma[1]:.2g} at infinite dilution"
    return out


def ppr78() -> dict:
    from thermo.group_contribution import ppr78 as table

    groups = list(table.EPPR78_GROUPS)
    data = table.EPPR78_INTERACTIONS_BY_STR
    pairs = [[a, b, *data[a, b]] for i, a in enumerate(groups) for b in groups[i + 1:]
             if data[a, b] != (0.0, 0.0)]
    return {"source": "E-PPR78 (Jaubert, Privat and co-workers, 2004-2017), as compiled by thermo",
            "units": "A and B in MPa", "groups": groups, "interactions": pairs}


def write(name: str, data: dict, depth: int) -> None:
    """JSON with one line per record at ``depth``."""
    def text(d, level):
        if level == 0 or not isinstance(d, dict):
            return json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        return "{\n" + ",\n".join(f"{json.dumps(k, ensure_ascii=False)}: {text(v, level - 1)}"
                                  for k, v in d.items()) + "\n}"
    (DATA / name).write_text(text(data, depth) + "\n", encoding="utf-8")


def main() -> None:
    table = identifiers()
    write("identifiers.json", table, 2)
    write("interactions.json", interactions(), 2)
    write("ppr78.json", ppr78(), 1)
    records = table["components"].values()
    print(len(records), "components; with groups:",
          {v: sum(v in r["groups"] for r in records)
           for v in ("UNIFAC", "UNIFAC-LLE", "Dortmund", "NIST", "VTPR", "PSRK", "E-PPR78")})


if __name__ == "__main__":
    main()
