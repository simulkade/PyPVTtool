"""Build src/pvttool/data/gc_pcsaft.json and src/pvttool/data/pcsaft.json.

Build-time script (not imported at runtime).  Downloads the dual MIT/Apache-2.0
parameter files from FeOs (https://github.com/feos-org/feos) and matches pure
component CAS numbers against ``src/pvttool/data/puredata.json``.

Usage
-----
    python scripts/build_pcsaft.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/feos-org/feos/main/parameters/pcsaft"
DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "pvttool" / "data"

SMARTS_ORDER = [
    "HCOO",
    "COO",
    "OCH3",
    "OCH2",
    "CH=O",
    ">C=O",
    "C≡CH",
    "OH",
    "NH2",
    "CH_arom",
    "C_arom",
    "CH2_pent",
    "CH_pent",
    "CH2_hex",
    "CH_hex",
    "=CH2",
    "=CH",
    "=C<",
    "CH3",
    "CH2",
    ">CH",
    ">C<",
]

# Corrections to FeOs's SMARTS: its OCH3 also matches methanol, which then loses its hydrogen bond.
SMARTS_FIXES = {
    "OCH3": ("[$([O][C]);!$([O][C]=O)][CH3]", "[$([OX2H0][C]);!$([O][C]=O)][CH3]"),
}

# Priority: later files overwrite earlier files when a CAS appears in multiple tables.
PURE_SOURCES = [
    ("gross2001.json", "Gross & Sadowski (2001)"),
    ("gross2005_fit.json", "Gross (2005)"),
    ("gross2006.json", "Gross & Vrabec (2006)"),
    ("gross2002.json", "Gross & Sadowski (2002)"),
]


def _fetch_json(filename: str):
    url = f"{BASE_URL}/{filename}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_scheme(sites: list[dict] | None) -> tuple[str | None, float, float]:
    if not sites:
        return None, 0.0, 0.0
    if len(sites) != 1:
        raise ValueError(f"Unexpected multi-entry pure association sites: {sites!r}")
    s = sites[0]
    na = float(s.get("na", 0.0))
    nb = float(s.get("nb", 0.0))
    nc = float(s.get("nc", 0.0))
    eps_ab = float(s["epsilon_k_ab"])
    kap_ab = float(s["kappa_ab"])
    if na == 1.0 and nb == 1.0 and nc == 0.0:
        return "2B", eps_ab, kap_ab
    if na == 2.0 and nb == 2.0 and nc == 0.0:
        return "4C", eps_ab, kap_ab
    if na == 2.0 and nb == 1.0 and nc == 0.0:
        return "3B", eps_ab, kap_ab
    if na == 0.0 and nb == 0.0 and nc == 1.0:
        return "1A", eps_ab, kap_ab
    if na == 0.0 and nb == 1.0 and nc == 0.0:
        return "1N", eps_ab, kap_ab
    if na == 0.0 and nb == 2.0 and nc == 0.0:
        return "2N", eps_ab, kap_ab
    if na == 1.0 and nb == 0.0 and nc == 0.0:
        return "1P", eps_ab, kap_ab
    raise ValueError(f"Unsupported pure association site multiplicity: {s!r}")


def build_gc_table() -> dict:
    homo = _fetch_json("sauer2014_homo.json")
    smarts_list = _fetch_json("sauer2014_smarts.json")
    binary_list = _fetch_json("rehner2023_homo_binary.json")

    smarts_map = {row["group"]: row for row in smarts_list}
    for gid, (old, new) in SMARTS_FIXES.items():
        if smarts_map[gid]["smarts"] != old:
            raise RuntimeError(f"FeOs changed the SMARTS of {gid!r}; check whether SMARTS_FIXES still applies")
        smarts_map[gid]["smarts"] = new
    groups: dict[str, dict] = {}
    for row in homo:
        gid = row["identifier"]
        srow = smarts_map[gid]
        entry: dict = {
            "molarweight": float(row["molarweight"]),
            "m": float(row["m"]),
            "sigma": float(row["sigma"]),
            "epsilon_k": float(row["epsilon_k"]),
            "mu": float(row.get("mu", 0.0)),
            "q": float(row.get("q", 0.0)),
            "association_sites": [
                {
                    "na": float(s.get("na", 0.0)),
                    "nb": float(s.get("nb", 0.0)),
                    "nc": float(s.get("nc", 0.0)),
                    "kappa_ab": float(s["kappa_ab"]),
                    "epsilon_k_ab": float(s["epsilon_k_ab"]),
                }
                for s in row.get("association_sites", [])
            ],
            "smarts": srow["smarts"],
        }
        if "max" in srow:
            entry["max"] = int(srow["max"])
        groups[gid] = entry

    missing_order = set(groups) ^ set(SMARTS_ORDER)
    if missing_order:
        raise RuntimeError(f"SMARTS_ORDER mismatch: {missing_order}")

    binary = [
        {"id1": row["id1"], "id2": row["id2"], "k_ij": float(row["k_ij"])}
        for row in binary_list
        if row.get("k_ij") is not None
    ]

    return {
        "description": (
            "Homosegmented GC-PCP-SAFT functional group parameters, SMARTS patterns, "
            "and binary group interaction parameters k_ab."
        ),
        "references": [
            "Sauer, E.; Stavrou, M.; Gross, J. Ind. Eng. Chem. Res. 2014, 53, 14854-14864.",
            "Rehner, P.; Bauer, G.; Gross, J. Int. J. Thermophys. 2023, 44, 179.",
        ],
        "license": "Adapted from FeOs parameter files (MIT/Apache-2.0).",
        "smarts_order": SMARTS_ORDER,
        "groups": groups,
        "binary": binary,
    }


def build_pure_table() -> dict:
    with open(DATA_DIR / "puredata.json", encoding="utf-8") as f:
        db = json.load(f)
    cas_to_name = {
        cas: name for cas, name in zip(db["cas"], db["component_name"]) if cas
    }

    constants: dict[str, dict] = {}
    for filename, source in PURE_SOURCES:
        rows = _fetch_json(filename)
        for row in rows:
            ident = row.get("identifier", {})
            cas = ident.get("cas")
            if not cas or cas not in cas_to_name:
                continue
            scheme, eps_ab, kap_ab = _infer_scheme(row.get("association_sites"))
            constants[cas] = {
                "name": cas_to_name[cas],
                "m": float(row["m"]),
                "sigma": float(row["sigma"]),
                "epsilon_k": float(row["epsilon_k"]),
                "mu": float(row.get("mu", 0.0)),
                "q": float(row.get("q", 0.0)),
                "epsilon_k_ab": eps_ab,
                "kappa_ab": kap_ab,
                "scheme": scheme,
                "source": source,
            }

    return {
        "description": (
            "Published PC(P)-SAFT pure-component parameters matched to puredata.json by CAS "
            "(sigma [A], epsilon_k [K], mu [D], q [D*A], epsilon_k_ab [K], kappa_ab [-])."
        ),
        "references": [
            "Gross, J.; Sadowski, G. Ind. Eng. Chem. Res. 2001, 40, 1244-1260.",
            "Gross, J.; Sadowski, G. Ind. Eng. Chem. Res. 2002, 41, 5510-5515.",
            "Gross, J. AIChE J. 2005, 51, 2556-2568.",
            "Gross, J.; Vrabec, J. AIChE J. 2006, 52, 1194-1204.",
        ],
        "license": "Adapted from FeOs parameter files (MIT/Apache-2.0).",
        "constants": dict(sorted(constants.items())),
    }


def main() -> None:
    gc_table = build_gc_table()
    gc_path = DATA_DIR / "gc_pcsaft.json"
    with open(gc_path, "w", encoding="utf-8") as f:
        json.dump(gc_table, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {gc_path}: {len(gc_table['groups'])} groups, {len(gc_table['binary'])} binary pairs")

    pure_table = build_pure_table()
    pure_path = DATA_DIR / "pcsaft.json"
    with open(pure_path, "w", encoding="utf-8") as f:
        json.dump(pure_table, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {pure_path}: {len(pure_table['constants'])} pure components")


if __name__ == "__main__":
    main()
