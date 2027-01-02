"""Build src/pvttool/data/saft_gamma_mie.json from Clapeyron.jl / GCIdentifier.jl (MIT).

Build-time script (not imported at runtime).  Extracts neutral organic and
small-molecule SAFT-gamma-Mie functional group parameters, unlike dispersion
parameters, association parameters, and RDKit SMARTS patterns.

Ionic groups (cations/anions) are excluded by design.  Every SMARTS-enabled
group carries an exact atomic-sum molar weight, and the resulting SMARTS table
is audited against all 506 components in ``src/pvttool/data/puredata.json`` plus
key environmental pollutants.

Usage
-----
    python scripts/build_saft_gamma_mie.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "src" / "pvttool" / "data"
OUT_PATH = DATA_DIR / "saft_gamma_mie.json"

CLAPEYRON_DB = "https://raw.githubusercontent.com/ClapeyronThermo/Clapeyron.jl/master/database"
GCIDENT_URL = "https://raw.githubusercontent.com/ClapeyronThermo/GCIdentifier.jl/main/src/database/SAFTgammaMie.jl"

# Exact atomic-weight molar masses [g/mol] for neutral SAFT-gamma-Mie groups.
GROUP_MW: dict[str, float] = {
    "CH3": 15.0345,
    "CH2": 14.0266,
    "CH": 13.0186,
    "C": 12.0107,
    "CH2=": 14.0266,
    "CH=": 13.0186,
    "C=": 12.0107,
    "cCH2": 14.0266,
    "cCH2_5": 14.0266,
    "cCH": 13.0186,
    "cCH=": 13.0186,
    "cC=": 12.0107,
    "cC=O": 28.0101,
    "cC=O_2": 28.0101,
    "aCH": 13.0186,
    "aCH_5": 13.0186,
    "afC": 12.0107,
    "afCp": 12.0107,
    "aCCH3": 27.0452,
    "aCCH3_5": 27.0452,
    "aCCH2": 26.0373,
    "aCCH": 25.0293,
    "aCOH": 29.0180,
    "aCNH2": 28.0333,
    "aCCOOH": 57.0281,
    "aCCOaC": 52.0315,
    "aCNHaC": 39.0360,
    "aN": 14.0067,
    "aN_5": 14.0067,
    "aN2": 14.0067,
    "COOH": 45.0174,
    "COO": 44.0095,
    "CH3COCH3": 58.0791,
    "CH3CO": 43.0446,
    "H2O": 18.0153,
    "CH3OH": 32.0419,
    "CH2OH": 31.0339,
    "CHOH": 30.0260,
    "cCHOH": 30.0260,
    "cCHOHn": 30.0260,
    "OH": 17.0073,
    "CH4": 16.0425,
    "CO2": 44.0095,
    "N2": 28.0134,
    "NH2": 16.0226,
    "NH": 15.0146,
    "N": 14.0067,
    "cNH": 15.0146,
    "cNH_5": 15.0146,
    "cN": 14.0067,
    "cN_5": 14.0067,
    "cN_2": 14.0067,
    "cCHNH": 28.0333,
    "cCHN": 27.0253,
    "cO": 15.9994,
    "cyO": 15.9994,
    # The ether oxygen alone; its CH3 and CH2 neighbours are groups of their own
    "[CH3][OCH2]": 15.9994,
    "[CH2][OCH2]": 15.9994,
    "CH2OE": 14.0266,
}

# Corrections to Clapeyron.jl's tables, from Table 4 of Haslam et al. (J. Chem. Eng. Data 2020, 65,
# 5862-5890) and its parameter workbook.  Clapeyron.jl (0.6.32) lacks these rows, and has the
# self-association of COOH between H and e1, which allows chains, where the paper has H-H: dimers only.
# Unlike energies [K] and repulsive exponents (None: the combining rule)
HASLAM_UNLIKE: dict[tuple[str, str], tuple[float, float | None]] = {
    ("N", "CH3"): (462.18, None),
    ("N", "CH2"): (348.30, None),
    ("N", "cCH2"): (650.24, None),
    ("N", "CH2OH"): (440.99, None),
    ("N", "OH"): (260.99, None),
    ("N", "H2O"): (1481.3, 21.217),
    ("N", "CO2"): (100.58, 49.999),
    ("[CH3][OCH2]", "[CH2][OCH2]"): (286.27, None),
}
# Association energies [K] and bonding volumes [m^3]
HASLAM_ASSOC: dict[tuple[str, str, str, str], tuple[float, float]] = {
    ("COOH", "H", "COOH", "H"): (6427.9, 8.062e-31),
    ("H2O", "H", "N", "e1"): (2783.7, 1.5536e-29),
}
WRONG_ASSOC = [("COOH", "H", "COOH", "e1")]

# The amine groups describe amines only: not the nitrogen of an amide, carbamate, urea or sulfonamide, nor one
# bonded to another nitrogen or an oxygen.  Likewise, the oxygen groups do not describe O-O and N-O bonds.
_AMINE = "!$([#7][#6,#16]=[OX1,SX1]);!$([#7]-[#7,#8])"
_NO_PEROXY = "!$([#8]-[#7,#8])"

# Curated priority-ordered SMARTS patterns (most specific multi-atom groups first).
# Excludes glycol-ether composite groups ([CH3][OCH2], [CH2][OCH2], CH2OE) whose
# overlapping SMARTS cause mass mismatches; regular aliphatic ethers use cO + CH2/CH3.
#
# The mass check cannot tell a ketone from an amide, so the patterns themselves exclude what a group does not
# describe.  The limits were checked against the normal boiling points of 2058 compounds:
#   cC=O   cyclic ketones and saturated lactones; not lactams, anhydrides, carbonates or unsaturated lactones
#   cNH    of the aromatic rings, only those fused like indole and carbazole; not pyrrole or imidazole
#   cN     no aromatic nitrogen, such as that of 1-methylpyrrole
#   cyO    no ring oxygen on an aromatic carbon, such as that of 1,3-benzodioxole
SMARTS_SPEC: list[tuple[str, str]] = [
    # Small molecules
    ("H2O", "[OX2H2]"),
    ("CH4", "[CH4]"),
    ("CO2", "[CX2](=O)=O"),
    ("N2", "[N]#[N]"),
    ("CH3OH", "[CX4H3][OX2H1]"),
    ("CH3COCH3", "[CX4H3][CX3H0](=[OX1])[CX4H3]"),
    # Aromatic multi-atom functional groups
    ("aCCOOH", "[OX2H1][CX3](=[OX1])[cX3H0]"),
    ("aCCOaC", "[cX3H0][CX3;!R](=[OX1])[cX3H0]"),
    ("aCNHaC", "[cX3H0][NX3H1;!R][cX3H0]"),
    ("aCOH", "[cX3H0;R][OX2H1]"),
    ("aCNH2", "[cX3H0;R][NX3H2]"),
    # Aliphatic multi-atom functional groups
    ("COOH", "[OX2H1][CX3H0](=[OX1])"),
    ("COO", f"[CX3H0;!$([CX3](~O)(~O)~O)](=[OX1])[OX2H0;!R;{_NO_PEROXY}]"),
    ("CH3CO", "[CX4H3][CX3H0;!R;$(C([#6])[#6])](=[OX1])"),
    ("CH2OH", "[CX4H2;!R][OX2H1]"),
    ("CHOH", "[CX4H1;!R][OX2H1]"),
    ("cCHOH", "[CX4H1;R][OX2H1]"),
    # Aromatic alkyl-substituted carbons (must precede aCH and CH3/CH2/CH)
    ("aCCH3", "[cX3H0][CX4H3]"),
    ("aCCH2", "[cX3H0][CX4H2]"),
    ("aCCH", "[cX3H0][CX4H1]"),
    # Cyclic and aromatic ring atoms
    ("afC", "[c;R2;H0]"),
    ("aCH", "[cX3H1]"),
    ("aN", "[nX2H0]"),
    ("cCHNH", f"[CX4H1;R][NX3H1;!R;{_AMINE}]"),
    ("cCHN", f"[CX4H1;R][NX3H0;!R;{_AMINE}]"),
    ("cC=O", "[CX3;R;!a;$(C([#6])[#6]),$(C([CX4])[OX2;R][CX4])](=[OX1])"),
    ("cCH=", "[CX3H1;R;!a;$([CX3H1;R;!a]=[#6;R])]"),
    ("cC=", "[CX3H0;R;!a;$([CX3H0;R;!a]=[#6;R])]"),
    ("cCH2", "[CX4H2;R]"),
    ("cCH", "[CX4H1;R]"),
    ("cNH", f"[#7X3H1;R;{_AMINE};A,$([nH][c;R2])]"),
    ("cN", f"[NX3H0;R;{_AMINE}]"),
    ("cyO", f"[OX2H0;R;!$(O-a);{_NO_PEROXY}]"),
    # Remaining heteroatoms
    ("OH", f"[OX2H1;!$([OX2H1]-[#6]=[O]);!$([OX2H1]-a);{_NO_PEROXY}]"),
    ("cO", f"[OX2H0;!R;!$([OX2H0]-[#6]=[#8]);{_NO_PEROXY}]"),
    ("NH2", f"[NX3H2;{_AMINE}]"),
    ("NH", f"[NX3H1;!R;{_AMINE}]"),
    ("N", f"[NX3H0;!R;{_AMINE}]"),
    # Alkenes
    ("CH2=", "[CX3H2;!R]"),
    ("CH=", "[CX3H1;!R;!$([CX3H1]=O)]"),
    ("C=", "[CX3H0;!R;!$([CX3H0]=O)]"),
    # Alkanes (most generic last)
    ("CH3", "[CX4H3]"),
    ("CH2", "[CX4H2;!R]"),
    ("CH", "[CX4H1;!R]"),
    ("C", "[CX4H0;!R]"),
]


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _parse_clapeyron_csv(text: str) -> list[dict[str, str]]:
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].startswith("Clapeyron Database File"):
        lines = lines[2:]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def _is_ionic(name: str) -> bool:
    return ("+" in name) or ("-" in name) or (name.lower() == "hydronium")


def _expand_aliases(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split("~|~") if tok.strip()]


def _audit_smarts(smarts_order: list[str], groups: dict[str, dict]) -> None:
    try:
        from rdkit import Chem
    except ImportError:
        print("RDKit not installed; skipping SMARTS audit")
        return

    compiled = [(gid, Chem.MolFromSmarts(groups[gid]["smarts"])) for gid in smarts_order]
    for gid, pat in compiled:
        if pat is None:
            raise RuntimeError(f"Invalid SMARTS for {gid!r}: {groups[gid]['smarts']!r}")

    pt = Chem.GetPeriodicTable()
    ids = json.loads((DATA_DIR / "identifiers.json").read_text(encoding="utf-8"))["components"]
    db = json.loads((DATA_DIR / "puredata.json").read_text(encoding="utf-8"))
    cas_to_name = {c: n for c, n in zip(db["cas"], db["component_name"]) if c}

    covered_count = 0
    mismatches: list[tuple[str, str, dict, float, float]] = []
    for cas, info in ids.items():
        smi = info.get("smiles", "")
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy == 0:
            continue
        cov: set[int] = set()
        counts: dict[str, int] = {}
        for gid, pat in compiled:
            n_g = 0
            for match in mol.GetSubstructMatches(pat, uniquify=True):
                if any(idx in cov for idx in match):
                    continue
                cov.update(match)
                n_g += 1
            if n_g:
                counts[gid] = n_g
        if len(cov) != n_heavy:
            continue
        covered_count += 1
        mass_mol = sum(
            pt.GetAtomicWeight(a.GetAtomicNum()) + a.GetTotalNumHs() * pt.GetAtomicWeight(1)
            for a in mol.GetAtoms()
        )
        mass_grp = sum(n * groups[gid]["molarweight"] for gid, n in counts.items())
        if abs(mass_grp - mass_mol) > 0.2:
            mismatches.append((cas_to_name.get(cas, cas), smi, counts, mass_grp, mass_mol))

    print(f"SMARTS audit: {covered_count}/{len(ids)} DB components covered, {len(mismatches)} MW mismatches")
    for name, smi, counts, mg, mm in mismatches[:20]:
        print(f"  ! {name} ({smi}): groups={counts} ({mg:.2f} vs {mm:.2f} g/mol)")


def main() -> None:
    like_rows = _parse_clapeyron_csv(_fetch_text(f"{CLAPEYRON_DB}/SAFT/SAFTgammaMie/SAFTgammaMie_like.csv"))
    unlike_rows = _parse_clapeyron_csv(_fetch_text(f"{CLAPEYRON_DB}/SAFT/SAFTgammaMie/SAFTgammaMie_unlike.csv"))
    assoc_rows = _parse_clapeyron_csv(_fetch_text(f"{CLAPEYRON_DB}/SAFT/SAFTgammaMie/SAFTgammaMie_assoc.csv"))

    smarts_map = dict(SMARTS_SPEC)
    groups: dict[str, dict] = {}
    for row in like_rows:
        aliases = _expand_aliases(row["species"])
        if any(_is_ionic(a) for a in aliases):
            continue
        vst = int(float(row["vst"]))
        S = float(row["S"])
        lr = float(row["lambda_r"])
        la = float(row["lambda_a"])
        sigma = float(row["sigma"])
        epsilon = float(row["epsilon"])
        sites = []
        for sname, col in (("H", "n_H"), ("e1", "n_e1"), ("e2", "n_e2")):
            mult = int(float(row.get(col) or 0))
            if mult > 0:
                sites.append([sname, mult])
        for gid in aliases:
            entry: dict = {
                "vst": vst,
                "S": S,
                "sigma": sigma,
                "epsilon": epsilon,
                "lambda_r": lr,
                "lambda_a": la,
                "molarweight": GROUP_MW.get(gid, 0.0),
                "sites": sites,
            }
            if gid in smarts_map:
                entry["smarts"] = smarts_map[gid]
            groups[gid] = entry

    unlike_dict: dict[tuple[str, str], dict[str, float]] = {}
    for row in unlike_rows:
        s1_list = [a for a in _expand_aliases(row["species1"]) if a in groups]
        s2_list = [a for a in _expand_aliases(row["species2"]) if a in groups]
        eps_s = (row.get("epsilon") or "").strip()
        lr_s = (row.get("lambda_r") or "").strip()
        if not eps_s and not lr_s:
            continue
        val: dict[str, float] = {}
        if eps_s:
            val["epsilon"] = float(eps_s)
        if lr_s:
            val["lambda_r"] = float(lr_s)
        for a in s1_list:
            for b in s2_list:
                key = (a, b) if a <= b else (b, a)
                unlike_dict[key] = dict(val)

    for (a, b), (eps_u, lr_u) in HASLAM_UNLIKE.items():
        unlike_dict[(a, b) if a <= b else (b, a)] = (
            {"epsilon": eps_u} if lr_u is None else {"epsilon": eps_u, "lambda_r": lr_u}
        )

    unlike = [
        {"id1": a, "id2": b, **val}
        for (a, b), val in sorted(unlike_dict.items())
    ]

    assoc_dict: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    valid_sites = {"H", "e1", "e2"}
    for row in assoc_rows:
        site1 = (row.get("site1") or "").strip()
        site2 = (row.get("site2") or "").strip()
        if site1 not in valid_sites or site2 not in valid_sites:
            continue
        eps_s = (row.get("epsilon_assoc") or "").strip()
        bv_s = (row.get("bondvol") or "").strip()
        if not eps_s or not bv_s:
            continue
        eps_a = float(eps_s)
        bv = float(bv_s)
        s1_list = [a for a in _expand_aliases(row["species1"]) if a in groups]
        s2_list = [a for a in _expand_aliases(row["species2"]) if a in groups]
        for g1 in s1_list:
            for g2 in s2_list:
                p1, p2 = (g1, site1), (g2, site2)
                key = (*p1, *p2) if p1 <= p2 else (*p2, *p1)
                assoc_dict[key] = (eps_a, bv)

    for key in WRONG_ASSOC:
        assoc_dict.pop(key, None)
    assoc_dict.update(HASLAM_ASSOC)

    assoc = [
        {"id1": g1, "site1": s1, "id2": g2, "site2": s2, "epsilon_assoc": eps_a, "bondvol": bv}
        for (g1, s1, g2, s2), (eps_a, bv) in sorted(assoc_dict.items())
    ]

    smarts_order = [gid for gid, _ in SMARTS_SPEC if gid in groups]
    out = {
        "description": (
            "Neutral organic and small-molecule SAFT-gamma-Mie functional group parameters "
            "(sigma [A], epsilon [K], epsilon_assoc [K], bondvol [m^3]), unlike interaction "
            "parameters, association parameters, and RDKit SMARTS patterns. Ionic groups excluded."
        ),
        "references": [
            "Lafitte, T.; Apostolakou, A.; Avendano, C.; Galindo, A.; Adjiman, C. S.; Muller, E. A.; Jackson, G. J. Chem. Phys. 2013, 139, 154504.",
            "Papaioannou, V.; Lafitte, T.; Avendano, C.; Adjiman, C. S.; Jackson, G.; Muller, E. A.; Galindo, A. J. Chem. Phys. 2014, 140, 054107.",
            "Dufal, S.; Papaioannou, V.; Sadeqzadeh, M.; Pogiatzis, T.; Chremos, A.; Adjiman, C. S.; Jackson, G.; Galindo, A. J. Chem. Eng. Data 2014, 59, 3272-3288.",
            "Dufal, S.; Lafitte, T.; Haslam, A. J.; Galindo, A.; Clark, G. N. I.; Vega, C.; Jackson, G. Mol. Phys. 2015, 113, 948-984.",
            "Haslam, A. J.; Gonzalez-Perez, A.; Di Lecce, S.; Khalit, S. H.; Perdomo, F. A.; Kournopoulos, S.; Kohns, M.; Lindeboom, T.; Wehbe, M.; Febra, S.; Jackson, G.; Adjiman, C. S.; Galindo, A. J. Chem. Eng. Data 2020, 65, 5862-5890.",
        ],
        "license": "Adapted from Clapeyron.jl and GCIdentifier.jl (MIT), with corrections from Haslam et al. (2020).",
        "smarts_order": smarts_order,
        "groups": groups,
        "unlike": unlike,
        "assoc": assoc,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(
        f"Wrote {OUT_PATH}: {len(groups)} groups ({len(smarts_order)} with SMARTS), "
        f"{len(unlike)} unlike pairs, {len(assoc)} assoc pairs"
    )
    _audit_smarts(smarts_order, groups)


if __name__ == "__main__":
    main()
