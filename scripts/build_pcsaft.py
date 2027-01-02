"""Build src/pvttool/data/gc_pcsaft.json and src/pvttool/data/pcsaft.json.

Build-time script (not imported at runtime).  Downloads the dual MIT/Apache-2.0
parameter files from FeOs (https://github.com/feos-org/feos) and matches pure
component CAS numbers against ``src/pvttool/data/puredata.json``.

Pure PC(P)-SAFT sources (later files override earlier ones so the classical
Gross 2001–2006 entries remain unchanged):
  1. ``esper2023.json`` (Esper et al. 2023, validated against puredata.json)
  2. ``gross2001.json`` (Gross & Sadowski 2001)
  3. ``gross2005_fit.json`` (Gross 2005)
  4. ``gross2006.json`` (Gross & Vrabec 2006)
  5. ``gross2002.json`` (Gross & Sadowski 2002)

GC-PC-SAFT uses ``rehner2023_homo.json`` (Rehner, Bauer & Gross 2023, adding
induced cross-association acceptor sites on carbonyl/ether/ester groups),
``sauer2014_smarts.json`` (with OCH3 fix excluding methanol),
``rehner2023_homo_binary.json``, plus ``H2O`` from Gross & Sadowski (2002).

Usage
-----
    python scripts/build_pcsaft.py
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BASE_URL = "https://raw.githubusercontent.com/feos-org/feos/main/parameters/pcsaft"
DATA_DIR = ROOT / "src" / "pvttool" / "data"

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
    "H2O",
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

# Water (Gross & Sadowski 2002) for GC-PC-SAFT.
H2O_GROUP = {
    "molarweight": 18.01528,
    "m": 1.0656,
    "sigma": 3.0007,
    "epsilon_k": 366.51,
    "mu": 0.0,
    "q": 0.0,
    "association_sites": [
        {
            "na": 1.0,
            "nb": 1.0,
            "nc": 0.0,
            "kappa_ab": 0.034868,
            "epsilon_k_ab": 2500.7,
        }
    ],
    "smarts": "[OX2H2]",
    "max": 1,
}

# Priority: later files overwrite earlier files when a CAS appears in multiple tables.
PURE_SOURCES = [
    ("esper2023.json", "Esper et al. (2023)"),
    ("gross2001.json", "Gross & Sadowski (2001)"),
    ("gross2005_fit.json", "Gross (2005)"),
    ("gross2006.json", "Gross & Vrabec (2006)"),
    ("gross2002.json", "Gross & Sadowski (2002)"),
]


def _fetch_json(filename: str):
    url = f"{BASE_URL}/{filename}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_scheme(sites: list[dict] | None) -> tuple[str | None, float, float, list[list[float]]]:
    if not sites:
        return None, 0.0, 0.0, []
    if len(sites) != 1:
        norm = [
            [
                float(s.get("na", 0.0)),
                float(s.get("nb", 0.0)),
                float(s.get("nc", 0.0)),
                float(s.get("epsilon_k_ab", 0.0)),
                float(s.get("kappa_ab", 0.0)),
            ]
            for s in sites
        ]
        return None, 0.0, 0.0, norm
    s = sites[0]
    na = float(s.get("na", 0.0))
    nb = float(s.get("nb", 0.0))
    nc = float(s.get("nc", 0.0))
    eps_ab = float(s.get("epsilon_k_ab", 0.0))
    kap_ab = float(s.get("kappa_ab", 0.0))
    if na == 1.0 and nb == 1.0 and nc == 0.0:
        return "2B", eps_ab, kap_ab, []
    if na == 2.0 and nb == 2.0 and nc == 0.0:
        return "4C", eps_ab, kap_ab, []
    if na == 1.0 and nb == 2.0 and nc == 0.0:
        return "3B", eps_ab, kap_ab, []
    if na == 0.0 and nb == 0.0 and nc == 1.0:
        return "1A", eps_ab, kap_ab, []
    if na == 0.0 and nb == 1.0 and nc == 0.0:
        return "1N", eps_ab, kap_ab, []
    if na == 0.0 and nb == 2.0 and nc == 0.0:
        return "2N", eps_ab, kap_ab, []
    if na == 1.0 and nb == 0.0 and nc == 0.0:
        return "1P", eps_ab, kap_ab, []
    return None, 0.0, 0.0, [[na, nb, nc, eps_ab, kap_ab]]


def build_gc_table() -> dict:
    homo = _fetch_json("rehner2023_homo.json")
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

    groups["H2O"] = H2O_GROUP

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
            "Homosegmented GC-PCP-SAFT functional group parameters (with Rehner 2023 induced "
            "association sites and Gross & Sadowski 2002 H2O), SMARTS patterns, and binary "
            "group interaction parameters k_ab."
        ),
        "references": [
            "Sauer, E.; Stavrou, M.; Gross, J. Ind. Eng. Chem. Res. 2014, 53, 14854-14864.",
            "Rehner, P.; Bauer, G.; Gross, J. Int. J. Thermophys. 2023, 44, 179.",
            "Gross, J.; Sadowski, G. Ind. Eng. Chem. Res. 2002, 41, 5510-5515 (H2O).",
        ],
        "license": "Adapted from FeOs parameter files (MIT/Apache-2.0).",
        "smarts_order": SMARTS_ORDER,
        "groups": groups,
        "binary": binary,
    }


def _validate_esper_entry(cas: str, row: dict, comp) -> tuple[bool, str]:
    from pvttool.eos.pcsaft.parameters import PCSAFTParameters
    from pvttool.eos.pcsaft.pure import _pure_isotherm, _pure_vp_from_params, _solve_roots_eta
    from pvttool.eos.pcsaft.parameters import _RHO_CONV

    raw_sites = row.get("sites") or ()
    sites = tuple(tuple(float(v) for v in s) for s in raw_sites)
    try:
        params = PCSAFTParameters(
            m=float(row["m"]),
            sigma=float(row["sigma"]),
            epsilon_k=float(row["epsilon_k"]),
            mu=float(row.get("mu", 0.0)),
            q=float(row.get("q", 0.0)),
            epsilon_k_ab=float(row.get("epsilon_k_ab", 0.0)),
            kappa_ab=float(row.get("kappa_ab", 0.0)),
            scheme=row.get("scheme"),
            sites=sites,
        )
    except ValueError as e:
        return False, f"invalid params: {e}"

    tc = float(comp.Tc)
    t_lo, t_hi = comp.psat_T_range
    if math.isfinite(tc) and math.isfinite(t_lo) and math.isfinite(t_hi):
        T = max(0.70 * tc, float(t_lo) + 10.0)
        if T < min(0.90 * tc, float(t_hi)):
            try:
                p_db = float(comp.vapor_pressure(T))
            except (ValueError, OverflowError):
                p_db = math.nan
            if math.isfinite(p_db) and p_db > 0.0:
                try:
                    p_eos = _pure_vp_from_params(params, T, tol=1e-8)
                except Exception as e:
                    return False, f"Psat failed at T={T:.1f} K: {e}"
                rel_err = abs(p_eos - p_db) / p_db
                if rel_err > 0.30:
                    return False, f"Psat err {rel_err * 100:.1f}% at T={T:.1f} K (eos={p_eos:.3g}, db={p_db:.3g})"
                # Check liquid density is finite & positive at saturation
                try:
                    iso = _pure_isotherm(params, T, "DQ35")
                    _, _, rho_l, _ = _solve_roots_eta(p_eos, iso)
                    v_l = _RHO_CONV / rho_l
                    if not (math.isfinite(v_l) and v_l > 0.0):
                        return False, f"invalid liquid volume {v_l}"
                except Exception as e:
                    return False, f"density failed at T={T:.1f} K: {e}"
    return True, ""


def build_pure_table() -> dict:
    from pvttool.classes.component import Component

    with open(DATA_DIR / "puredata.json", encoding="utf-8") as f:
        db = json.load(f)
    cas_to_name = {
        cas: name for cas, name in zip(db["cas"], db["component_name"]) if cas
    }

    constants: dict[str, dict] = {}
    rejected: list[tuple[str, str, str]] = []
    for filename, source in PURE_SOURCES:
        rows = _fetch_json(filename)
        for row in rows:
            ident = row.get("identifier", {})
            cas = ident.get("cas")
            if not cas or cas not in cas_to_name:
                continue
            scheme, eps_ab, kap_ab, sites = _infer_scheme(row.get("association_sites"))
            entry: dict = {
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
            if sites:
                entry["sites"] = sites

            if filename == "esper2023.json":
                comp = Component.from_database(cas)
                ok, reason = _validate_esper_entry(cas, entry, comp)
                if not ok:
                    rejected.append((cas, cas_to_name[cas], reason))
                    continue
            constants[cas] = entry

    if rejected:
        print(f"Rejected {len(rejected)} esper2023 entries:")
        for cas, name, reason in rejected:
            print(f"  - {cas} ({name}): {reason}")

    return {
        "description": (
            "Published PC(P)-SAFT pure-component parameters matched to puredata.json by CAS "
            "(sigma [A], epsilon_k [K], mu [D], q [D*A], epsilon_k_ab [K], kappa_ab [-]). "
            "Classical Gross (2001-2006) sets take priority over Esper et al. (2023)."
        ),
        "references": [
            "Gross, J.; Sadowski, G. Ind. Eng. Chem. Res. 2001, 40, 1244-1260.",
            "Gross, J.; Sadowski, G. Ind. Eng. Chem. Res. 2002, 41, 5510-5515.",
            "Gross, J. AIChE J. 2005, 51, 2556-2568.",
            "Gross, J.; Vrabec, J. AIChE J. 2006, 52, 1194-1204.",
            "Esper, T.; Bauer, G.; Rehner, P.; Bardow, A.; Gross, J. Ind. Eng. Chem. Res. 2023, 62, 15300-15310.",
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
