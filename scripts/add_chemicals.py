"""Extend src/pvttool/data/puredata.json with components from the `chemicals` package.

This is a build-time script (not imported at runtime — the toolbox has no runtime
dependency on `chemicals`).  It pulls pure-component critical properties and the
temperature-dependent correlations (vapor pressure, enthalpy of vaporization,
ideal-gas and liquid heat capacity) from `chemicals` and maps their coefficients
onto the equation forms already used by :class:`pvttool.Component`, so the JSON
schema is unchanged.

Critical properties are taken from the best available quality-ranked source
method (IUPAC, MATTHEWS, CRC, then PSRK, PD, YAWS, WEBBOOK, HEOS), skipping any
value that fails a physical-plausibility check; the chosen method per property is
recorded in the ``critical_source`` field.

Coefficient mapping (validated against components already in the database)
--------------------------------------------------------------------------
Critical/scalar : chemicals.Tc/Pc/Vc/Zc (ranked methods) + MW/acentric.omega  (MW g/mol -> kg/mol)
Vapor pressure  : Psat_data_Perrys2_8   (DIPPR 101) -> extended Antoine  [C1..C5]
Enthalpy of vap : phase_change_data_Perrys2_150 (DIPPR 106) -> Watson    [C1*1000, C2..C4]
Ideal-gas Cp    : Cp_data_Poling  Cp = R*(a0+a1*T+...) -> eq 2  [1000*R*a_i]
Liquid Cp       : Cp_data_Perry_Table_153_100 (DIPPR 100) -> eq 1        [A..E]

Only chemicals that have the *full* set of experimental correlations above are
added, matching the data quality of the existing database.  Chemicals already in
the database (matched by CAS) are skipped.

Usage
-----
    python scripts/add_chemicals.py           # add all fully-covered new chemicals
    python scripts/add_chemicals.py --dry-run # report what would be added, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

R = 8.314  # J/(mol*K) — must match Component's gas constant

# Critical-property source methods in descending order of data quality.
# High quality: IUPAC, MATTHEWS, CRC.  Acceptable: PSRK, PD, YAWS, WEBBOOK, HEOS.
# (Methods not applicable to a given property, e.g. PD for Vc, are skipped.)
CRIT_METHOD_ORDER = ("IUPAC", "MATTHEWS", "CRC", "PSRK", "PD", "YAWS", "WEBBOOK", "HEOS")


def best_critical(fn, cas, lo, hi):
    """Return (value, method) for the first quality-ranked method giving a
    physically plausible value, falling back to the package default."""
    for method in CRIT_METHOD_ORDER:
        try:
            val = fn(cas, method=method)
        except Exception:
            continue  # method not applicable to this property
        if val is not None and lo <= float(val) <= hi:
            return float(val), method
    val = fn(cas)  # package-default selection
    if val is not None and lo <= float(val) <= hi:
        return float(val), "DEFAULT"
    return None, None


def _real(x):
    """Coerce an informational range endpoint to a plain finite float (0.0 if not)."""
    x = getattr(x, "real", x)
    return float(x) if math.isfinite(x) else 0.0


def _import_chemicals():
    try:
        import chemicals  # noqa: F401
    except ImportError:
        sys.exit(
            "The `chemicals` package is required to run this build script.\n"
            "Install it with:  uv pip install chemicals"
        )
    import chemicals as C
    from chemicals import heat_capacity as HC
    from chemicals import phase_change as PC
    from chemicals import vapor_pressure as VP
    from chemicals.identifiers import CAS_from_any, pubchem_db

    return C, HC, PC, VP, CAS_from_any, pubchem_db


# ---------------------------------------------------------------------------
# Correlation evaluators (mirror pvttool.Component, for self-validation only)
# ---------------------------------------------------------------------------

def _psat(T, c):
    return math.exp(c[0] + c[1] / T + c[2] * math.log(T) + c[3] * T ** c[4])


def _dhvap(T, Tc, c):
    Tr = T / Tc
    return c[0] * (1.0 - Tr) ** (c[1] + c[2] * Tr + c[3] * Tr ** 2) / 1000.0


def _cp_ig(T, c):
    return (c[0] + c[1] * T + c[2] * T**2 + c[3] * T**3 + c[4] * T**4) / 1000.0


def _cp_liq(T, c):
    return (c[0] + c[1] * T + c[2] * T**2 + c[3] * T**3 + c[4] * T**4) / 1000.0


# ---------------------------------------------------------------------------

def build_entry(cas, C, HC, PC, VP, pubchem_db):
    """Build a single component record (dict of scalar/list fields) or raise KeyError."""
    psat = HC and getattr(VP, "Psat_data_Perrys2_8")
    hvap = getattr(PC, "phase_change_data_Perrys2_150")
    cpig = getattr(HC, "Cp_data_Poling")
    cpliq = getattr(HC, "Cp_data_Perry_Table_153_100")

    for tbl, label in [(psat, "Psat"), (hvap, "Hvap"), (cpig, "CpIg"), (cpliq, "CpL")]:
        if cas not in tbl.index:
            raise KeyError(f"{cas} missing {label}")

    # Critical properties: take the best quality-ranked, physically-plausible
    # source per property.  The plausibility bounds reject mis-scaled values
    # (e.g. `chemicals`' IUPAC Tc = 0.869 K for phenanthrene) so a lower-ranked
    # but correct source (PSRK/YAWS/WEBBOOK) is used instead.
    Tc, Tc_src = best_critical(C.Tc, cas, 50.0, 2000.0)
    Pc, Pc_src = best_critical(C.Pc, cas, 1e4, 2e8)
    Vc, Vc_src = best_critical(C.Vc, cas, 1e-5, 5e-3)
    Zc, Zc_src = best_critical(C.Zc, cas, 0.1, 0.5)
    omega = C.acentric.omega(cas)
    MW = C.MW(cas)
    if None in (Tc, Pc, Vc, Zc, omega, MW):
        raise KeyError(f"{cas}: missing/implausible critical property")
    if not (-0.5 <= float(omega) <= 2.0):
        raise ValueError(f"{cas}: implausible acentric factor {omega}")
    if not (1.0 <= float(MW) <= 2000.0):
        raise ValueError(f"{cas}: implausible MW {MW}")
    crit_sources = f"Tc:{Tc_src} Pc:{Pc_src} Vc:{Vc_src} Zc:{Zc_src}"

    meta = pubchem_db.search_CAS(cas)
    name = meta.common_name.strip().title()
    formula = meta.formula

    # --- vapor pressure: DIPPR 101 == extended Antoine (direct) ---
    p = psat.loc[cas]
    psat_coefs = [float(p.C1), float(p.C2), float(p.C3), float(p.C4), float(p.C5)]
    psat_T = [float(p.Tmin), float(p.Tmax)]
    psat_p = [_real(_psat(psat_T[0], psat_coefs)), _real(_psat(psat_T[1], psat_coefs))]

    # --- enthalpy of vaporization: DIPPR 106 == Watson (C1 -> J/kmol basis) ---
    h = hvap.loc[cas]
    dhv_coefs = [float(h.C1) * 1000.0, float(h.C2), float(h.C3), float(h.C4)]
    dhv_T = [float(h.Tmin), float(h.Tmax)]
    dhv_range = [_real(_dhvap(dhv_T[0], Tc, dhv_coefs)), 0.0]

    # --- ideal-gas Cp: Poling R*(a0+a1*T+...) -> equation 2 poly-in-T ---
    g = cpig.loc[cas]
    cpig_coefs = [1000.0 * R * float(v) for v in (g.a0, g.a1, g.a2, g.a3, g.a4)]
    cpig_T = [float(g.Tmin), float(g.Tmax)]
    cpig_range = [_real(_cp_ig(cpig_T[0], cpig_coefs)), _real(_cp_ig(cpig_T[1], cpig_coefs))]

    # --- liquid Cp: DIPPR 100 poly-in-T -> equation 1 (direct) ---
    l = cpliq.loc[cas]
    cpl_coefs = [float(v) for v in (l.A, l.B, l.C, l.D, l.E)]
    cpl_T = [float(l.Tmin), float(l.Tmax)]
    cpl_range = [_real(_cp_liq(cpl_T[0], cpl_coefs)), _real(_cp_liq(cpl_T[1], cpl_coefs))]

    # --- formation / combustion (informational; not used in calculations) ---
    try:
        dhf = float(C.Hfg(cas)) if C.Hfg(cas) is not None else 0.0
    except Exception:
        dhf = 0.0
    try:
        s0 = float(C.S0g(cas)) if C.S0g(cas) is not None else 0.0
    except Exception:
        s0 = 0.0
    try:
        from chemicals.combustion import combustion_data
        dh_comb = float(combustion_data(formula, Hf=dhf).LHV)
    except Exception:
        dh_comb = 0.0

    # --- sanity: all correlations must be finite & positive over their range ---
    for T in (psat_T[0], sum(psat_T) / 2, psat_T[1]):
        if not math.isfinite(_psat(T, psat_coefs)):
            raise ValueError(f"{name}: non-finite Psat")
    if not (0.0 < _cp_ig(cpig_T[0], cpig_coefs) < 5000):
        raise ValueError(f"{name}: implausible Cp_ig")
    if not (0.0 < _cp_liq(cpl_T[0], cpl_coefs) < 5000):
        raise ValueError(f"{name}: implausible Cp_liq")

    return name, {
        "component_name": name,
        "component_formula": formula,
        "MW": MW / 1000.0,  # g/mol -> kg/mol
        "Tc": Tc,
        "Pc": Pc,
        "Vc": Vc,
        "Zc": Zc,
        "acentric_factor": omega,
        "vapor_pressure_coefs": psat_coefs,
        "vapor_pressure_T_range": psat_T,
        "vapor_pressure_p_range": psat_p,
        "dh_vaporization_coefs": dhv_coefs,
        "dh_vaporization_T_range": dhv_T,
        "dh_vaporization_dhv_range": dhv_range,
        "liquid_heat_capacity_equation_num": 1,
        "liquid_heat_capacity_coef": cpl_coefs,
        "liquid_heat_capacity_T_range": cpl_T,
        "liquid_heat_capacity_cp_range": cpl_range,
        "ideal_gas_heat_capacity_equation_num": 2,
        "ideal_gas_heat_capacity_coefs": cpig_coefs,
        "ideal_gas_heat_capacity_T_range": cpig_T,
        "ideal_gas_heat_capacity_cp_range": cpig_range,
        "dh_formation_ig": dhf,
        "dg_formation_ig": 0.0,  # Gibbs energy of formation not available in `chemicals`
        "ds_ideal_gas": s0,
        "dh_combustion": dh_comb,
        # Provenance (informational; ignored by the runtime Component loader).
        "data_source": "chemicals",
        "critical_source": crit_sources,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    C, HC, PC, VP, CAS_from_any, pubchem_db = _import_chemicals()

    repo = pathlib.Path(__file__).parent.parent
    db_path = repo / "src" / "pvttool" / "data" / "puredata.json"
    db = json.loads(db_path.read_text())

    # Provenance: tag pre-existing rows as "builtin" the first time this runs.
    n = len(db["component_name"])
    if "data_source" not in db:
        db["data_source"] = ["builtin"] * n
        db["critical_source"] = [""] * n

    # Idempotent refresh: drop rows previously added by this script so a re-run
    # (e.g. after improving the source-method selection) rebuilds them cleanly,
    # while never touching the original builtin components.
    keep = [i for i, s in enumerate(db["data_source"]) if s != "chemicals"]
    if len(keep) != len(db["data_source"]):
        db = {key: [col[i] for i in keep] for key, col in db.items()}

    # CAS of the builtin components (skip these as candidates).
    existing = set()
    for nm in db["component_name"]:
        try:
            existing.add(CAS_from_any(nm))
        except Exception:
            pass

    # Candidates: full experimental dataset available.
    candidates = (
        set(getattr(HC, "Cp_data_Poling").index)
        & set(getattr(HC, "Cp_data_Perry_Table_153_100").index)
        & set(getattr(VP, "Psat_data_Perrys2_8").index)
        & set(getattr(PC, "phase_change_data_Perrys2_150").index)
    )
    new_cas = sorted(candidates - existing)

    added, skipped = [], []
    existing_names = {n.strip().lower() for n in db["component_name"]}
    for cas in new_cas:
        try:
            name, entry = build_entry(cas, C, HC, PC, VP, pubchem_db)
        except Exception as e:
            skipped.append((cas, str(e)))
            continue
        if name.lower() in existing_names:
            skipped.append((cas, f"duplicate name {name!r}"))
            continue
        existing_names.add(name.lower())
        for key, value in entry.items():
            db[key].append(value)
        added.append(name)

    added.sort()
    print(f"Added {len(added)} chemicals:")
    for n in added:
        print(f"  + {n}")
    if skipped:
        print(f"\nSkipped {len(skipped)} (incomplete/invalid data).")

    if args.dry_run:
        print("\n[dry-run] no file written.")
        return

    db_path.write_text(json.dumps(db, indent=2))
    print(f"\nWrote {len(db['component_name'])} components to {db_path}")


if __name__ == "__main__":
    main()
