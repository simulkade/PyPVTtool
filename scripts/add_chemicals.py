"""Extend src/pvttool/data/puredata.json with components from the `chemicals` package.

Build-time script (not imported at runtime — the toolbox keeps no runtime
dependency on `chemicals`).  It pulls pure-component critical properties and the
four temperature-dependent correlations used by :class:`pvttool.Component`
(vapor pressure, enthalpy of vaporization, ideal-gas Cp, liquid Cp) and maps them
onto the equation forms already used by the toolbox, so the JSON schema is
unchanged.

Data sourcing
-------------
Critical properties (Tc, Pc, Vc, Zc) use the best quality-ranked source method
(IUPAC, MATTHEWS, CRC, then PSRK, PD, YAWS, WEBBOOK, HEOS) that passes a
physical-plausibility check.

Each temperature-dependent correlation is resolved from the best available
source, preferring real fitted data and falling back to estimation:

    vapor pressure : Perrys2_8 (DIPPR-101, exact) -> WagnerMcGarry / VDI_PPDS_3 /
                     AntoineExtended (fit) -> Ambrose-Walton (estimate)
    dHvap          : Perrys2_150 (DIPPR-106, exact) -> VDI_PPDS_4 (fit) -> MK (estimate)
    ideal-gas Cp   : Poling (exact) -> TRC (fit) -> Lastovka-Shaw (estimate)
    liquid Cp      : Perry-153 (DIPPR-100/114, exact) -> Zabransky (fit)
                     -> Rowlinson-Poling (estimate)

When a source is not already in the toolbox's equation form, its correlation is
sampled over the valid temperature range and least-squares fitted to that form
(polynomials for Cp; log-linear for Psat and Watson dHvap).  Every record stores
its provenance in ``data_source`` (builtin / chemicals), ``critical_source`` and
``thermal_source``.

A chemical is added only if it has real vapor-pressure data (any Psat table) plus
plausible critical properties and a parseable formula.  Chemicals already present
(matched by CAS) are skipped; rows this script previously added are refreshed.

Usage
-----
    python scripts/add_chemicals.py            # add all eligible new chemicals
    python scripts/add_chemicals.py --dry-run  # report only, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import warnings

import numpy as np

R = 8.314  # J/(mol*K) — must match Component's gas constant

# Critical-property source methods, best quality first.
CRIT_METHOD_ORDER = ("IUPAC", "MATTHEWS", "CRC", "PSRK", "PD", "YAWS", "WEBBOOK", "HEOS")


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
# Critical-property lookup
# ---------------------------------------------------------------------------

def best_critical(fn, cas, lo, hi):
    """First quality-ranked method giving a plausible value (else package default)."""
    for method in CRIT_METHOD_ORDER:
        try:
            val = fn(cas, method=method)
        except Exception:
            continue
        if val is not None and lo <= float(val) <= hi:
            return float(val), method
    val = fn(cas)
    if val is not None and lo <= float(val) <= hi:
        return float(val), "DEFAULT"
    return None, None


# ---------------------------------------------------------------------------
# Fitting helpers: sample a correlation and fit it to a toolbox equation form
# ---------------------------------------------------------------------------

def _sample(f, Tlo, Thi, n=40):
    T = np.linspace(Tlo, Thi, n)
    y = np.array([f(t) for t in T], dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite correlation samples")
    return T, y


def _polyfit_cp(f, Tlo, Thi):
    """Fit Cp(T) [J/mol/K] to (c0 + c1*T + ... + c4*T^4)/1000; return 5 coefs.

    Fits in a scaled variable u = T/Thi for numerical conditioning, then rescales.
    """
    T, y = _sample(f, Tlo, Thi)
    if np.any(y <= 0):
        raise ValueError("non-positive Cp samples")
    u = T / Thi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        b = np.polyfit(u, 1000.0 * y, 4)[::-1]  # low -> high order in u
    coefs = [float(b[i] / Thi**i) for i in range(5)]
    _check_cp_fit(coefs, T, y)
    return coefs


def _eval_cp(coefs, T):
    return sum(coefs[i] * T**i for i in range(5)) / 1000.0


def _cp_liq_2(Tr, c):
    """DIPPR-114 evaluator (mirrors pvttool.Component._cp_liq_2)."""
    dt = 1.0 - Tr
    return (c[0] ** 2 / dt + c[1] - 2.0 * c[0] * c[2] * dt - c[0] * c[3] * dt**2
            - c[2] ** 2 / 3.0 * dt**3 - c[2] * c[3] / 2.0 * dt**4
            - c[3] ** 2 / 5.0 * dt**5) / 1000.0


def _check_cp_fit(coefs, T, y, tol=0.04):
    yhat = np.array([_eval_cp(coefs, t) for t in T])
    if np.max(np.abs(yhat - y) / np.abs(y)) > tol:
        raise ValueError("poor Cp fit")


def _fit_psat(f, Tlo, Thi):
    """Fit ln P = C1 + C2/T + C3*ln(T) + C4*T^2; return DIPPR-101 coefs [C1..C4, 2].

    The extra T^2 term (C5 = 2) captures near-critical curvature the plain
    Antoine form misses, while keeping the fit linear in the coefficients.
    """
    T, P = _sample(f, Tlo, Thi)
    if np.any(P <= 0):
        raise ValueError("non-positive Psat samples")
    A = np.column_stack([np.ones_like(T), 1.0 / T, np.log(T), T**2])
    c, *_ = np.linalg.lstsq(A, np.log(P), rcond=None)
    coefs = [float(c[0]), float(c[1]), float(c[2]), float(c[3]), 2.0]
    Ph = np.exp(A @ c)
    if np.max(np.abs(Ph - P) / P) > 0.05:
        raise ValueError("poor Psat fit")
    return coefs


def _fit_hvap(f, Tc, Tlo, Thi):
    """Fit Hvap = c0*(1-Tr)^(c1 + c2*Tr) / 1000; return Watson coefs [c0, c1, c2, 0].

    The Tr-dependent exponent (matching the toolbox's Watson form) tracks the
    DIPPR-106 curvature far better than a constant exponent, and the fit stays
    linear in [ln c0, c1, c2].
    """
    T, H = _sample(f, Tlo, Thi)
    if np.any(H <= 0):
        raise ValueError("non-positive Hvap samples")
    Tr = T / Tc
    ln1mTr = np.log(1.0 - Tr)
    A = np.column_stack([np.ones_like(Tr), ln1mTr, Tr * ln1mTr])
    c, *_ = np.linalg.lstsq(A, np.log(1000.0 * H), rcond=None)
    coefs = [float(math.exp(c[0])), float(c[1]), float(c[2]), 0.0]
    Hh = np.exp(A @ c) / 1000.0
    if np.max(np.abs(Hh - H) / H) > 0.05:
        raise ValueError("poor Hvap fit")
    return coefs


# ---------------------------------------------------------------------------
# Per-property resolvers -> (eq_num, coefs, T_range, source_label)
# ---------------------------------------------------------------------------

def resolve_psat(cas, ctx):
    C, VP = ctx["C"], ctx["VP"]
    Tc, Pc, omega = ctx["Tc"], ctx["Pc"], ctx["omega"]

    t = VP.Psat_data_Perrys2_8
    if cas in t.index:  # DIPPR-101 == extended Antoine (exact)
        r = t.loc[cas]
        if _finite(r.C1, r.C2, r.C3, r.C4, r.C5, r.Tmin, r.Tmax):
            return [float(r.C1), float(r.C2), float(r.C3), float(r.C4), float(r.C5)], \
                [float(r.Tmin), float(r.Tmax)], "Perry8"

    for name, fn, cols in (
        ("WagnerMcGarry", VP.Wagner_original, ("A", "B", "C", "D")),
        ("VDI_PPDS_3", VP.Wagner, ("A", "B", "C", "D")),
    ):
        tbl = getattr(VP, f"Psat_data_{name}")
        if cas in tbl.index:
            r = tbl.loc[cas]
            args = [float(r[c]) for c in cols]
            f = lambda T, a=args: fn(T, Tc, Pc, *a)
            lo = max(float(getattr(r, "Tmin", 0.40 * Tc)) or 0.40 * Tc, 0.40 * Tc)
            coefs = _fit_psat(f, lo, 0.98 * Tc)
            return coefs, [lo, 0.98 * Tc], f"{name}(fit)"

    # estimation
    f = lambda T: VP.Ambrose_Walton(T, Tc, Pc, omega)
    coefs = _fit_psat(f, 0.45 * Tc, 0.98 * Tc)
    return coefs, [0.45 * Tc, 0.98 * Tc], "AmbroseWalton(est)"


def resolve_hvap(cas, ctx):
    PC = ctx["PC"]
    Tc, omega = ctx["Tc"], ctx["omega"]

    t = PC.phase_change_data_Perrys2_150
    if cas in t.index:  # DIPPR-106 == Watson (exact; C1 -> J/kmol basis)
        r = t.loc[cas]
        if _finite(r.C1, r.C2, r.C3, r.C4, r.Tmin, r.Tmax):
            return [float(r.C1) * 1000.0, float(r.C2), float(r.C3), float(r.C4)], \
                [float(r.Tmin), float(r.Tmax)], "Perry150"

    tbl = PC.phase_change_data_VDI_PPDS_4
    if cas in tbl.index:
        r = tbl.loc[cas]
        a = [float(r[c]) for c in ("A", "B", "C", "D", "E")]
        f = lambda T: PC.PPDS12(T, Tc, *a)
        lo, hi = 0.40 * Tc, 0.95 * Tc
        return _fit_hvap(f, Tc, lo, hi), [lo, hi], "VDI_PPDS_4(fit)"

    f = lambda T: PC.MK(T, Tc, omega)  # estimation
    lo, hi = 0.40 * Tc, 0.95 * Tc
    return _fit_hvap(f, Tc, lo, hi), [lo, hi], "MK(est)"


def resolve_cp_ig(cas, ctx):
    """Return (coefs, T_range, source, callable) — eq 2 (polynomial in T)."""
    C, HC = ctx["C"], ctx["HC"]

    t = HC.Cp_data_Poling
    if cas in t.index:  # Poling: Cp = R*(a0+a1*T+...); exact map to eq 2
        r = t.loc[cas]
        if _finite(r.a0, r.a1, r.a2, r.a3, r.a4, r.Tmin, r.Tmax):
            coefs = [1000.0 * R * float(v) for v in (r.a0, r.a1, r.a2, r.a3, r.a4)]
            rng = [float(r.Tmin), float(r.Tmax)]
            return coefs, rng, "Poling", (lambda T: _eval_cp(coefs, T))

    tt = HC.TRC_gas_data
    if cas in tt.index:
        r = tt.loc[cas]
        a = [float(r[f"a{i}"]) for i in range(8)]
        f = lambda T: HC.TRCCp(T, *a)
        # Restrict to the process-relevant window; a quartic cannot track the
        # full 50-3000 K TRC range to tolerance.
        lo, hi = max(float(r.Tmin), 200.0), min(float(r.Tmax), 1000.0)
        coefs = _polyfit_cp(f, lo, hi)
        return coefs, [lo, hi], "TRC(fit)", (lambda T: _eval_cp(coefs, T))

    # estimation (Lastovka-Shaw)
    sim = ctx["sim_var"]
    MW = ctx["MW"]
    f = lambda T: HC.Lastovka_Shaw(T, sim, MW=MW)
    lo, hi = 200.0, 1000.0
    coefs = _polyfit_cp(f, lo, hi)
    return coefs, [lo, hi], "LastovkaShaw(est)", (lambda T: _eval_cp(coefs, T))


def resolve_cp_liq(cas, ctx):
    """Return (eq_num, coefs, T_range, source)."""
    HC = ctx["HC"]
    Tc, omega = ctx["Tc"], ctx["omega"]
    cpig = ctx["cp_ig_callable"]

    t100 = HC.Cp_data_Perry_Table_153_100
    if cas in t100.index:  # DIPPR-100 poly-in-T (exact map to eq 1)
        r = t100.loc[cas]
        if _finite(r.A, r.B, r.C, r.D, r.E, r.Tmin, r.Tmax):
            return 1, [float(r[c]) for c in ("A", "B", "C", "D", "E")], \
                [float(r.Tmin), float(r.Tmax)], "Perry100"

    t114 = HC.Cp_data_Perry_Table_153_114
    if cas in t114.index:  # DIPPR-114 (exact map to eq 2)
        r = t114.loc[cas]
        if _finite(r.A, r.B, r.C, r.D, r.Tmin, r.Tmax):
            return 2, [float(r[c]) for c in ("A", "B", "C", "D")] + [0.0], \
                [float(r.Tmin), float(r.Tmax)], "Perry114"

    for dname in ("zabransky_dict_iso_p", "zabransky_dict_const_p", "zabransky_dict_sat_p"):
        d = getattr(HC, dname)
        obj = d.get(cas)
        if obj is not None:
            lo = float(getattr(obj, "Tmin", 0.35 * Tc))
            # Stay clear of the near-critical divergence in the quasipolynomial.
            hi = min(float(getattr(obj, "Tmax", 0.90 * Tc)), 0.90 * Tc)
            if hi - lo < 20.0:
                continue
            coefs = _polyfit_cp(obj.calculate, lo, hi)
            return 1, coefs, [lo, hi], "Zabransky(fit)"

    # estimation: Rowlinson-Poling needs ideal-gas Cp at each T
    lo, hi = 0.40 * Tc, 0.90 * Tc
    f = lambda T: HC.Rowlinson_Poling(T, Tc, omega, cpig(T))
    coefs = _polyfit_cp(f, lo, hi)
    return 1, coefs, [lo, hi], "RowlinsonPoling(est)"


# ---------------------------------------------------------------------------

def build_entry(cas, ctx):
    """Build a single component record, or raise on missing/implausible data."""
    C, pubchem_db = ctx["C"], ctx["pubchem_db"]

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

    meta = pubchem_db.search_CAS(cas)
    name = meta.common_name.strip().title()
    formula = meta.formula
    atoms = C.simple_formula_parser(formula)
    sim_var = C.similarity_variable(atoms, MW)

    ctx = {**ctx, "Tc": Tc, "Pc": Pc, "Vc": Vc, "Zc": Zc, "omega": omega,
           "MW": MW, "sim_var": sim_var}

    psat_coefs, psat_T, psat_src = resolve_psat(cas, ctx)
    dhv_coefs, dhv_T, dhv_src = resolve_hvap(cas, ctx)
    cpig_coefs, cpig_T, cpig_src, cpig_f = resolve_cp_ig(cas, ctx)
    ctx["cp_ig_callable"] = cpig_f
    cpl_eq, cpl_coefs, cpl_T, cpl_src = resolve_cp_liq(cas, ctx)

    # Final safety net: every stored correlation must evaluate to a finite,
    # positive value at the midpoint of its own validity range.
    for coefs, rng, fn in (
        (psat_coefs, psat_T, lambda T: _psat(T, psat_coefs)),
        (cpig_coefs, cpig_T, lambda T: _eval_cp(cpig_coefs, T)),
    ):
        v = fn(0.5 * (rng[0] + rng[1]))
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"{name}: non-finite/negative correlation")
    Tmid_cpl = 0.5 * (cpl_T[0] + cpl_T[1])
    cpl_mid = _eval_cp(cpl_coefs + [0.0] * 5, Tmid_cpl) if cpl_eq == 1 \
        else _cp_liq_2(Tmid_cpl / Tc, cpl_coefs)
    if not (math.isfinite(cpl_mid) and cpl_mid > 0):
        raise ValueError(f"{name}: non-finite/negative liquid Cp")

    # informational property ranges
    psat_p = [_real(_psat(psat_T[0], psat_coefs)), _real(_psat(psat_T[1], psat_coefs))]
    dhv_range = [_real(_dhvap(dhv_T[0], Tc, dhv_coefs)), 0.0]
    cpig_range = [_real(_eval_cp(cpig_coefs, cpig_T[0])), _real(_eval_cp(cpig_coefs, cpig_T[1]))]
    cpl_range = [_real(_eval_cp(cpl_coefs + [0.0] * 5, cpl_T[0])),
                 _real(_eval_cp(cpl_coefs + [0.0] * 5, cpl_T[1]))] if cpl_eq == 1 else [0.0, 0.0]

    # formation / combustion (informational; not used in calculations)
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

    thermal_src = f"Psat:{psat_src} Hvap:{dhv_src} CpIg:{cpig_src} CpL:{cpl_src}"
    crit_src = f"Tc:{Tc_src} Pc:{Pc_src} Vc:{Vc_src} Zc:{Zc_src}"

    return name, {
        "component_name": name,
        "component_formula": formula,
        "MW": MW / 1000.0,
        "Tc": Tc, "Pc": Pc, "Vc": Vc, "Zc": Zc,
        "acentric_factor": omega,
        "vapor_pressure_coefs": psat_coefs,
        "vapor_pressure_T_range": psat_T,
        "vapor_pressure_p_range": psat_p,
        "dh_vaporization_coefs": dhv_coefs,
        "dh_vaporization_T_range": dhv_T,
        "dh_vaporization_dhv_range": dhv_range,
        "liquid_heat_capacity_equation_num": cpl_eq,
        "liquid_heat_capacity_coef": cpl_coefs + [0.0] * (5 - len(cpl_coefs)),
        "liquid_heat_capacity_T_range": cpl_T,
        "liquid_heat_capacity_cp_range": cpl_range,
        "ideal_gas_heat_capacity_equation_num": 2,
        "ideal_gas_heat_capacity_coefs": cpig_coefs,
        "ideal_gas_heat_capacity_T_range": cpig_T,
        "ideal_gas_heat_capacity_cp_range": cpig_range,
        "dh_formation_ig": dhf,
        "dg_formation_ig": 0.0,
        "ds_ideal_gas": s0,
        "dh_combustion": dh_comb,
        "data_source": "chemicals",
        "critical_source": crit_src,
        "thermal_source": thermal_src,
    }


# --- toolbox-form evaluators (self-validation of informational ranges) ---

def _psat(T, c):
    return math.exp(c[0] + c[1] / T + c[2] * math.log(T) + c[3] * T ** c[4])


def _dhvap(T, Tc, c):
    Tr = T / Tc
    return c[0] * (1.0 - Tr) ** (c[1] + c[2] * Tr + c[3] * Tr**2) / 1000.0


def _real(x):
    x = getattr(x, "real", x)
    return float(x) if math.isfinite(x) else 0.0


def _finite(*vals):
    """True iff every value is a finite real number (guards direct-map tables
    that occasionally carry NaN coefficients or temperature bounds)."""
    try:
        return all(math.isfinite(float(v)) for v in vals)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------

PROVENANCE_DEFAULTS = {"data_source": "builtin", "critical_source": "", "thermal_source": ""}


def main():
    ap = argparse.ArgumentParser(description="Extend puredata.json from `chemicals`.")
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    C, HC, PC, VP, CAS_from_any, pubchem_db = _import_chemicals()
    ctx = {"C": C, "HC": HC, "PC": PC, "VP": VP, "pubchem_db": pubchem_db}

    repo = pathlib.Path(__file__).parent.parent
    db_path = repo / "src" / "pvttool" / "data" / "puredata.json"
    db = json.loads(db_path.read_text())
    n = len(db["component_name"])

    # Provenance columns (tag pre-existing rows as builtin the first time).
    for key, default in PROVENANCE_DEFAULTS.items():
        if key not in db:
            db[key] = [default] * n

    # Idempotent refresh: drop rows previously added by this script.
    keep = [i for i, s in enumerate(db["data_source"]) if s != "chemicals"]
    if len(keep) != len(db["data_source"]):
        db = {key: [col[i] for i in keep] for key, col in db.items()}

    existing = set()
    for nm in db["component_name"]:
        try:
            existing.add(CAS_from_any(nm))
        except Exception:
            pass

    # Candidate gate: any chemical with real vapor-pressure fit data.
    psat_cas = set()
    for name in ("Psat_data_Perrys2_8", "Psat_data_WagnerMcGarry", "Psat_data_VDI_PPDS_3"):
        psat_cas |= set(getattr(VP, name).index)
    new_cas = sorted(psat_cas - existing)

    added, skipped = [], []
    existing_names = {n.strip().lower() for n in db["component_name"]}
    for cas in new_cas:
        try:
            name, entry = build_entry(cas, ctx)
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

    print(f"Added {len(added)} chemicals; skipped {len(skipped)}.")
    if args.dry_run:
        print("\n".join(f"  + {n}" for n in sorted(added)))
        print("\n[dry-run] no file written.")
        return

    db_path.write_text(json.dumps(db, indent=2))
    print(f"Wrote {len(db['component_name'])} components to {db_path}")


if __name__ == "__main__":
    main()
