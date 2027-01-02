"""Write the UNIFAC parameter tables to src/pvttool/data/unifac/<variant>.json.

Build-time script (not imported at runtime).  The tables are the published
ones as the `thermo` package (Caleb Bell, MIT licence) ships them: subgroups
(number, name, main group, R, Q) and main-group interaction parameters
(a, b, c of ``Psi_mn = exp(-(a + b T + c T^2) / T)``; the original and the
LLE tables have only ``a``).  Each file keeps its variant's references.

The PSRK Mathias-Copeman constants (ChemSep's table, by CAS) go to
src/pvttool/data/psrk_mathias_copeman.json.

Usage
-----
    uv run --extra data python scripts/convert_unifac.py
"""

from __future__ import annotations

import json
from pathlib import Path

import thermo
import thermo.unifac as tu

OUT = Path(__file__).resolve().parents[1] / "src" / "pvttool" / "data"

ORIGINAL = ("Fredenslund, A.; Jones, R. L.; Prausnitz, J. M. Group-contribution "
            "estimation of activity coefficients in nonideal liquid mixtures. AIChE J. "
            "1975, 21, 1086-1099.")
DORTMUND = ("Weidlich, U.; Gmehling, J. A modified UNIFAC model. 1. Prediction of VLE, "
            "hE, and gamma-infinity. Ind. Eng. Chem. Res. 1987, 26, 1372-1381.")

VARIANTS = {
    "UNIFAC": {
        "file": "unifac",
        "form": "original",
        "subgroups": "UFSG", "main_groups": "UFMG", "interactions": "UFIP",
        "references": [
            ORIGINAL,
            "Hansen, H. K.; Rasmussen, P.; Fredenslund, A.; Schiller, M.; Gmehling, J. "
            "Vapor-liquid equilibria by UNIFAC group contribution. 5. Revision and "
            "extension. Ind. Eng. Chem. Res. 1991, 30, 2352-2355.",
            "Wittig, R.; Lohmann, J.; Gmehling, J. Vapor-liquid equilibria by UNIFAC "
            "group contribution. 6. Revision and extension. Ind. Eng. Chem. Res. 2003, "
            "42, 183-188."],
        "doc": "Original UNIFAC, vapour-liquid equilibria: the public DDBST matrix.",
    },
    "UNIFAC-LLE": {
        "file": "unifac_lle",
        "form": "original",
        "subgroups": "LLEUFSG", "main_groups": "LLEMG", "interactions": "LLEUFIP",
        "references": [
            ORIGINAL,
            "Magnussen, T.; Rasmussen, P.; Fredenslund, A. UNIFAC parameter table for "
            "prediction of liquid-liquid equilibriums. Ind. Eng. Chem. Process Des. Dev. "
            "1981, 20, 331-339."],
        "doc": "Original UNIFAC, liquid-liquid equilibria (Magnussen et al. 1981).",
    },
    "UNIFAC 2.0": {
        "file": "unifac_2",
        "form": "original",
        "subgroups": "UFSG", "main_groups": "UFMG", "interactions": "UF2IP",
        "references": [
            ORIGINAL,
            "Hayer, N.; Wendel, T.; Mandt, S.; Hasse, H.; Jirasek, F. Advancing "
            "thermodynamic group-contribution methods by machine learning: UNIFAC 2.0. "
            "Chem. Eng. J. 2025, 504, 158667. doi:10.1016/j.cej.2024.158667"],
        "doc": "Original UNIFAC's groups, with the interaction matrix refitted and "
               "completed by machine learning (every pair has a parameter).",
    },
    "Dortmund": {
        "file": "dortmund",
        "form": "dortmund",
        "subgroups": "DOUFSG", "main_groups": "DOUFMG", "interactions": "DOUFIP2016",
        "references": [
            DORTMUND,
            "Gmehling, J.; Li, J.; Schiller, M. A modified UNIFAC model. 2. Present "
            "parameter matrix and results for different thermodynamic properties. Ind. "
            "Eng. Chem. Res. 1993, 32, 178-193.",
            "Constantinescu, D.; Gmehling, J. Further development of modified UNIFAC "
            "(Dortmund): revision and extension 6. J. Chem. Eng. Data 2016, 61, "
            "2738-2748."],
        "doc": "Modified UNIFAC (Dortmund): the public matrix of 2016.",
    },
    "Dortmund 2.0": {
        "file": "dortmund_2",
        "form": "dortmund",
        "subgroups": "DOUFSG", "main_groups": "DOUFMG", "interactions": "DOUF2IP",
        "references": [
            DORTMUND,
            "Hayer, N.; Hasse, H.; Jirasek, F. Modified UNIFAC 2.0 - a group-contribution "
            "method completed with machine learning. Ind. Eng. Chem. Res. 2025, 64, "
            "10304-10313. doi:10.1021/acs.iecr.5c00077"],
        "doc": "Modified UNIFAC (Dortmund)'s groups, with the interaction matrix "
               "completed by machine learning.",
    },
    "NIST": {
        "file": "nist",
        "form": "dortmund",
        "subgroups": "NISTUFSG", "main_groups": None, "interactions": "NISTUFIP",
        "references": [
            DORTMUND,
            "Kang, J. W.; Diky, V.; Chirico, R. D.; Magee, J. W.; Muzny, C. D.; "
            "Abdulagatov, I.; Kazakov, A. F.; Frenkel, M. Quality assessment algorithm for "
            "vapor-liquid equilibrium data and extension of the modified UNIFAC (NIST) "
            "model. Ind. Eng. Chem. Res. 2011, 50, 12817-12826.",
            "Kang, J. W.; Diky, V.; Frenkel, M. New modified UNIFAC parameters using "
            "critically evaluated phase equilibrium data. Fluid Phase Equilib. 2015, 388, "
            "128-141."],
        "doc": "Modified UNIFAC (NIST): Dortmund combinatorial form with the 2015 "
               "NIST-evaluated parameter matrix.",
    },
    "VTPR": {
        "file": "vtpr",
        "form": "residual",
        "subgroups": "VTPRSG", "main_groups": "VTPRMG", "interactions": "VTPRIP",
        "references": [
            "Ahlers, J.; Gmehling, J. Development of an universal group contribution "
            "equation of state. I. Prediction of liquid densities for pure compounds with "
            "a volume translated Peng-Robinson equation of state. Fluid Phase Equilib. "
            "2001, 191, 177-188.",
            "Ahlers, J.; Gmehling, J. Development of a universal group contribution "
            "equation of state. 2. Prediction of vapor-liquid equilibria for asymmetric "
            "systems. Ind. Eng. Chem. Res. 2002, 41, 3489-3498.",
            "Schmid, B.; Gmehling, J. Revised parameters and typical results of the VTPR "
            "group contribution equation of state. Fluid Phase Equilib. 2012, 317, "
            "110-126.",
            "Schmid, B.; Gmehling, J. Present status of the group contribution equation "
            "of state VTPR and typical applications. J. Chem. Eng. Data 2016, 61, "
            "382-398."],
        "doc": "Residual-only modified UNIFAC table for the VTPR equation of state "
               "(no combinatorial term; subgroup R = 0).",
    },
    "PSRK": {
        "file": "psrk",
        "form": "original",
        "subgroups": "PSRKSG", "main_groups": "PSRKMG", "interactions": "PSRKIP",
        "references": [
            "Holderbaum, T.; Gmehling, J. PSRK: a group contribution equation of state "
            "based on UNIFAC. Fluid Phase Equilib. 1991, 70, 251-265.",
            "Horstmann, S.; Jabłoniec, A.; Krafczyk, J.; Fischer, K.; Gmehling, J. PSRK "
            "group contribution equation of state: comprehensive revision and extension "
            "IV, including critical constants and alpha-function parameters for 1000 "
            "components. Fluid Phase Equilib. 2005, 227, 157-164."],
        "doc": "UNIFAC with the PSRK matrix (temperature-dependent parameters, gases "
               "as groups), the gE model of the PSRK equation of state.",
    },
}

#: Known typos in the tables, fixed here: (variant, subgroup) -> field values.
FIXES = {
    # Magnussen's FCH2O (tetrahydrofuran's ring CH2O) has R = 0.9183, as in the
    # VLE table; `thermo` has 9183.
    ("UNIFAC-LLE", 30): {"R": 0.9183},
    # `thermo` assigns CCl4 (52) to main group 52 (colliding with ACS) and ACCl (53)
    # to main group 53 (colliding with Epoxy); their NISTUFIP entries live under 24 and 25.
    ("NIST", 52): {"main": 24},
    ("NIST", 53): {"main": 25},
}

_NIST_MAIN_NAMES = {
    24: "CCl4",
    25: "ACCl",
    52: "ACS",
    53: "Epoxy",
}


def _abc(v) -> list[float]:
    return [float(v), 0.0, 0.0] if isinstance(v, (int, float)) else [float(x) for x in v]


def convert(name: str, spec: dict) -> dict:
    sg = getattr(tu, spec["subgroups"])
    mg = getattr(tu, spec["main_groups"]) if spec["main_groups"] is not None else None
    ip = getattr(tu, spec["interactions"])
    subgroups = {}
    for n, g in sorted(sg.items()):
        row = {"name": g.group, "main": int(g.main_group_id), "R": float(g.R), "Q": float(g.Q)}
        row.update(FIXES.get((name, n), {}))
        subgroups[str(n)] = row
    if mg is not None:
        main = {str(k): v[0] for k, v in sorted(mg.items())}
    else:
        main_map: dict[int, str] = {}
        for k, row in subgroups.items():
            mid = row["main"]
            if mid in _NIST_MAIN_NAMES:
                main_map[mid] = _NIST_MAIN_NAMES[mid]
            else:
                main_map.setdefault(mid, sg[int(k)].main_group)
        main = {str(k): main_map[k] for k in sorted(main_map)}
    inter = {}
    for m, row in sorted(ip.items()):
        for n, v in sorted(row.items()):
            if int(m) != int(n):
                inter.setdefault(str(m), {})[str(n)] = _abc(v)
    return {"variant": name, "form": spec["form"], "doc": spec["doc"],
            "references": spec["references"],
            "source": f"thermo {thermo.__version__} (Caleb Bell, MIT licence), "
                      f"tables {spec['subgroups']}, {spec['interactions']}",
            "subgroups": subgroups, "main_groups": main, "interactions": inter}


def twu_pr() -> dict:
    import math

    path = Path(thermo.__file__).parent / "Scalar Parameters" / "PRTwu_PinaMartinez.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)["data"]
    constants = {}
    for cas, v in sorted(data.items()):
        vals = [v.get("TwuPRL"), v.get("TwuPRM"), v.get("TwuPRN"), v.get("TwuPRc")]
        if all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals):
            constants[cas] = [float(x) for x in vals]
    return {
        "doc": "Twu (1991) alpha-function constants (L, M, N) and volume translation c [m3/mol] "
               "for the Peng-Robinson EOS, by CAS, for VTPR.",
        "references": [
            "Twu, C. H.; Bluck, D.; Cunningham, J. R.; Coon, J. E. A cubic equation of state "
            "with a new alpha function and a new mixing rule. Fluid Phase Equilib. 1991, 69, "
            "33-50.",
            "Pina-Martinez, A.; Privat, R.; Jaubert, J.-N. Use of 300,000 pseudo-experimental "
            "data over 1800 pure fluids to assess the performance of four cubic equations of "
            "state: SRK, PR, Tc-RK, and Tc-PR. Fluid Phase Equilib. 2019, 485, 264-269.",
            "Shipped by the `thermo` package (Caleb Bell, MIT licence), PRTwu_PinaMartinez.json."],
        "constants": constants,
    }


def mathias_copeman() -> dict:
    path = Path(thermo.__file__).parent / "Scalar Parameters" / "chemsep_PSRK_matthias_copeman.json"
    with open(path) as f:
        data = json.load(f)["data"]
    return {
        "doc": "Mathias-Copeman constants c1, c2, c3 of the SRK alpha function, by CAS, "
               "for PSRK.",
        "references": [
            "Mathias, P. M.; Copeman, T. W. Extension of the Peng-Robinson equation of "
            "state to complex mixtures: evaluation of the various forms of the local "
            "composition concept. Fluid Phase Equilib. 1983, 13, 91-108.",
            "ChemSep pure component database (Kooijman, H. A.; Taylor, R.), PSRK "
            "Mathias-Copeman constants, as the `thermo` package ships them."],
        "constants": {cas: [v["MCSRKC1"], v["MCSRKC2"], v["MCSRKC3"]]
                      for cas, v in sorted(data.items())},
    }


def main() -> None:
    tu.load_unifac_ip()
    (OUT / "unifac").mkdir(parents=True, exist_ok=True)
    for name, spec in VARIANTS.items():
        d = convert(name, spec)
        path = OUT / "unifac" / f"{spec['file']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        n = sum(len(v) for v in d["interactions"].values())
        print(f"{path.name}: {len(d['subgroups'])} subgroups, {n} interaction pairs")
    with open(OUT / "psrk_mathias_copeman.json", "w", encoding="utf-8") as f:
        mc = mathias_copeman()
        json.dump(mc, f, indent=1)
    print(f"psrk_mathias_copeman.json: {len(mc['constants'])} components")
    with open(OUT / "vtpr_twu.json", "w", encoding="utf-8") as f:
        tw = twu_pr()
        json.dump(tw, f, indent=1)
    print(f"vtpr_twu.json: {len(tw['constants'])} components")


if __name__ == "__main__":
    main()
