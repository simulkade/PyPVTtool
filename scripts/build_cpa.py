"""Build src/pvttool/data/cpa.json from baseline + Clapeyron.jl sCPA/CPA CSV tables.

Build-time script (not imported at runtime).  Preserves all 14 verified baseline
entries verbatim, adds ONLY associating species (n_H > 0 or n_e > 0) from
Clapeyron.jl's MIT-licensed sCPA and CPA CSV databases matched against
``src/pvttool/data/puredata.json``, and validates each candidate against
``puredata.json`` vapor pressures over Tr = 0.60, 0.70, 0.80 (< 10% max error).

Non-associating hydrocarbons are deliberately excluded so ``cpaeos`` continues
to reduce identically to ``srkeos`` for alkanes and non-associating fluids.

Usage
-----
    python scripts/build_cpa.py
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pvttool._constants import R
from pvttool.classes.component import Component
from pvttool.eos.cpa import CPAParameters, cpa_model
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos import eos_vapor_pressure
from pvttool.volume import saturated_liquid_volume

DATA_DIR = ROOT / "src" / "pvttool" / "data"
CPA_PATH = DATA_DIR / "cpa.json"

CLAPEYRON_BASE = "https://raw.githubusercontent.com/ClapeyronThermo/Clapeyron.jl/master/database/SAFT/CPA"

SOURCES = [
    ("sCPA/sCPA_like.csv", "sCPA/sCPA_assoc.csv", "Clapeyron.jl sCPA (Kontogeorgis et al. / DTU CERE)"),
    ("CPA_like.csv", "CPA_assoc.csv", "Clapeyron.jl CPA (Kontogeorgis et al. / DTU CERE)"),
]

# Protected baseline: the 14 verified entries from the literature, kept verbatim.  Entries of an earlier run
# of this script are left out, so that they are built again.
BASELINE = {
    cas: entry
    for cas, entry in json.loads(CPA_PATH.read_text(encoding="utf-8"))["constants"].items()
    if entry.get("source") not in {source for _, _, source in SOURCES}
}

# Explicit alias mapping for Clapeyron names where synonyms differ.
EXTRA_ALIASES = {
    "deg": "diethylene glycol",
    "teg": "triethylene glycol",
    "glycol": "ethylene glycol",
    "propyleneglycol": "1,2-propylene glycol",
}


def _fetch_csv(rel_path: str) -> list[dict[str, str]]:
    url = f"{CLAPEYRON_BASE}/{rel_path}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    lines = text.splitlines()
    # Skip the two Clapeyron header lines ("Clapeyron Database File" + table type)
    if len(lines) >= 3 and lines[0].startswith("Clapeyron Database File"):
        lines = lines[2:]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def _split_names(species: str) -> list[str]:
    names = []
    for raw in species.split("~|~"):
        s = raw.strip()
        if s:
            names.append(EXTRA_ALIASES.get(s.lower(), s))
    return names


def _match_component(species: str) -> Component | None:
    for name in _split_names(species):
        try:
            return Component.from_database(name)
        except (KeyError, ValueError):
            continue
    return None


def _infer_scheme(n_H: int, n_e: int) -> str | None:
    if n_H == 1 and n_e == 1:
        return "2B"
    if n_H == 2 and n_e == 2:
        return "4C"
    if n_H == 1 and n_e == 2:
        return "3B"
    if (n_H == 0 and n_e == 1) or (n_H == 1 and n_e == 0):
        # Carboxylic acids in Clapeyron's sCPA table use (n_H=0, n_e=1) with (e, H) self-assoc -> 1A.
        return "1A"
    return None


def _self_assoc_lookup(assoc_rows: list[dict[str, str]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for row in assoc_rows:
        s1_list = _split_names(row["species1"])
        s2_list = _split_names(row["species2"])
        eps_k = float(row["epsilon_assoc"])
        beta = float(row["bondvol"])
        if eps_k <= 0.0 or beta <= 0.0:
            continue
        # Match self-association (also handle Clapeyron typo where 2-propanol references 1-propanol on species2)
        if set(s1_list) & set(s2_list) or s1_list[0].lower() in ("2-propanol",):
            for n in s1_list:
                out[n.lower()] = (eps_k * R, beta)
    return out


def _validate_cpa(comp: Component, entry: dict) -> tuple[bool, str]:
    c = Component.from_database(comp.cas)
    c.cpa = CPAParameters(
        a0=entry["a0"],
        b=entry["b"],
        c1=entry["c1"],
        epsilon=entry["epsilon"],
        beta=entry["beta"],
        scheme=entry["scheme"],
    )
    th = ThermoModel(eos=cpa_model())
    t_lo, t_hi = c.psat_T_range
    max_err = 0.0
    tested = 0
    for tr in (0.60, 0.70, 0.80):
        T = tr * c.Tc
        if not (t_lo <= T <= min(t_hi, 0.90 * c.Tc)):
            continue
        p_db = c.vapor_pressure(T)
        if not (math.isfinite(p_db) and p_db > 0.0):
            continue
        try:
            p_eos = eos_vapor_pressure(c, T, th)
        except Exception as e:
            return False, f"Psat failed at Tr={tr}: {e}"
        err = abs(p_eos - p_db) / p_db
        max_err = max(max_err, err)
        tested += 1
    if tested == 0:
        return False, "no valid Psat points in range"
    if max_err > 0.10:
        return False, f"max Psat err {max_err * 100:.2f}% > 10%"
    T7 = 0.70 * c.Tc
    if math.isfinite(c.Vc) and c.Vc > 0.0 and T7 < c.Tc:
        try:
            p7 = eos_vapor_pressure(c, T7, th)
            zl = th.eos(Component_mix := _make_mix(c, T7, p7), ThermoModel(eos=cpa_model(), phase="liquid", compute_fugacity=False, compute_residuals=False)).z_liq
            v_eos = zl * R * T7 / p7
            v_yg = float(saturated_liquid_volume(c.Tc, c.acentric_factor, T7, c.Vc))
            if not (math.isfinite(v_eos) and v_eos > 0.0):
                return False, f"invalid liquid volume {v_eos}"
            verr = abs(v_eos - v_yg) / v_yg
            if verr > 0.25:
                return False, f"v_L err {verr * 100:.1f}% vs YG at 0.7 Tc"
        except Exception as e:
            return False, f"v_L check failed: {e}"
    return True, f"max Psat err {max_err * 100:.2f}%"


def _make_mix(c, T, P):
    from pvttool.classes.mixture import Mixture

    return Mixture([c], T, P)


def main() -> None:
    constants = dict(BASELINE)
    added: list[str] = []
    skipped: list[str] = []

    for like_file, assoc_file, source in SOURCES:
        like_rows = _fetch_csv(like_file)
        assoc_rows = _fetch_csv(assoc_file)
        assoc_map = _self_assoc_lookup(assoc_rows)
        for row in like_rows:
            if not row.get("species"):
                continue
            n_H = int(float(row.get("n_H") or 0))
            n_e = int(float(row.get("n_e") or 0))
            if n_H == 0 and n_e == 0:
                continue  # Keep non-associating species on exact SRK
            scheme = _infer_scheme(n_H, n_e)
            if scheme is None:
                skipped.append(f"{row['species']}: unsupported (n_H={n_H}, n_e={n_e})")
                continue
            comp = _match_component(row["species"])
            if comp is None:
                skipped.append(f"{row['species']}: not in puredata.json")
                continue
            if comp.cas in constants:
                continue
            assoc_pair = None
            for n in _split_names(row["species"]):
                if n.lower() in assoc_map:
                    assoc_pair = assoc_map[n.lower()]
                    break
            if assoc_pair is None:
                skipped.append(f"{comp.name} ({comp.cas}): no self-association entry")
                continue
            eps, beta = assoc_pair
            entry = {
                "name": comp.name,
                "a0": float(row["a"]),
                "b": float(row["b"]),
                "c1": float(row["c1"]),
                "epsilon": round(eps, 3),
                "beta": beta,
                "scheme": scheme,
                "source": source,
            }
            ok, msg = _validate_cpa(comp, entry)
            if ok:
                constants[comp.cas] = entry
                added.append(f"{comp.cas} {comp.name} ({scheme}): {msg}")
            else:
                skipped.append(f"{comp.name} ({comp.cas}): rejected — {msg}")

    out = {
        "description": (
            "Published simplified CPA (sCPA, Kontogeorgis et al.) pure-component parameters in SI units "
            "(a0 [Pa*m^6/mol^2], b [m^3/mol], c1 [-], epsilon [J/mol], beta [-], and Tc [K] where the "
            "source states the value used in its fit). Non-associating species are omitted so cpaeos "
            "reduces identically to SRK for hydrocarbons."
        ),
        "constants": constants,
    }
    with open(CPA_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {CPA_PATH}: {len(constants)} entries ({len(added)} added)")
    for line in added:
        print(f"  + {line}")
    if skipped:
        print(f"Skipped {len(skipped)} candidates:")
        for line in skipped:
            print(f"  - {line}")


if __name__ == "__main__":
    main()
