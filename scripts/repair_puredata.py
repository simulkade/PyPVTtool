"""Repair the builtin rows of src/pvttool/data/puredata.json and give them CAS numbers.

Build-time script; it needs the `chemicals` package.  The builtin rows come from a MATLAB file that
is no longer available, so the JSON itself is repaired.  Every repair first checks that its
defect is there, so the script can be run again without effect.  A repaired property is named,
with its source, in the row's ``thermal_source``:

    Perry150, Perry8, Perry100   Perry's Chemical Engineers' Handbook, 8th ed., tables 2-150, 2-8
                                 and 2-153, as given by `chemicals`
    moved                        the value was in the database, in the wrong row or column

Run it before ``scripts/add_chemicals.py``, which writes the other rows:

    python scripts/repair_puredata.py
    python scripts/add_chemicals.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
from chemicals import Hfl, Vc, serialize_formula
from chemicals.heat_capacity import Cp_data_Perry_Table_153_100 as PERRY_CP
from chemicals.identifiers import CAS_from_any, pubchem_db
from chemicals.phase_change import phase_change_data_Perrys2_150 as PERRY_HVAP
from chemicals.vapor_pressure import Psat_data_Perrys2_8 as PERRY_PSAT
from melting import melting_data

from pvttool._constants import R
from pvttool.classes.component import _cp_ig_1, _cp_liq_1, _dh_vap, _vapor_pressure

DB_PATH = pathlib.Path(__file__).parent.parent / "src" / "pvttool" / "data" / "puredata.json"

#: CAS numbers that `chemicals` does not find by our name ("" for a mixture)
CAS = {"1-Pentanal": "110-62-3", "Air": ""}
#: The ΔHvap of rows FIRST..FIRST+N-1 is stored SHIFT rows too early, cyclically.
FIRST, N, SHIFT = 158, 55, 9
#: Largest relative error of a coefficient that was rounded to three digits
ROUNDED = 0.0051


class Database:
    def __init__(self, columns: dict):
        self.columns = columns
        self.log: list[str] = []

    def row(self, name: str) -> int:
        return self.columns["component_name"].index(name)

    def set(self, i: int, source: str, **values) -> None:
        """Store `values` in row i, and `source` ("Property:where from") in its thermal_source."""
        for key, value in values.items():
            self.columns[key][i] = value
        if source:
            prop = source.split(":")[0]
            old = [s for s in self.columns["thermal_source"][i].split() if s.split(":")[0] != prop]
            self.columns["thermal_source"][i] = " ".join([*old, source])
        self.log.append(f"{self.columns['component_name'][i]}: {source or ', '.join(values)}")


def _perry(table, cas, columns):
    """Coefficients and temperature range of a Perry table, or None."""
    if cas not in table.index:
        return None
    r = table.loc[cas]
    values = [float(r[c]) for c in (*columns, "Tmin", "Tmax")]
    return (values[:-2], values[-2:]) if np.all(np.isfinite(values)) else None


def perry_hvap(cas, Tc):
    """ΔHvap of Perry's table 2-150 as database columns, its range ending at or below Tc."""
    c, (lo, hi) = _perry(PERRY_HVAP, cas, ("C1", "C2", "C3", "C4"))
    c = [1000.0 * c[0], *c[1:]]
    return {"dh_vaporization_coefs": c, "dh_vaporization_T_range": [lo, min(hi, Tc)],
            "dh_vaporization_dhv_range": [_dh_vap(lo / Tc, c), 0.0]}


def perry_cp_liq(cas):
    c, rng = _perry(PERRY_CP, cas, "ABCDE")
    return {"liquid_heat_capacity_equation_num": 1, "liquid_heat_capacity_coef": c,
            "liquid_heat_capacity_T_range": rng,
            "liquid_heat_capacity_cp_range": [_cp_liq_1(T, c) for T in rng]}


def perry_psat(cas):
    c, rng = _perry(PERRY_PSAT, cas, ("C1", "C2", "C3", "C4", "C5"))
    return {"vapor_pressure_coefs": c, "vapor_pressure_T_range": rng,
            "vapor_pressure_p_range": [_vapor_pressure(T, c) for T in rng]}


# ---------------------------------------------------------------------------

def add_cas(db: Database) -> None:
    """A `cas` column: from the name, and checked against the formula."""
    if "cas" in db.columns:
        return
    n = len(db.columns["component_name"])
    db.columns["cas"] = [""] * n
    for i, name in enumerate(db.columns["component_name"]):
        if db.columns["data_source"][i] != "builtin":
            continue  # written again, with its CAS number, by add_chemicals.py
        cas = CAS[name] if name in CAS else CAS_from_any(name)
        formula = db.columns["component_formula"][i]
        if cas and serialize_formula(pubchem_db.search_CAS(cas).formula) != serialize_formula(formula):
            raise ValueError(f"{name}: CAS number {cas} has another formula than {formula}")
        db.columns["cas"][i] = cas
    db.log.append("CAS numbers of the builtin rows")


def unrotate_hvap(db: Database) -> None:
    """Rows 158-212 hold the ΔHvap of the row nine further on."""
    c = db.columns
    if c["component_name"][FIRST] != "Ethylamine" or c["component_name"][FIRST + N - 1] != "Bromine":
        raise ValueError("the builtin rows are not in their usual order")
    hi, Tc = c["dh_vaporization_T_range"], c["Tc"]
    rows = range(FIRST, FIRST + N)
    source = [FIRST + (k - SHIFT) % N for k in range(N)]
    if all(abs(hi[i][1] / Tc[i] - 1.0) < 1e-3 for i in rows):
        return
    if not all(abs(hi[j][1] / Tc[i] - 1.0) < 1e-3 for i, j in zip(rows, source)):
        raise ValueError("ΔHvap of rows 158-212 is neither right nor shifted by nine rows")
    keys = ("dh_vaporization_coefs", "dh_vaporization_T_range", "dh_vaporization_dhv_range")
    old = {k: list(c[k]) for k in keys}
    for i, j in zip(rows, source):
        db.set(i, "Hvap:moved", **{k: old[k][j] for k in keys})


def repair_propanol(db: Database) -> None:
    """1-Propanol: its heat capacities and formation data are shifted by one or more columns."""
    i = db.row("1-Propanol")
    c = db.columns
    if c["liquid_heat_capacity_equation_num"][i] != 1:
        db.set(i, "CpL:Perry100", **perry_cp_liq("71-23-8"))
    if c["ideal_gas_heat_capacity_equation_num"][i] != 1:
        # Stored: 61900, 2021.3(0), 1629.3(0), 1.2956, 727.4, in the wrong places and scaled
        coefs, rng = [61900.0, 202130.0, 1629.3, 129560.0, 727.4], [200.0, 1500.0]
        db.set(i, "CpIg:moved", ideal_gas_heat_capacity_equation_num=1,
               ideal_gas_heat_capacity_coefs=coefs, ideal_gas_heat_capacity_T_range=rng,
               ideal_gas_heat_capacity_cp_range=[_cp_ig_1(T, coefs) for T in rng])
    if c["dh_formation_ig"][i] == 10000.0:
        # Stored: -255.2 as the Gibbs energy, -1.599 (e8 J/kmol) as the entropy, 3.2247 (e5
        # J/(kmol K)) as the enthalpy of combustion.  That one is lost; like those of the other
        # alcohols here it is for the liquid, with water as vapour.
        burnt = 3 * -393510.0 + 4 * -241814.0
        db.set(i, "Formation:moved", dh_formation_ig=-255200.0, dg_formation_ig=-159900.0,
               ds_ideal_gas=322.47, dh_combustion=burnt - Hfl("71-23-8"))


def repair_hvap(db: Database) -> None:
    """Ethylene: C1 is zero.  Propylbenzene: the range ends at 0.9 Tc and its upper ΔHvap is
    2.5e11.  Acetaldehyde: 30 % below Clapeyron's equation at 0.85 Tc, Perry's 8th edition 8 %."""
    c = db.columns
    for name, broken in (("Ethylene", lambda i: c["dh_vaporization_coefs"][i][0] == 0.0),
                         ("Propylbenzene", lambda i: c["dh_vaporization_dhv_range"][i][1] > 1e6),
                         ("Acetaldehyde", lambda i: c["dh_vaporization_coefs"][i][1] == 0.62)):
        i = db.row(name)
        if broken(i):
            db.set(i, "Hvap:Perry150", **perry_hvap(c["cas"][i], c["Tc"][i]))


def repair_psat(db: Database) -> None:
    """Methyl ethyl ether: at 160 K, 0.53 Pa instead of 7.9 Pa, and a slope that gives a ΔHvap
    19 % away from the measured one."""
    i = db.row("Methyl ethyl ether")
    if db.columns["vapor_pressure_coefs"][i][0] == 205.79:
        db.set(i, "Psat:Perry8", **perry_psat(db.columns["cas"][i]))


def repair_cp(db: Database) -> None:
    """Neon and argon: DIPPR-107 with C3 = C5 = 0 divides by zero.  Cyanogen: 5 % off the
    value stored for its own lower temperature."""
    c = db.columns
    for name in ("Neon", "Argon"):
        i = db.row(name)
        if c["ideal_gas_heat_capacity_equation_num"][i] == 1:
            db.set(i, "CpIg:5R/2", ideal_gas_heat_capacity_equation_num=2)  # the constant 20.79
    i = db.row("Cyanogen")
    if c["liquid_heat_capacity_coef"][i][1] == -24300.0:
        db.set(i, "CpL:Perry100", **perry_cp_liq(c["cas"][i]))


def restore_digits(db: Database) -> None:
    """Coefficients rounded to three digits, where that changes the property by over 0.5 %.

    The terms of a polynomial in T cancel, so the error can be large (CO2: 37 %)."""
    c = db.columns
    for i, cas in enumerate(c["cas"]):
        if c["data_source"][i] != "builtin":
            continue
        for label, key, table, names, f, new in (
            ("CpL:Perry100", "liquid_heat_capacity_coef", PERRY_CP, "ABCDE", _cp_liq_1, perry_cp_liq),
            ("Psat:Perry8", "vapor_pressure_coefs", PERRY_PSAT, ("C1", "C2", "C3", "C4", "C5"),
             _vapor_pressure, perry_psat),
        ):
            perry = _perry(table, cas, names)
            if perry is None or (label[:3] == "CpL" and c["liquid_heat_capacity_equation_num"][i] != 1):
                continue
            exact, (lo, hi) = perry
            stored = c[key][i]
            if not all(abs(a - b) <= ROUNDED * abs(b) for a, b in zip(stored, exact, strict=True)):
                continue  # other coefficients, not rounded ones
            if max(abs(f(T, stored) / f(T, exact) - 1.0) for T in np.linspace(lo, hi, 21)) > 0.005:
                db.set(i, label, **new(cas))


def repair_critical_volume(db: Database) -> None:
    """Repair corrupted or outdated critical volumes against consensus sources and experimental liquid volumes.

    Hydrazine: 158 cm3/mol (Zc = 0.43) is 4.9 times the liquid's volume at 298 K, where other liquids have
    2.7 to 3.2.  PSRK's table has 96.1 (Zc = 0.26, ratio 3.0).  The remaining nine entries were 12-32 % off
    experimental liquid molar volumes (neon_audit3.md, Finding 2.3).
    """
    c = db.columns
    fixes = (
        ("Hydrazine", "PSRK"),
        ("Chloroethane", "CRC"),
        ("Cyanogen", "CRC"),
        ("Formamide", "PSRK"),
        ("n-Octadecane", "IUPAC"),
        ("n-Eicosane", "CRC"),
        ("Phenol", "CRC"),
        ("p-Cresol", "CRC"),
        ("o-Cresol", "CRC"),
        ("N,N-Dimethylaniline", "CRC"),
    )
    for name, method in fixes:
        i = db.row(name)
        vc = float(Vc(c["cas"][i], method=method))
        if abs(c["Vc"][i] - vc) > 1e-9:
            db.set(i, "", Vc=vc, Zc=c["Pc"][i] * vc / (R * c["Tc"][i]))


def repair_melting_data(db: Database) -> None:
    """``Tm`` [K] and ``dH_fus`` [J/mol] of the builtin rows, from the sources in ``melting.py``."""
    c = db.columns
    for key in ("Tm", "dH_fus"):
        c.setdefault(key, [None] * len(c["component_name"]))
    for i, cas in enumerate(c["cas"]):
        if c["data_source"][i] != "builtin" or not cas:
            continue
        tm, dh, source = melting_data(cas)
        other = [s for s in c["thermal_source"][i].split() if s.split(":")[0] not in ("Tm", "Hfus")]
        source = " ".join([*other, source]).strip()
        if (c["Tm"][i], c["dH_fus"][i], c["thermal_source"][i]) != (tm, dh, source):
            db.set(i, "", Tm=tm, dH_fus=dh, thermal_source=source)


REPAIRS = (add_cas, unrotate_hvap, repair_propanol, repair_hvap, repair_psat, repair_cp, restore_digits,
           repair_critical_volume, repair_melting_data)


def main():
    db = Database(json.loads(DB_PATH.read_text()))
    for repair in REPAIRS:
        repair(db)
    if not db.log:
        print("Nothing to repair.")
        return
    DB_PATH.write_text(json.dumps(db.columns, indent=2) + "\n")
    print("\n".join(db.log))
    print(f"\n{len(db.log)} repairs written to {DB_PATH}")


if __name__ == "__main__":
    main()
