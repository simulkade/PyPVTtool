"""Write tests/data/baseline.json: the values that qsproves and PyUSEtoxGraph take from pvttool.

Run it (``python tests/make_baseline.py``; needs ugropy and chemicals) only when a change to these values is
intended, and say why in the commit.  The file holds its own inputs (critical constants and
groups), so a change to the component database or to ugropy does not show up here.
"""

import json
from pathlib import Path

import numpy as np

from pvttool import (
    UNIFAC_VARIANTS,
    Component,
    boiling_temperature,
    eos_vapor_pressure,
    fugacity_coefficient_infinite_dilution,
    gamma_infinite_many,
    saturation_pressure,
    vaporization_enthalpy,
)
from pvttool.activity.solubility import binary_solubility
from pvttool.eos import mathias_copeman

PATH = Path(__file__).parent / "data" / "baseline.json"
T = 298.15
#: water, wet octanol, dry octanol (mole fractions of water and 1-octanol)
COMPOSITIONS = [[1.0, 0.0], [0.275, 0.725], [0.0, 1.0]]
EOS = ("PR", "PR78", "SRK")
#: a solid's ln fugacity ratio, for the solid-liquid branch of binary_solubility
LN_F = -2.0

SMILES = {
    "Water": "O", "1-Octanol": "CCCCCCCCO", "n-Pentane": "CCCCC", "n-Hexane": "CCCCCC",
    "n-Decane": "CCCCCCCCCC", "n-Hexadecane": "CCCCCCCCCCCCCCCC", "1-Hexene": "C=CCCCC",
    "Cyclohexane": "C1CCCCC1", "Benzene": "c1ccccc1", "Toluene": "Cc1ccccc1",
    "Ethylbenzene": "CCc1ccccc1", "Naphthalene": "c1ccc2ccccc2c1",
    "Phenanthrene": "c1ccc2c(c1)ccc1ccccc12", "Ethanol": "CCO", "1-Butanol": "CCCCO",
    "1-Hexanol": "CCCCCCO", "Phenol": "Oc1ccccc1", "Diethyl ether": "CCOCC",
    "Acetone": "CC(C)=O", "2-Hexanone": "CCCCC(C)=O", "1-Hexanal": "CCCCCC=O",
    "Ethyl acetate": "CCOC(C)=O", "n-Butyl acetate": "CCCCOC(C)=O", "n-Butyric acid": "CCCC(=O)O",
    "Aniline": "Nc1ccccc1", "Chlorobenzene": "Clc1ccccc1", "Trichloromethane": "ClC(Cl)Cl",
    "Tetrachloromethane": "ClC(Cl)(Cl)Cl", "1,2-Dichloropropane": "CC(Cl)CCl",
    "Acetonitrile": "CC#N",
}


def inputs():
    """Critical constants, Mathias-Copeman constants and groups by compound."""
    from chemicals.identifiers import CAS_from_any

    from pvttool.groups import NoGroups, unifac_groups

    out = {}
    for name, smiles in SMILES.items():
        c = Component.from_database(name)
        groups = {}
        for v in UNIFAC_VARIANTS:
            try:
                groups[v] = {str(k): n for k, n in unifac_groups(smiles, v).items()}
            except NoGroups:
                groups[v] = None
        out[name] = {"Tc": c.Tc, "Pc": c.Pc, "omega": c.acentric_factor,
                     "mc": mathias_copeman(CAS_from_any(name)), "groups": groups}
    return out


def _groups(d, variant):
    g = d["groups"][variant]
    return None if g is None else {int(k): n for k, n in g.items()}


def compute(data):
    """The values, as ``{quantity: {key: list}}`` with None for NaN or no value."""
    names = list(data)
    Tc, Pc, w = (np.array([data[n][k] for n in names]) for k in ("Tc", "Pc", "omega"))
    out = {}
    for eos in EOS:
        out[f"p_sat {eos}"] = saturation_pressure(Tc, Pc, w, T, eos)
        out[f"dh_vap {eos}"] = vaporization_enthalpy(Tc, Pc, w, T, eos)[1]
        out[f"t_boil {eos}"] = boiling_temperature(Tc, Pc, w, eos=eos)
    for v in UNIFAC_VARIANTS:
        if any(v not in data[n]["groups"] for n in names):
            continue
        solutes = [_groups(data[n], v) for n in names]
        solvent = [_groups(data["Water"], v), _groups(data["1-Octanol"], v)]
        g, _ = gamma_infinite_many(T, solutes, solvent, COMPOSITIONS, v)
        for j, phase in enumerate(("water", "wet octanol", "dry octanol")):
            out[f"ln_gamma_inf {v} {phase}"] = np.log(g[:, j])
    solutes = [_groups(data[n], "UNIFAC 2.0") for n in names]
    for tag, ln_f in (("liquid", 0.0), ("solid", LN_F)):
        x = [np.nan if g is None or n == "Water"
             else binary_solubility(T, g, solutes[0], "UNIFAC 2.0", ln_f).x1
             for n, g in zip(names, solutes)]
        out[f"x_water {tag}"] = np.array(x)
    comps = [Component.from_critical(n, d["Tc"], d["Pc"], d["omega"],
                                     mathias_copeman=d["mc"] and tuple(d["mc"]),
                                     groups={"PSRK": _groups(d, "PSRK")})
             for n, d in data.items()]
    water, octanol = comps[:2]
    out["p_sat PSRK"] = np.array([eos_vapor_pressure(c, T) for c in comps])
    ok = [c.groups["PSRK"] is not None for c in comps]
    for phase, solvent, x in (("water", [water], [1.0]),
                              ("wet octanol", [water, octanol], COMPOSITIONS[1])):
        out[f"ln_phi_inf PSRK {phase}"] = np.array(
            [np.log(fugacity_coefficient_infinite_dilution(c, solvent, x, T)) if k else np.nan
             for c, k in zip(comps, ok)])
    return {k: [float(f) if np.isfinite(f) else None for f in v] for k, v in out.items()}


if __name__ == "__main__":
    data = inputs()
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps({"inputs": data, "values": compute(data)}, indent=1) + "\n")
    print(f"wrote {PATH}")
