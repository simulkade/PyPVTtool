"""The component database: looking components up, and every row's data against each other."""

import dataclasses
import json
import math
import runpy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import pvttool
from pvttool import Component, eos_vapor_pressure
from pvttool._constants import R
from pvttool.eos import cpa_parameters, mathias_copeman, pcsaft_parameters, twu_pr
from pvttool.eos.psrk import POOR_MATHIAS_COPEMAN
from pvttool.eos.vtpr import POOR_TWU_PR

ROOT = Path(pvttool.__file__).parent
DB = json.loads((ROOT / "data" / "puredata.json").read_text())
NAMES = DB["component_name"]

#: The vapour associates, so that Clapeyron's equation with a cubic's volumes gives too much
ASSOCIATING = {
    "Formic acid", "Acetic acid", "Propionic acid", "n-Butyric acid", "Isobutyric acid", "Valeric Acid",
    "Hexanoic Acid", "Acrylic Acid", "Methacrylic Acid", "Hydrogen fluoride",
}


@pytest.fixture(scope="module")
def database():
    return Component.from_database_array(NAMES)


# --- lookup ---

@pytest.mark.parametrize("key", ["Methane", "methane", " METHANE ", "74-82-8", "CH4", "ch4"])
def test_lookup_by_name_cas_and_formula(key):
    c = Component.from_database(key)
    assert (c.name, c.cas) == ("Methane", "74-82-8")


def test_an_ambiguous_formula_lists_its_matches():
    with pytest.raises(ValueError, match="shared by 10 components") as e:
        Component.from_database("C8H16")
    assert all(name in str(e.value) for name, formula in zip(NAMES, DB["component_formula"], strict=True)
               if formula == "C8H16")
    with pytest.raises(ValueError, match="Ethanol, Dimethyl ether"):
        Component.from_database_array(["Water", "C2H6O"])


def test_an_unknown_name_is_a_key_error():
    with pytest.raises(KeyError, match="no-such-thing"):
        Component.from_database("no-such-thing")


def test_changing_a_component_leaves_the_database_alone():
    c = Component.from_database("Propane")
    for coefs in (c.psat_coefs, c.psat_T_range, c.dh_vap_coefs, c.dh_vap_T_range, c.cp_liq_coefs,
                  c.cp_liq_T_range, c.cp_ig_coefs, c.cp_ig_T_range):
        coefs[0] = -1.0
    c = Component.from_database("Propane")
    assert -1.0 not in (c.psat_coefs[0], c.psat_T_range[0], c.dh_vap_coefs[0], c.dh_vap_T_range[0],
                        c.cp_liq_coefs[0], c.cp_liq_T_range[0], c.cp_ig_coefs[0], c.cp_ig_T_range[0])


def test_every_component_but_air_has_its_own_cas_number(database):
    assert [c.name for c in database if not c.cas] == ["Air"]
    assert max(Counter(c.cas for c in database).values()) == 1
    for c in database:
        if c.cas:  # the last digit is a checksum
            digits = [int(d) for d in c.cas.replace("-", "")]
            assert sum(i * d for i, d in enumerate(digits[-2::-1], 1)) % 10 == digits[-1], c.name


def test_mathias_copeman_constants_are_set():
    assert Component.from_database("Benzene").mathias_copeman == mathias_copeman("71-43-2")
    assert Component.from_database("Air").mathias_copeman is None


def test_twu_pr_constants_are_set():
    b = Component.from_database("Benzene")
    t = twu_pr("71-43-2")
    assert t is not None and b.twu_pr == t[:3] and b.volume_translation == t[3]
    assert Component.from_database("Air").twu_pr is None
    assert Component.from_database("1,2-Propylene glycol").twu_pr is None


def test_cpa_parameters_are_set():
    assert Component.from_database("Water").cpa == cpa_parameters("7732-18-5")
    assert Component.from_database("Methane").cpa is None


def test_pcsaft_parameters_are_set():
    assert Component.from_database("Water").pcsaft == pcsaft_parameters("7732-18-5")
    assert Component.from_database("Methane").pcsaft == pcsaft_parameters("74-82-8")
    assert Component.from_database("Air").pcsaft is None


@pytest.mark.slow
def test_poor_twu_pr_constants_are_not_set(database):
    """Poor: more than 20 % off the database's vapour pressure, and worse than PR78's Soave alpha."""
    from pvttool import ThermoModel
    from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha
    from pvttool.eos.pure import _kappa

    poor = set()
    for c in database:
        params = twu_pr(c.cas)
        if params is None:
            assert c.twu_pr is None and c.volume_translation is None
            continue
        T = max(0.6 * c.Tc, c.psat_T_range[0])
        if T >= 0.95 * c.Tc:
            continue
        L, M, N, _ = params

        def eos_twu(mix, th, L=L, M=M, N=N):
            Tc, _, _ = critical_constants(mix)
            return evaluate(mix, th, PR, lambda temp: (temp / Tc) ** (N * (M - 1.0)) * np.exp(L * (1.0 - (temp / Tc) ** (N * M))))

        def eos_pr78(mix, th):
            Tc, _, w = critical_constants(mix)
            return evaluate(mix, th, PR, soave_alpha(_kappa("PR78", w), Tc))

        p_db = c.vapor_pressure(T)
        err_twu = abs(eos_vapor_pressure(c, T, ThermoModel(eos=eos_twu)) / p_db - 1.0)
        err_soave = abs(eos_vapor_pressure(c, T, ThermoModel(eos=eos_pr78)) / p_db - 1.0)
        if err_twu > max(0.2, err_soave):
            poor.add(c.cas)
        assert c.twu_pr == (None if c.cas in poor else params[:3]), c.name
    assert poor == POOR_TWU_PR


@pytest.mark.slow
def test_poor_mathias_copeman_constants_are_not_set(database):
    """Poor: more than 20 % off the database's vapour pressure, and worse than Soave's alpha function."""
    poor = set()
    for c in database:
        constants = mathias_copeman(c.cas)
        if constants is None:
            assert c.mathias_copeman is None
            continue
        T = max(0.6 * c.Tc, c.psat_T_range[0])
        error, error_soave = (
            abs(eos_vapor_pressure(dataclasses.replace(c, mathias_copeman=mc), T) / c.vapor_pressure(T) - 1.0)
            for mc in (constants, None))
        if error > max(0.2, error_soave):
            poor.add(c.cas)
        assert c.mathias_copeman == (None if c.cas in poor else constants), c.name
    assert poor == POOR_MATHIAS_COPEMAN


def test_missing_data_is_nan():
    c = Component.from_database("Tetrahydrofuran")
    assert math.isnan(c.dgf_ig) and c.dhf_ig < 0.0
    assert None not in DB["dh_formation_ig"][:231]


# --- repaired values ---

@pytest.mark.parametrize("name, method, T, expected, rel", [
    ("1-Propanol", "cp_liq", 298.15, 143.9, 0.01),          # CRC Handbook, as is the next one
    ("1-Propanol", "cp_ig", 298.15, 85.6, 0.02),
    ("Argon", "cp_ig", 300.0, 2.5 * R, 1e-3),
    ("Neon", "cp_ig", 300.0, 2.5 * R, 1e-3),
    ("Neon", "cp_liq", 27.0, 38.148, 0.03),                 # NIST WebBook, saturated liquid
    ("Neon", "cp_liq", 35.0, 47.509, 0.03),
    ("Nitrogen", "cp_liq", 100.0, 64.935, 0.03),
    ("Carbon dioxide", "cp_liq", 230.0, 87.886, 0.07),
    ("Carbon dioxide", "cp_liq", 250.0, 93.831, 0.07),
    ("Water", "cp_liq", 500.0, 84.01, 0.01),                # IAPWS-95
    ("Ethanolamine", "vapor_pressure", 443.45, 101325.0, 0.03),  # boiling points: CRC Handbook
    ("Paraldehyde", "vapor_pressure", 397.15, 101325.0, 0.03),
    ("1-Chlorobutane", "vapor_pressure", 351.55, 101325.0, 0.03),
    ("Diphenylamine", "vapor_pressure", 575.15, 101325.0, 0.03),  # CAS Common Chemistry
])
def test_literature_values(name, method, T, expected, rel):
    assert getattr(Component.from_database(name), method)(T) == pytest.approx(expected, rel=rel)


def test_formation_data_of_propanol():
    """ΔG = ΔH - T ΔS, with the entropies of graphite, H2 and O2."""
    c = Component.from_database("1-Propanol")
    dS = c.ds_ig - (3 * 5.74 + 4 * 130.68 + 0.5 * 205.14)
    assert c.dgf_ig == pytest.approx(c.dhf_ig - 298.15 * dS, abs=500.0)
    assert c.dh_comb == pytest.approx(-1845e3, rel=0.002)


def test_dh_vap_at_and_above_the_critical_temperature():
    c = Component.from_database("Ethane")
    assert c.dh_vap(c.Tc) == 0.0
    assert math.isnan(c.dh_vap(c.Tc + 1.0))


# --- every row ---

def test_every_property_is_positive_and_finite_over_its_range(database):
    for c in database:
        for f, (lo, hi) in ((c.vapor_pressure, c.psat_T_range), (c.dh_vap, c.dh_vap_T_range),
                            (c.cp_liq, c.cp_liq_T_range), (c.cp_ig, c.cp_ig_T_range)):
            assert 0.0 < lo <= hi, c.name
            for T in np.linspace(lo, min(hi, 0.999 * c.Tc) if f != c.cp_ig else hi, 9):
                v = f(T)
                assert isinstance(v, float) and math.isfinite(v) and v > 0.0, (c.name, f.__name__, T)


def test_ranges_end_at_or_below_the_critical_temperature(database):
    for c in database:
        for hi in (c.psat_T_range[1], c.dh_vap_T_range[1], c.cp_liq_T_range[1]):
            assert hi <= c.Tc * (1 + 1e-4), c.name


def test_critical_compressibility(database):
    off = {c.name for c in database if abs(c.Pc * c.Vc / (R * c.Tc) / c.Zc - 1.0) > 0.05}
    assert not off


def test_acentric_factor_is_that_of_the_vapour_pressure(database):
    off = {c.name for c in database
           if c.psat_T_range[0] <= 0.7 * c.Tc
           and abs(-math.log10(c.vapor_pressure(0.7 * c.Tc) / c.Pc) - 1.0 - c.acentric_factor) > 0.08}
    assert not off


def _clapeyron(c, T):
    """ΔHvap [J/mol] from the slope of the database's vapour pressure."""
    slope = math.log(c.vapor_pressure(T + 0.01) / c.vapor_pressure(T - 0.01)) / 0.02
    return R * T * T * slope * _delta_z(c, T)


def _delta_z(c, T):
    """Z of the saturated vapour less that of the liquid, by Peng-Robinson at the database's P."""
    w = c.acentric_factor
    m = 0.37464 + (1.54226 - 0.26992 * w) * w
    P = c.vapor_pressure(T)
    A = 0.4572355 * (1 + m * (1 - math.sqrt(T / c.Tc))) ** 2 * (P / c.Pc) * (c.Tc / T) ** 2
    B = 0.0777961 * (P / c.Pc) * (c.Tc / T)
    z = np.roots([1.0, B - 1.0, A - 3 * B * B - 2 * B, B**3 + B * B - A * B])
    z = z[abs(z.imag) < 1e-9].real
    return z.max() - z.min()


def test_enthalpy_of_vaporization_against_clapeyron(database):
    """At 0.7 Tc, next to the normal boiling point, where the vapour pressure is best known."""
    off = {}
    for c in database:
        T = 0.7 * c.Tc
        if T > max(c.psat_T_range[0], c.dh_vap_T_range[0]):
            off[c.name] = c.dh_vap(T) / _clapeyron(c, T) - 1.0
    assert len(off) > 0.98 * len(database)
    wrong = {n: round(d, 3) for n, d in off.items() if abs(d) > 0.14 and n not in ASSOCIATING}
    assert not wrong
    assert all(off[n] < -0.1 for n in ASSOCIATING)
    assert np.median(np.abs(list(off.values()))) < 0.015


@pytest.mark.parametrize("name, Tr, rel", [("Acetaldehyde", 0.85, 0.13), ("Methyl ethyl ether", 0.55, 0.06)])
def test_enthalpy_of_vaporization_away_from_the_boiling_point(name, Tr, rel):
    """These two were 30 % and 19 % off."""
    c = Component.from_database(name)
    assert c.dh_vap(Tr * c.Tc) == pytest.approx(_clapeyron(c, Tr * c.Tc), rel=rel)


@pytest.mark.slow
def test_the_repair_script_finds_nothing_left_to_repair(monkeypatch):
    pytest.importorskip("chemicals")
    script = Path(__file__).parent.parent / "scripts" / "repair_puredata.py"
    monkeypatch.syspath_prepend(str(script.parent))  # as when it is run; it imports melting.py
    repair = runpy.run_path(str(script))
    db = repair["Database"](json.loads(json.dumps(DB)))
    for f in repair["REPAIRS"]:
        f(db)
    assert db.log == [] and db.columns == DB


@pytest.mark.parametrize("name, expected", [
    ("isopropanol", "2-Propanol"), ("butane", "n-Butane"), ("2-butanone", "Methyl ethyl ketone"),
    ("MTBE", "Methyl tert-butyl ether"), ("propan-2-ol", "2-Propanol"), ("CO2", "Carbon dioxide")])
def test_lookup_by_other_names(name, expected):
    assert Component.from_database(name).name == expected


def test_other_names_identify_one_component(database):
    from pvttool.classes.component import _identifiers

    own = {c.name.lower() for c in database}
    formulas = {c.formula.strip().lower() for c in database}
    others = [n for r in _identifiers().values() for n in r["names"]]
    assert len(set(others)) == len(others)
    assert not own & set(others)
    assert not formulas & set(others)


def test_an_unknown_name_suggests_similar_ones():
    with pytest.raises(KeyError, match="Similar: Methane"):
        Component.from_database("Metane")


def test_search():
    assert "2-Propanol" in Component.search("isopropyl alcohol")
    assert Component.search("67-63-0") == ["2-Propanol"]
    assert {"n-Butane", "2-Methylpropane"} <= set(Component.search("C4H10"))
    assert Component.search("no such thing") == []


def test_groups_describe_the_molecule(database):
    """The masses of the UNIFAC groups' atoms: every group table has water, and alkanes by their formula."""
    from pvttool.activity import unifac_parameters

    for c in database:
        for variant, groups in c.groups.items():
            if variant != "E-PPR78":
                assert set(groups) <= set(unifac_parameters(variant).subgroups), (c.name, variant)
    water = Component.from_database("Water")
    assert set(water.groups) == {"UNIFAC", "UNIFAC 2.0", "UNIFAC-LLE", "Dortmund", "Dortmund 2.0",
                                        "NIST", "VTPR", "PSRK", "E-PPR78"}
    ids = json.loads((ROOT / "data" / "identifiers.json").read_text())["components"]
    assert sum("NIST" in r["groups"] for r in ids.values()) >= 400
    assert sum("VTPR" in r["groups"] for r in ids.values()) >= 340
    octane = Component.from_database("n-Octane").groups
    assert octane["UNIFAC"] == octane["Dortmund 2.0"] == {1: 2, 2: 6}
    assert octane["E-PPR78"] == {"CH3": 2, "CH2": 6}


def test_gases_have_psrk_groups():
    for name in ("Methane", "Carbon dioxide", "Nitrogen", "Hydrogen", "Oxygen", "Hydrogen sulfide", "Nitrous oxide"):
        assert sum(Component.from_database(name).groups["PSRK"].values()) == 1


def test_psrk_from_names_alone():
    """CO2 in water at 300 K: 1.0 mol-% needs about 1.7 MPa (Henry's constant 1.67e8 Pa)."""
    from pvttool import Mixture, ThermoModel, bubble_pressure, psrkeos

    mix = Mixture(Component.from_database_array(["CO2", "Water"]), 300.0, 1e5, [0.01, 0.99])
    bub = bubble_pressure(mix, ThermoModel(eos=psrkeos))
    assert bub.converged and bub.P == pytest.approx(1.7e6, rel=0.25) and bub.incipient[0] > 0.99


def test_critical_volume_of_hydrazine():
    c = Component.from_database("Hydrazine")
    assert c.Vc == pytest.approx(96.1e-6) and c.Zc == pytest.approx(0.261, abs=1e-3)


@pytest.mark.parametrize("name, expected_vc_cm3", [
    ("Chloroethane", 198.0),
    ("Cyanogen", 149.0),
    ("Formamide", 125.0),
    ("n-Octadecane", 1189.0),
    ("n-Eicosane", 1325.0),
    ("Phenol", 283.0),
    ("p-Cresol", 349.0),
    ("o-Cresol", 336.0),
    ("N,N-Dimethylaniline", 407.0),
])
def test_repaired_critical_volumes(name, expected_vc_cm3):
    c = Component.from_database(name)
    assert c.Vc * 1e6 == pytest.approx(expected_vc_cm3, rel=0.01)
    assert c.Zc == pytest.approx(c.Pc * c.Vc / (R * c.Tc), rel=1e-6)


@pytest.mark.parametrize("name, tm, hfus", [
    ("Water", 273.15, 6010.0),
    ("Benzene", 278.65, 9870.0),
    ("Naphthalene", 353.35, 19010.0),
    ("Phenol", 314.15, 11510.0),
])
def test_melting_properties_in_database(name, tm, hfus):
    c = Component.from_database(name)
    assert c.Tm == pytest.approx(tm, abs=0.5)
    assert c.dH_fus == pytest.approx(hfus, rel=0.05)


#: Solids that reach 1 atm below their melting point
SUBLIMES = {"Carbon dioxide", "Acetylene", "Sulfur Hexafluoride", "Dodecafluorocyclohexane", "Hexachloroethane",
            "Silane, Tetrafluoro-"}


def test_melting_below_boiling(database):
    """The margin is for the error of the boiling temperature, from the cubic's vapour pressure."""
    Tb = pvttool.boiling_temperature(*(np.array([getattr(c, k) for c in database])
                                       for k in ("Tc", "Pc", "acentric_factor")))
    above = {c.name for c, t in zip(database, Tb) if c.Tm >= t}
    assert above <= SUBLIMES
    assert all(c.Tm < c.Tc for c in database if not math.isnan(c.Tm))


@pytest.mark.parametrize("name, tm", [  # triple points by adiabatic calorimetry
    ("Hydrogen chloride", 159.06), ("3-Methylpentane", 110.25), ("2-Methylpropane", 113.55), ("2-Butanol", 184.70),
    ("Perfluorohexane", 187.46), ("Hexadecafluoroheptane", 221.87), ("Benzaldehyde", 216.02),
    ("Cyclohexanethiol", 189.63), ("sec-Butyl mercaptan", 133.02), ("Methyl isopropyl ether", 127.93),
    ("Trans-Piperylene", 185.71),
])
def test_melting_temperature_is_the_triple_point(name, tm):
    assert Component.from_database(name).Tm == pytest.approx(tm, abs=0.6)


@pytest.mark.parametrize("name", ["Vinylacetylene", "Ethyl isopropyl ether", "Ethyl isopropyl ketone", "2-Heptanol",
                                  "2-Methyloctanoic Acid", "Terephthalic Acid", "Helium-4"])
def test_no_melting_temperature_without_a_credible_source(name):
    c = Component.from_database(name)
    assert math.isnan(c.Tm) and math.isnan(c.solid_fugacity_ratio(0.3 * c.Tc))


def test_melting_data_have_a_source():
    for name, tm, dh, source in zip(NAMES, DB["Tm"], DB["dH_fus"], DB["thermal_source"]):
        keys = [s.split(":")[0] for s in source.split()]
        assert (keys.count("Tm"), keys.count("Hfus")) == (tm is not None, dh is not None), name
        assert "Tm:Joback" not in source


def test_component_solid_fugacity_ratio():
    from pvttool import solid_fugacity_ratio

    nap = Component.from_database("Naphthalene")
    assert nap.solid_fugacity_ratio(298.15) == pytest.approx(
        float(solid_fugacity_ratio(298.15, nap.Tm, nap.dH_fus)), rel=1e-12
    )
    assert nap.solid_fugacity_ratio(nap.Tm + 10.0) == 0.0
