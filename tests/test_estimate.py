"""Groups and properties from a SMILES string."""

import numpy as np
import pytest
from scipy.optimize import brentq

from pvttool import (Component, ThermoModel, add_components, add_mixture, bubble_pressure, gamma_infinite, gamma_phi,
                     unifac)
from pvttool.classes.component import _identifiers

pytest.importorskip("ugropy")
from pvttool.groups import NoGroups, estimate_component, unifac_groups  # noqa: E402


@pytest.mark.parametrize("smiles, groups", [     # the published assignments (DDBST)
    ("CCC(=O)C", {1: 1, 2: 1, 18: 1}),           # 2-butanone: CH3CO, not CH2CO
    ("CCC(=O)CC", {1: 2, 2: 1, 19: 1}),          # 3-pentanone has no CH3CO
    ("CCCOC", {1: 1, 2: 2, 24: 1}),              # methyl propyl ether: CH3O
    ("CCOC(C)C", {1: 3, 3: 1, 25: 1}),           # ethyl isopropyl ether: CH2O
    ("CCCSC", {1: 1, 2: 2, 102: 1}),             # methyl propyl sulfide: CH3S
    ("C1CCOC1", {2: 3, 27: 1}),                  # tetrahydrofuran
    ("CO[Si](CCCN)(OC)OC", {2: 2, 24: 3, 29: 1, 81: 1}),
])
def test_of_equally_small_decompositions_the_published_one_is_taken(smiles, groups):
    assert unifac_groups(smiles) == groups


def test_butanone_in_water():
    """Measured: about 25 to 30.  With CH2CO, which came first before, it is 55."""
    assert gamma_infinite(298.15, unifac_groups("CCC(=O)C"), [{16: 1}]) == pytest.approx(32.0, rel=0.01)


@pytest.mark.slow
def test_unifac_groups_gives_the_groups_of_the_database():
    """The database has DDBST's published assignments.  Three Dortmund ones of ring ethers differ in all of it:
    ethylene oxide, paraldehyde and 1,4-dioxane."""
    records = [(c, r) for c, r in _identifiers().items() if c not in ("75-21-8", "123-63-7", "123-91-1")][::12]
    compared = 0
    for cas, r in records:
        for variant in ("UNIFAC", "Dortmund"):
            stored = Component.from_database(cas).unifac_groups.get(variant)
            if stored:
                compared += 1
                assert unifac_groups(r["smiles"], variant) == stored, (r["smiles"], variant)
    assert compared > 50


@pytest.mark.parametrize("name, Tb", [("n-Heptane", 371.6), ("Toluene", 383.8), ("2-Butanone", 352.7),
                                      ("Ethyl acetate", 350.2)])
def test_estimates_against_the_database(name, Tb):
    c = Component.from_database(name)
    e = estimate_component(c.smiles, Tb=Tb)
    assert e.formula == c.formula or len(e.formula) == len(c.formula)
    for key, rel in (("MW", 1e-3), ("Tc", 0.02), ("Pc", 0.05), ("Vc", 0.05), ("Zc", 0.06)):
        assert getattr(e, key) == pytest.approx(getattr(c, key), rel=rel), key
    assert e.acentric_factor == pytest.approx(c.acentric_factor, abs=0.03)
    assert e.vapor_pressure(Tb) == pytest.approx(101325.0, rel=1e-9)
    assert e.vapor_pressure(298.15) == pytest.approx(c.vapor_pressure(298.15), rel=0.1)
    assert e.dh_vap(Tb) == pytest.approx(c.dh_vap(Tb), rel=0.06)
    assert e.cp_ig(400.0) == pytest.approx(c.cp_ig(400.0), rel=0.03)
    assert e.dhf_ig == pytest.approx(c.dhf_ig, abs=1e4)
    assert e.unifac_groups["UNIFAC"] == c.unifac_groups["UNIFAC"]
    assert np.isnan(e.cp_liq(300.0))


def test_the_boiling_point_is_estimated_if_not_given():
    e = estimate_component("CCCCCCC", "heptane")
    assert e.name == "heptane"
    assert e.vapor_pressure(371.6) == pytest.approx(101325.0, rel=0.5)


def test_an_estimated_component_in_a_mixture():
    water = add_components(["Water"])[0]
    ether = estimate_component("CCCOCCO", Tb=424.5)         # 2-propoxyethanol, not in the database
    mix = add_mixture([ether, water], 350.0, 1e5, [0.2, 0.8])
    P, y, ok = bubble_pressure(mix, ThermoModel(eos=gamma_phi, activity_model=unifac))
    assert ok and water.vapor_pressure(350.0) * 0.8 < P < 1e5 and y[0] < 0.2


def test_molecules_the_method_does_not_cover():
    with pytest.raises(NoGroups, match="do not cover"):
        estimate_component("C")
    with pytest.raises(NoGroups, match="cannot fragment"):
        estimate_component("not a smiles")
    with pytest.raises(NoGroups, match="plausible"):
        estimate_component("C" * 90)


@pytest.mark.parametrize("Tb", [0.0, -100.0, np.nan, np.inf])
def test_invalid_boiling_point_raises_value_error(Tb):
    with pytest.raises(ValueError, match="Tb must be a positive finite temperature"):
        estimate_component("CCCCCCC", Tb=Tb)


@pytest.mark.parametrize("n", [30, 40, 60])
def test_large_alkanes_past_joback_turnaround_raise_no_groups(n):
    with pytest.raises(NoGroups, match="plausible"):
        estimate_component("C" * n)


def test_tiebreak_supports_multiple_solutions():
    import ugropy
    from pvttool.groups import _solver

    result = ugropy.unifac.get_groups(
        "CCC(=O)C", "smiles", solver=_solver("unifac"), search_multiple_solutions=True
    )
    assert len(result) == 2
    assert result[0].subgroups_num == {1: 1, 2: 1, 18: 1}
    assert result[1].subgroups_num == {1: 2, 19: 1}


def test_raw_groups_caches_by_ugropy_model():
    from pvttool.groups import _groups, _raw_groups

    _groups.cache_clear()
    _raw_groups.cache_clear()
    for variant in ("UNIFAC", "UNIFAC 2.0", "UNIFAC-LLE"):
        try:
            unifac_groups("CCCOCCO", variant)
        except NoGroups:
            pass
    info = _raw_groups.cache_info()
    assert info.misses == 1 and info.hits == 2
    for variant in ("Dortmund", "Dortmund 2.0"):
        unifac_groups("CCCOCCO", variant)
    info = _raw_groups.cache_info()
    assert info.misses == 2 and info.hits == 3


def test_from_smiles_fallback_and_external_constants():
    # Fallback to estimate_component with Tm / dH_fus passed through.
    c = Component.from_smiles("CCCOCCO", name="2-propoxyethanol", Tb=424.5, Tm=200.0, dH_fus=9000.0)
    assert c.name == "2-propoxyethanol" and c.Tm == 200.0 and c.dH_fus == 9000.0
    assert "UNIFAC" in c.unifac_groups

    # External critical constants bypass Joback (e.g. C30, which Joback rejects).
    c30 = Component.from_smiles(
        "C" * 30, name="n-triacontane",
        Tc=843.0, Pc=8.0e5, acentric_factor=1.28, Tm=339.0, dH_fus=69000.0,
    )
    assert c30.name == "n-triacontane" and c30.Tc == 843.0 and c30.Tm == 339.0 and c30.dH_fus == 69000.0
    assert c30.unifac_groups["UNIFAC"] == {1: 2, 2: 28}

    # The average molar mass, not that of the lightest isotopes (DDT: 351.91)
    ddt = Component.from_smiles("Clc1ccc(cc1)C(c1ccc(Cl)cc1)C(Cl)(Cl)Cl", Tc=830.0, Pc=2.2e6, acentric_factor=0.6)
    assert ddt.MW == pytest.approx(0.35449, abs=1e-5)


def test_estimate_component_validates_tm_and_dh_fus():
    with pytest.raises(ValueError, match="Tm"):
        estimate_component("CCCCCCC", Tm=-10.0)
    with pytest.raises(ValueError, match="dH_fus"):
        estimate_component("CCCCCCC", dH_fus=-100.0)


def test_given_critical_constants_are_used_in_the_whole_estimate():
    """Tc = 650 K used to leave the vapour pressure of the estimated 613 K: 3.38 MPa at 649 K, above Pc."""
    c = Component.from_smiles("CCCCCCCOCCC", Tc=650.0)
    assert c.Tc == 650.0 and c.psat_T_range[1] == 650.0
    assert c.vapor_pressure(c.Tc) == pytest.approx(c.Pc, rel=1e-3)
    assert c.dh_vap(c.Tc) == 0.0
    estimate = Component.from_smiles("CCCCCCCOCCC")
    # The boiling point is the same: the acentric factor follows from it
    Tb = [brentq(lambda T: k.vapor_pressure(T) - 101325.0, 300.0, 600.0) for k in (c, estimate)]
    assert Tb[0] == pytest.approx(Tb[1], rel=1e-6)
    c = Component.from_smiles("CCCCCCCOCCC", Pc=2.2e6, acentric_factor=0.5, Vc=6e-4, MW=0.16)
    assert (c.Pc, c.acentric_factor, c.Vc, c.MW) == (2.2e6, 0.5, 6e-4, 0.16)
    assert c.vapor_pressure(0.7 * c.Tc) == pytest.approx(10**-1.5 * c.Pc, rel=1e-3)
    with pytest.raises(ValueError, match="Pc"):
        estimate_component("CCCCCCC", Pc=-1.0)


def test_from_smiles_says_where_tb_is_not_used():
    with pytest.warns(UserWarning, match="Tb is not used"):
        Component.from_smiles("C" * 30, Tb=722.0, Tc=843.0, Pc=8.0e5, acentric_factor=1.28)
