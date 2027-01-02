"""Tests for dataclass constructors and database loading."""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    FlashOptions,
    Mixture,
    ThermoModel,
    normalize,
    preos,
)


def test_component_from_database_by_formula():
    comp = Component.from_database("CH4")
    assert comp.name.lower() in ("methane",)
    assert comp.formula == "CH4"
    assert comp.Tc == pytest.approx(190.564, rel=1e-3)
    assert comp.Pc == pytest.approx(4.59e6, rel=1e-2)
    assert comp.acentric_factor == pytest.approx(0.0115, abs=0.002)


def test_component_from_database_by_name():
    comp = Component.from_database("Methane")
    assert comp.formula == "CH4"


def test_component_from_database_case_insensitive():
    comp = Component.from_database("methane")
    assert comp.formula == "CH4"


def test_component_not_found():
    with pytest.raises(KeyError):
        Component.from_database("NotARealComponent_xyz")


def test_from_database_array():
    comps = Component.from_database_array(["Methane", "Ethane"])
    assert len(comps) == 2
    assert comps[0].formula == "CH4"
    assert comps[1].formula == "C2H6"


def test_component_vapor_pressure():
    comp = Component.from_database("Methane")
    psat = comp.vapor_pressure(150.0)
    assert psat > 0
    assert 1e4 < psat < 1e7  # physically plausible range for methane at 150 K


def test_component_cp_ig():
    comp = Component.from_database("Methane")
    cp = comp.cp_ig(300.0)
    assert cp > 0
    assert 20.0 < cp < 100.0  # J/(mol*K), methane ~35 J/(mol*K) at 300 K


def test_bip_initialization():
    bip = BIP(3)
    assert bip.eos_cons.shape == (3, 3)
    assert bip.eos_tdep.shape == (3, 3)
    assert bip.nrtl_cons.shape == (3, 3)
    assert bip.nrtl_alfa.shape == (3, 3)
    assert bip.uniquac_r.shape == (3,)
    assert np.all(bip.eos_cons == 0.0)
    assert np.all(bip.nrtl_cons == 0.0)


def test_mixture_equimolar_default():
    comps = Component.from_database_array(["Methane", "Ethane"])
    mix = Mixture(comps, 300.0, 1e6)
    assert len(mix.components) == 2
    assert mix.mole_fraction.sum() == pytest.approx(1.0)
    assert mix.mole_fraction[0] == pytest.approx(0.5)
    assert mix.bip.eos_cons.shape == (2, 2)


def test_thermo_model_defaults():
    thermo = ThermoModel()
    assert thermo.eos is preos
    assert thermo.mixing_rule == "vdw"
    assert thermo.phase == "liquid"
    assert thermo.compute_fugacity is True
    assert thermo.compute_residuals is True


@pytest.mark.parametrize("bad_rule", [1, 2, 7, "invalid"])
def test_thermo_model_rejects_invalid_mixing_rule(bad_rule):
    with pytest.raises(ValueError, match="mixing_rule"):
        ThermoModel(mixing_rule=bad_rule)


@pytest.mark.parametrize("bad_phase", [1, 2, "gas", "solid"])
def test_thermo_model_rejects_invalid_phase(bad_phase):
    with pytest.raises(ValueError, match="phase"):
        ThermoModel(phase=bad_phase)


def test_flash_options_defaults():
    opts = FlashOptions()
    assert opts.accuracy == pytest.approx(1e-7)
    assert opts.iteration == 100
    assert opts.trivial_solution_max_error == pytest.approx(1e-5)
    assert opts.convergence_max_error == pytest.approx(1e-10)
    assert opts.max_iteration == 50


def test_mixture_takes_a_composition_and_bip():
    comps = Component.from_database_array(["Methane", "Propane"])
    bip = BIP(2)
    bip.eos_cons[0, 1] = bip.eos_cons[1, 0] = 0.01
    z = np.array([0.3, 0.7])
    mix = Mixture(comps, 300.0, 1e6, z, bip)
    assert mix.mole_fraction == pytest.approx([0.3, 0.7])
    assert mix.bip is bip
    mix.mole_fraction[0] = 0.5              # a copy: the caller's array stays
    assert z[0] == 0.3
    assert Mixture(comps, 300.0, 1e6, [1, 0]).mole_fraction.dtype == float


@pytest.mark.parametrize("z, message", [
    ([0.5, 0.3, 0.2], "2 components"), ([1.0], "2 components"), ([[0.5, 0.5]], "2 components"),
    ([1.2, -0.2], "negative"), ([np.nan, 1.0], "finite"), ([30.0, 70.0], "normalize"),
    ([0.0, 0.0], "normalize")])
def test_mixture_rejects_a_wrong_composition(z, message):
    with pytest.raises(ValueError, match=message):
        Mixture(Component.from_database_array(["Methane", "Propane"]), 300.0, 1e6, mole_fraction=z)


def test_mixture_rejects_a_bip_of_another_size():
    with pytest.raises(ValueError, match="3 components"):
        Mixture(Component.from_database_array(["Methane", "Propane"]), 300.0, 1e6, bip=BIP(3))


def test_replace_keeps_the_composition_and_bip():
    """It used to go back to equimolar and zero BIPs without a word."""
    bip = BIP(2)
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), 300.0, 1e6, [0.3, 0.7], bip)
    hot = dataclasses.replace(mix, temperature=350.0)
    assert hot.mole_fraction == pytest.approx([0.3, 0.7])
    assert hot.bip is bip


def test_normalize():
    assert normalize([1, 3]) == pytest.approx([0.25, 0.75])
    assert normalize(np.array([2.0, 2.0])) == pytest.approx([0.5, 0.5])


def test_cp_ig_1_guards_zero_and_large_arguments():
    from pvttool.classes.component import _cp_ig_1

    assert _cp_ig_1(300.0, [20786.0, 0.0, 0.0, 0.0, 0.0]) == pytest.approx(20.786)
    assert _cp_ig_1(300.0, [20786.0, 1000.0, 0.0, 500.0, 0.0]) == pytest.approx(21.786)
    assert _cp_ig_1(1.0, [20786.0, 1000.0, 1000.0, 500.0, 1000.0]) == pytest.approx(20.786)


def test_cp_liq_2_returns_nan_at_and_above_tc():
    ch4 = Component.from_database("Methane")
    assert ch4.cp_liq_eq_num == 2
    assert np.isnan(ch4.cp_liq(ch4.Tc))
    assert np.isnan(ch4.cp_liq(ch4.Tc + 10.0))


def test_from_critical_accepts_vc_tm_dhfus_smiles():
    c = Component.from_critical("Dummy", 500.0, 4e6, 0.25, Vc=2.5e-4, Tm=280.0, dH_fus=12000.0, smiles="CCCC")
    assert c.Vc == pytest.approx(2.5e-4)
    assert c.Zc == pytest.approx(4e6 * 2.5e-4 / (8.31446261815324 * 500.0))
    assert c.Tm == 280.0 and c.dH_fus == 12000.0 and c.smiles == "CCCC"


def test_from_smiles_database_lookup_and_overrides():
    # Exact DB hit.
    eth = Component.from_smiles("CCO")
    assert eth.name == "Ethanol" and eth.cas == "64-17-5"

    # Override Tm / dH_fus on a DB hit.
    eth2 = Component.from_smiles("CCO", Tm=160.0, dH_fus=5000.0)
    assert eth2.name == "Ethanol" and eth2.Tm == 160.0 and eth2.dH_fus == 5000.0

    # Non-canonical SMILES resolved when rdkit is installed.
    pytest.importorskip("rdkit")
    assert Component.from_smiles("OCC").name == "Ethanol"

    with pytest.raises(ValueError, match="empty"):
        Component.from_smiles("  ")
    with pytest.raises(ValueError, match="invalid SMILES"):
        Component.from_smiles("not-a-smiles")
    with pytest.raises(KeyError, match="not found"):
        Component.from_smiles("CCCOCCO", estimate=False)


def test_from_smiles_overrides_on_a_database_compound():
    eth = Component.from_smiles("CCO")
    low = Component.from_smiles("CCO", Tc=500.0)
    assert low.psat_coefs == eth.psat_coefs                          # measured: it stays
    assert low.psat_T_range == [eth.psat_T_range[0], 500.0]          # but ends at Tc
    assert low.dh_vap_T_range[1] == 500.0
    assert Component.from_smiles("CCO", Tc=520.0).psat_T_range == eth.psat_T_range
    with pytest.warns(UserWarning, match="in the database"):
        Component.from_smiles("CCO", Tb=351.4)


def test_from_smiles_synthesizes_lee_kesler_psat_by_default():
    # Non-DB molecule (PCB-153) with supplied critical constants
    smi = "Clc1cc(Cl)c(-c2cc(Cl)c(Cl)cc2Cl)cc1Cl"
    c = Component.from_smiles(smi, Tc=860.0, Pc=1.5e6, acentric_factor=0.65)
    assert np.all(np.isfinite(c.psat_coefs))
    assert c.vapor_pressure(400.0) > 0.0
    assert c.psat_T_range == [430.0, 860.0]

    c_no = Component.from_smiles(smi, Tc=860.0, Pc=1.5e6, acentric_factor=0.65, estimate_psat=False)
    assert np.all(np.isnan(c_no.psat_coefs))


def test_component_groups_and_uniquac_attributes():
    eth = Component.from_database("Ethanol")
    assert "UNIFAC" in eth.groups
    assert eth.uniquac_r > 0.0
    assert eth.uniquac_q > 0.0


def test_results_with_arrays_can_be_compared():
    """A generated ``==`` raised a ValueError for the arrays; results are compared by identity."""
    import pvttool
    from pvttool import activity, flash

    a = np.array([0.5, 0.5])
    for cls, n in ((pvttool.EOSResult, 4), (pvttool.VLEResult, 5), (pvttool.LLEResult, 5),
                   (pvttool.SaturationResult, 4), (flash.VLLEResult, 10), (flash.PhaseEnvelope, 8),
                   (pvttool.PartitionResult, 6), (activity.ActivityLLEResult, 7), (activity.SolidSolubility, 3)):
        r, s = cls(*[a] * n), cls(*[a.copy()] * n)
        assert r == r and r != s and r in [s, r], cls
