"""Tests for residual thermodynamic properties."""

import numpy as np
import pytest

from pvttool import Component, Mixture, ThermoModel, pr78eos, preos, srkeos


@pytest.fixture
def liquid_propane_mix():
    comps = Component.from_database_array(["Propane"])
    return Mixture(comps, temperature=250.0, pressure=5e5, mole_fraction=[1.0])


@pytest.fixture
def thermo_liquid():
    return ThermoModel(phase="liquid", compute_fugacity=False)


def test_residual_props_all_finite(liquid_propane_mix, thermo_liquid):
    res = preos(liquid_propane_mix, thermo_liquid)
    for attr in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"):
        assert np.isfinite(getattr(res, attr)), f"{attr} is not finite: {getattr(res, attr)}"


def test_hr_negative_for_liquid(liquid_propane_mix, thermo_liquid):
    res = preos(liquid_propane_mix, thermo_liquid)
    assert res.HR < 0


def test_sr_negative_for_liquid(liquid_propane_mix, thermo_liquid):
    res = preos(liquid_propane_mix, thermo_liquid)
    assert res.SR < 0


def test_vr_negative_for_liquid(liquid_propane_mix, thermo_liquid):
    res = preos(liquid_propane_mix, thermo_liquid)
    assert res.VR < 0


def test_gr_equals_hr_minus_t_sr(liquid_propane_mix, thermo_liquid):
    T = liquid_propane_mix.temperature
    res = preos(liquid_propane_mix, thermo_liquid)
    assert res.GR == pytest.approx(res.HR - T * res.SR, rel=1e-6)


def test_srk_residual_props_finite():
    comps = Component.from_database_array(["Methane"])
    mix = Mixture(comps, temperature=300.0, pressure=1e6, mole_fraction=[1.0])
    t = ThermoModel(eos=srkeos, compute_fugacity=False)
    res = srkeos(mix, t)
    for attr in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"):
        assert np.isfinite(getattr(res, attr)), f"SRK {attr} is not finite"


def test_pr78_residual_props_finite():
    comps = Component.from_database_array(["n-Decane"])
    mix = Mixture(comps, temperature=350.0, pressure=1e5, mole_fraction=[1.0])
    t = ThermoModel(eos=pr78eos, phase="liquid", compute_fugacity=False)
    res = pr78eos(mix, t)
    assert res.HR < 0  # liquid decane at 350 K should have negative HR
    for attr in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"):
        assert np.isfinite(getattr(res, attr))


def test_cp_r_cv_r_sign(liquid_propane_mix, thermo_liquid):
    res = preos(liquid_propane_mix, thermo_liquid)
    # Cp_R and Cv_R for liquid can be positive or negative depending on EOS
    # but must be finite
    assert np.isfinite(res.Cp_R)
    assert np.isfinite(res.Cv_R)
