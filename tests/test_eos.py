"""Tests for EOS Z-factors and basic properties."""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    Component,
    EOSResult,
    Mixture,
    ThermoModel,
    pr78eos,
    preos,
    srkeos,
)
from pvttool.eos._cubic import polish


@pytest.fixture
def pure_methane_mix():
    comps = Component.from_database_array(["Methane"])
    return Mixture(comps, temperature=300.0, pressure=1e6, mole_fraction=[1.0])


@pytest.fixture
def thermo_no_fug():
    return ThermoModel(compute_fugacity=False)


def test_preos_z_factors_pure_methane(pure_methane_mix, thermo_no_fug):
    res = preos(pure_methane_mix, thermo_no_fug)
    assert isinstance(res, EOSResult)
    assert res.z_vap > 0.9, "vapor Z should be near 1 for methane at 300 K, 1 MPa"
    assert res.z_liq > 0
    assert res.z_vap >= res.z_liq  # vapor Z >= liquid Z
    assert res.Z == res.z_liq
    assert np.all(res.fugacity == 0.0)


def test_eos_result_frozen_and_switches(pure_methane_mix):
    th = ThermoModel(phase="vapor", compute_fugacity=True, compute_residuals=False)
    res = preos(pure_methane_mix, th)
    assert res.Z == res.z_vap
    assert res.fugacity[0] > 0.0
    for attr in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"):
        assert np.isnan(getattr(res, attr))
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.Z = 1.0


def test_preos_vapor_z_supercritical_range(pure_methane_mix, thermo_no_fug):
    res = preos(pure_methane_mix, thermo_no_fug)
    # At 300 K, 1 MPa methane is supercritical gas → Z in (0.95, 1.0)
    assert 0.95 < res.z_vap < 1.0


def test_srkeos_z_factors(pure_methane_mix, thermo_no_fug):
    t = ThermoModel(eos=srkeos, compute_fugacity=False)
    res = srkeos(pure_methane_mix, t)
    assert res.z_vap > 0.9


def test_pr78eos_matches_preos_low_omega(pure_methane_mix, thermo_no_fug):
    """PR78 should equal PREOS for omega <= 0.491 (methane omega ~ 0.011)."""
    r_pr = preos(pure_methane_mix, thermo_no_fug)
    r_78 = pr78eos(pure_methane_mix, thermo_no_fug)
    assert r_pr.z_liq == pytest.approx(r_78.z_liq, rel=1e-4)
    assert r_pr.z_vap == pytest.approx(r_78.z_vap, rel=1e-4)


def test_preos_fugacity_coefficients(pure_methane_mix):
    thermo = ThermoModel(phase="vapor")
    res = preos(pure_methane_mix, thermo)
    assert len(res.fugacity) == 1
    assert res.fugacity[0] == pytest.approx(0.968, abs=0.02)  # near ideal gas


def test_preos_residual_enthalpy_negative_liquid():
    """Residual enthalpy of liquid should be negative (more ordered than ideal)."""
    comps = Component.from_database_array(["Propane"])
    mix = Mixture(comps, temperature=250.0, pressure=5e5, mole_fraction=[1.0])
    thermo = ThermoModel(phase="liquid", compute_fugacity=False)
    res = preos(mix, thermo)
    assert res.HR < 0, "Liquid residual enthalpy should be negative"
    assert res.SR < 0, "Liquid residual entropy should be negative"
    assert res.VR < 0, "Liquid residual volume should be negative"


def test_preos_residual_props_finite():
    comps = Component.from_database_array(["Methane"])
    mix = Mixture(comps, temperature=300.0, pressure=1e6, mole_fraction=[1.0])
    thermo = ThermoModel(compute_fugacity=False)
    res = preos(mix, thermo)
    for attr in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R"):
        assert np.isfinite(getattr(res, attr))


def test_binary_mixture_preos():
    comps = Component.from_database_array(["Methane", "Ethane"])
    mix = Mixture(comps, temperature=250.0, pressure=2e6, mole_fraction=[0.6, 0.4])
    thermo = ThermoModel(phase="vapor", compute_fugacity=True)
    res = preos(mix, thermo)
    assert len(res.fugacity) == 2
    assert all(res.fugacity > 0)
    assert all(np.isfinite(res.fugacity))


def test_polish_keeps_a_root_where_the_slope_is_zero():
    """(Z - 1)^3: used to divide by zero."""
    assert polish(1.0, -3.0, 3.0, -1.0) == 1.0
