"""Tests for the VTPR predictive equation of state."""

import numpy as np
import pytest

from pvttool import (
    Component,
    Mixture,
    ThermoModel,
    bubble_pressure,
    phase_envelope,
    phase_properties,
    pr78eos,
    saturated_liquid_volume,
    volume_shift,
    vtpreos,
)
from pvttool._constants import R
from pvttool.eos import vtpr_model


@pytest.mark.parametrize("name, expected_rho", [
    ("n-Decane", 726.0),
    ("Ethanol", 785.0),
    ("Benzene", 873.0),
])
def test_vtpr_liquid_density_is_accurate(name, expected_rho):
    c = Component.from_database(name)
    mix = Mixture([c], 298.15, 101325.0, [1.0])
    rho_vtpr = phase_properties(mix, ThermoModel(eos=vtpreos), phase="liquid").density
    rho_pr78 = phase_properties(mix, ThermoModel(eos=pr78eos), phase="liquid").density
    rho_yg = c.MW / float(saturated_liquid_volume(c.Tc, c.acentric_factor, 298.15, c.Vc))
    assert rho_vtpr == pytest.approx(expected_rho, rel=0.04)
    assert abs(rho_vtpr - expected_rho) < abs(rho_pr78 - expected_rho)
    assert abs(rho_vtpr - expected_rho) < abs(rho_yg - expected_rho)


@pytest.mark.parametrize("pair, T, P", [
    (["Ethanol", "Water"], 350.0, 2e5),
    (["Methane", "n-Decane"], 310.93, 5e6),
])
def test_vtpr_gibbs_duhem(pair, T, P):
    comps = Component.from_database_array(pair)
    x = np.array([0.35, 0.65])
    dx = 1e-6
    th = ThermoModel(eos=vtpreos, phase="liquid")
    m1 = Mixture(comps, T, P, x + [dx, -dx])
    m2 = Mixture(comps, T, P, x + [-dx, dx])
    dlnphi = (np.log(vtpreos(m1, th).fugacity) - np.log(vtpreos(m2, th).fugacity)) / (2.0 * dx)
    assert abs(float(x @ dlnphi)) < 1e-6


@pytest.mark.parametrize("pair, T, x, expected_kpa, rel", [
    (["Ethanol", "Water"], 351.45, [0.5, 0.5], 95.0, 0.15),
    (["Acetone", "Water"], 323.15, [0.5, 0.5], 63.0, 0.25),
    (["Methane", "n-Decane"], 310.93, [0.3, 0.7], 8100.0, 0.20),
    (["Carbon dioxide", "n-Hexane"], 313.15, [0.5, 0.5], 4500.0, 0.20),
    (["Nitrogen", "Methane"], 120.0, [0.3, 0.7], 1000.0, 0.20),
])
def test_vtpr_vle_bubble_pressure(pair, T, x, expected_kpa, rel):
    mix = Mixture(Component.from_database_array(pair), T, expected_kpa * 1e3, x)
    bub = bubble_pressure(mix, ThermoModel(eos=vtpreos))
    assert bub.converged and bub.P / 1e3 == pytest.approx(expected_kpa, rel=rel)
    assert 0.0 < bub.incipient[0] < 1.0


def test_vtpr_phase_properties_and_no_double_shift():
    comps = Component.from_database_array(["Methane", "Propane", "Carbon dioxide"])
    th = ThermoModel(eos=vtpreos)
    with pytest.raises(ValueError, match="VTPR"):
        volume_shift(comps, th)

    T, P = 250.0, 5e6
    mix = Mixture(comps, T, P, [0.6, 0.3, 0.1])
    with pytest.raises(ValueError, match="VTPR"):
        phase_properties(mix, th, phase="liquid", volume_shift=np.zeros(3))
    p0 = phase_properties(mix, th, phase="liquid")
    h, hp = 0.02, 20.0
    p_t1 = phase_properties(Mixture(comps, T + h, P, mix.mole_fraction), th, phase="liquid")
    p_t2 = phase_properties(Mixture(comps, T - h, P, mix.mole_fraction), th, phase="liquid")
    p_p1 = phase_properties(Mixture(comps, T, P + hp, mix.mole_fraction), th, phase="liquid")
    p_p2 = phase_properties(Mixture(comps, T, P - hp, mix.mole_fraction), th, phase="liquid")

    assert p0.Cp == pytest.approx((p_t1.H - p_t2.H) / (2 * h), rel=1e-5)
    assert p0.S == pytest.approx((p_t1.G - p_t2.G) / (-2 * h), rel=1e-5)
    assert p0.molar_volume == pytest.approx((p_p1.G - p_p2.G) / (2 * hp), rel=1e-5)
    dv_dT = (p_t1.molar_volume - p_t2.molar_volume) / (2 * h)
    dv_dP = (p_p1.molar_volume - p_p2.molar_volume) / (2 * hp)
    assert p0.thermal_expansion == pytest.approx(dv_dT / p0.molar_volume, rel=1e-5)
    assert p0.compressibility == pytest.approx(-dv_dP / p0.molar_volume, rel=1e-5)
    assert p0.joule_thomson == pytest.approx((T * dv_dT - p0.molar_volume) / p0.Cp, rel=1e-4)


@pytest.mark.slow
def test_vtpr_phase_envelope():
    th = ThermoModel(eos=vtpreos)
    env = phase_envelope(Mixture(Component.from_database_array(["Methane", "Propane"]), 250.0, 1e6, [0.7, 0.3]), th)
    assert env.complete and env.critical_point is not None


def test_vtpr_model_dortmund_2():
    eos = vtpr_model("Dortmund 2.0")
    mix = Mixture(Component.from_database_array(["Ethanol", "Water"]), 351.45, 95e3, [0.5, 0.5])
    bub = bubble_pressure(mix, ThermoModel(eos=eos))
    assert bub.converged and 70e3 < bub.P < 120e3 and 0.5 < bub.incipient[0] < 0.8


def test_vtpr_from_critical_fallback():
    c = Component.from_critical("pseudo-decane", 617.7, 2.11e6, 0.489, MW=0.14228)
    mix = Mixture([c], 350.0, 5e5, [1.0])
    res = vtpreos(mix, ThermoModel(eos=vtpreos, phase="liquid"))
    assert 0.0 < res.z_liq <= res.z_vap
    assert res.Z == res.z_liq
    assert np.all(np.isfinite(res.fugacity)) and np.isfinite(res.HR)
    # Without Vc or twu_pr, shift is 0 and Z matches PR78
    p_ref = pr78eos(mix, ThermoModel(eos=pr78eos, phase="liquid"))
    assert res.z_liq == pytest.approx(p_ref.z_liq, rel=1e-12)
    assert res.z_liq * R * 350.0 / 5e5 > 0.0
