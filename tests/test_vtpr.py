"""Tests for the VTPR predictive equation of state."""

import numpy as np
import pytest

from pvttool import (
    Component,
    ThermoModel,
    add_components,
    add_mixture,
    bubble_pressure,
    phase_envelope,
    phase_properties,
    pr78eos,
    saturated_liquid_volume,
    volume_shift,
    vtpr_model,
    vtpreos,
)
from pvttool._constants import R


@pytest.mark.parametrize("name, expected_rho", [
    ("n-Decane", 726.0),
    ("Ethanol", 785.0),
    ("Benzene", 873.0),
])
def test_vtpr_liquid_density_is_accurate(name, expected_rho):
    c = Component.from_database(name)
    mix = add_mixture([c], 298.15, 101325.0, [1.0])
    rho_vtpr = phase_properties(mix, ThermoModel(eos=vtpreos), phase=1).density
    rho_pr78 = phase_properties(mix, ThermoModel(eos=pr78eos), phase=1).density
    rho_yg = c.MW / float(saturated_liquid_volume(c.Tc, c.acentric_factor, 298.15, c.Vc))
    assert rho_vtpr == pytest.approx(expected_rho, rel=0.04)
    assert abs(rho_vtpr - expected_rho) < abs(rho_pr78 - expected_rho)
    assert abs(rho_vtpr - expected_rho) < abs(rho_yg - expected_rho)


@pytest.mark.parametrize("pair, T, P", [
    (["Ethanol", "Water"], 350.0, 2e5),
    (["Methane", "n-Decane"], 310.93, 5e6),
])
def test_vtpr_gibbs_duhem(pair, T, P):
    comps = add_components(pair)
    x = np.array([0.35, 0.65])
    dx = 1e-6
    th = ThermoModel(eos=vtpreos, phase=1)
    m1 = add_mixture(comps, T, P, x + [dx, -dx])
    m2 = add_mixture(comps, T, P, x + [-dx, dx])
    dlnphi = (np.log(vtpreos(m1, th)[2]) - np.log(vtpreos(m2, th)[2])) / (2.0 * dx)
    assert abs(float(x @ dlnphi)) < 1e-6


@pytest.mark.parametrize("pair, T, x, expected_kpa, rel", [
    (["Ethanol", "Water"], 351.45, [0.5, 0.5], 95.0, 0.15),
    (["Acetone", "Water"], 323.15, [0.5, 0.5], 63.0, 0.25),
    (["Methane", "n-Decane"], 310.93, [0.3, 0.7], 8100.0, 0.20),
    (["Carbon dioxide", "n-Hexane"], 313.15, [0.5, 0.5], 4500.0, 0.20),
    (["Nitrogen", "Methane"], 120.0, [0.3, 0.7], 1000.0, 0.20),
])
def test_vtpr_vle_bubble_pressure(pair, T, x, expected_kpa, rel):
    mix = add_mixture(add_components(pair), T, expected_kpa * 1e3, x)
    P, y, ok = bubble_pressure(mix, ThermoModel(eos=vtpreos))
    assert ok and P / 1e3 == pytest.approx(expected_kpa, rel=rel)
    assert 0.0 < y[0] < 1.0


def test_vtpr_phase_properties_and_no_double_shift():
    comps = add_components(["Methane", "Propane", "Carbon dioxide"])
    th = ThermoModel(eos=vtpreos)
    shift = volume_shift(comps, th)
    assert shift.shape == (3,)
    # vtpreos already translates volumes, so the residual shift vs Yamada-Gunn is small
    np.testing.assert_allclose(shift, 0.0, atol=15e-6)

    T, P = 250.0, 5e6
    mix = add_mixture(comps, T, P, [0.6, 0.3, 0.1])
    p0 = phase_properties(mix, th, phase=1)
    h, hp = 0.02, 20.0
    p_t1 = phase_properties(add_mixture(comps, T + h, P, mix.mole_fraction), th, phase=1)
    p_t2 = phase_properties(add_mixture(comps, T - h, P, mix.mole_fraction), th, phase=1)
    p_p1 = phase_properties(add_mixture(comps, T, P + hp, mix.mole_fraction), th, phase=1)
    p_p2 = phase_properties(add_mixture(comps, T, P - hp, mix.mole_fraction), th, phase=1)

    assert p0.Cp == pytest.approx((p_t1.H - p_t2.H) / (2 * h), rel=1e-5)
    assert p0.S == pytest.approx((p_t1.G - p_t2.G) / (-2 * h), rel=1e-5)
    assert p0.molar_volume == pytest.approx((p_p1.G - p_p2.G) / (2 * hp), rel=1e-5)
    dv_dT = (p_t1.molar_volume - p_t2.molar_volume) / (2 * h)
    dv_dP = (p_p1.molar_volume - p_p2.molar_volume) / (2 * hp)
    assert p0.thermal_expansion == pytest.approx(dv_dT / p0.molar_volume, rel=1e-5)
    assert p0.compressibility == pytest.approx(-dv_dP / p0.molar_volume, rel=1e-5)
    assert p0.joule_thomson == pytest.approx((T * dv_dT - p0.molar_volume) / p0.Cp, rel=1e-4)

    env = phase_envelope(add_mixture(add_components(["Methane", "Propane"]), 250.0, 1e6, [0.7, 0.3]), th)
    assert env.complete and env.critical_point is not None


def test_vtpr_model_dortmund_2():
    eos = vtpr_model("Dortmund 2.0")
    mix = add_mixture(add_components(["Ethanol", "Water"]), 351.45, 95e3, [0.5, 0.5])
    P, y, ok = bubble_pressure(mix, ThermoModel(eos=eos))
    assert ok and 70e3 < P < 120e3 and 0.5 < y[0] < 0.8


def test_vtpr_from_critical_fallback():
    c = Component.from_critical("pseudo-decane", 617.7, 2.11e6, 0.489, MW=0.14228)
    mix = add_mixture([c], 350.0, 5e5, [1.0])
    z_l, z_v, phi, hr, props = vtpreos(mix, ThermoModel(eos=vtpreos, phase=1))
    assert 0.0 < z_l <= z_v
    assert np.all(np.isfinite(phi)) and np.isfinite(hr)
    # Without Vc or twu_pr, shift is 0 and Z matches PR78
    p_ref = pr78eos(mix, ThermoModel(eos=pr78eos, phase=1))
    assert z_l == pytest.approx(p_ref[0], rel=1e-12)
    assert z_l * R * 350.0 / 5e5 > 0.0
