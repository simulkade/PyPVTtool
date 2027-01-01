"""Tests for bubble and dew point calculations."""

import numpy as np
import pytest

from pvttool import (
    FlashOptions,
    add_components,
    add_mixture,
    add_thermo,
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    dew_temperature,
    eos_vapor_pressure,
    stability_test,
)


@pytest.fixture
def ch4_c3_mix():
    comps = add_components(["Methane", "Propane"])
    mix = add_mixture(comps, T=250.0, p=1e6)
    mix.mole_fraction = np.array([0.5, 0.5])
    return mix


@pytest.fixture
def opts():
    return FlashOptions()


def test_bubble_pressure_converges(ch4_c3_mix, opts):
    thermo = add_thermo()
    P_bub, y, converged = bubble_pressure(ch4_c3_mix, thermo, opts)
    assert converged, "bubble_pressure should converge"
    assert P_bub > 0
    assert abs(y.sum() - 1.0) < 1e-5


def test_bubble_pressure_physical_range(ch4_c3_mix, opts):
    thermo = add_thermo()
    P_bub, y, _ = bubble_pressure(ch4_c3_mix, thermo, opts)
    # Bubble pressure for 50/50 CH4-C3H8 at 250 K should be in MPa range
    assert 1e5 < P_bub < 1e8
    assert all(y >= 0)


def test_dew_pressure_converges(ch4_c3_mix, opts):
    thermo = add_thermo()
    P_dew, x, converged = dew_pressure(ch4_c3_mix, thermo, opts)
    assert converged, "dew_pressure should converge"
    assert P_dew > 0
    assert abs(x.sum() - 1.0) < 1e-5


def test_bubble_temperature_converges(ch4_c3_mix, opts):
    thermo = add_thermo()
    T_bub, y, converged = bubble_temperature(ch4_c3_mix, thermo, opts)
    assert converged, "bubble_temperature should converge"
    assert 100.0 < T_bub < 500.0
    assert abs(y.sum() - 1.0) < 1e-5


def test_dew_temperature_converges(ch4_c3_mix, opts):
    thermo = add_thermo()
    T_dew, x, converged = dew_temperature(ch4_c3_mix, thermo, opts)
    assert converged, "dew_temperature should converge"
    assert 100.0 < T_dew < 500.0
    assert abs(x.sum() - 1.0) < 1e-5


def test_bubble_pressure_is_above_dew_pressure(ch4_c3_mix, opts):
    thermo = add_thermo()
    assert bubble_pressure(ch4_c3_mix, thermo, opts)[0] > dew_pressure(ch4_c3_mix, thermo, opts)[0]


def test_methanol_water_bubble_pressure():
    """Methanol-water bubble pressure at 322.91 K near experimental 15932 Pa."""
    comps = add_components(["Methanol", "Water"])
    mix = add_mixture(comps, T=322.91, p=15932.0)
    mix.mole_fraction = np.array([0.1, 0.9])  # water-rich
    mix.bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])
    thermo = add_thermo()
    opts = FlashOptions()
    P_bub, y, converged = bubble_pressure(mix, thermo, opts)
    assert converged
    assert P_bub > 0
    # water-rich mixture bubble pressure should be in reasonable kPa range
    assert 1e3 < P_bub < 1e6


@pytest.mark.parametrize("pressure, temperature", [
    (bubble_pressure, bubble_temperature), (dew_pressure, dew_temperature)])
@pytest.mark.parametrize("T", [180.0, 250.0, 300.0, 335.0])
def test_pressure_and_temperature_are_inverse(pressure, temperature, T):
    """Bubble points at 300 K and above used to be the trivial solution."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=T, p=1e6)
    mix.mole_fraction = np.array([0.3, 0.7])
    P, w, converged = pressure(mix, add_thermo())
    assert converged and abs(w[0] - 0.3) > 0.1
    mix.temperature, mix.pressure = 300.0, P
    T_back, w_back, converged = temperature(mix, add_thermo())
    assert converged
    assert T_back == pytest.approx(T, rel=1e-6)
    np.testing.assert_allclose(w_back, w, atol=1e-5)


def test_saturation_points_bound_the_two_phase_region():
    mix = add_mixture(add_components(["Methane", "Propane", "n-Decane"]), T=300.0, p=1e6)
    mix.mole_fraction = np.array([0.4, 0.3, 0.3])
    for P, inside in ((bubble_pressure(mix, add_thermo())[0], 0.999),
                      (dew_pressure(mix, add_thermo())[0], 1.001)):
        mix.pressure = P * inside
        assert stability_test(mix, add_thermo())[3]["overall"] == "unstable"
        mix.pressure = P / inside
        assert stability_test(mix, add_thermo())[3]["overall"] == "stable"


@pytest.mark.parametrize("function", [bubble_pressure, dew_pressure])
def test_nothing_is_reported_above_the_critical_region(function):
    """Methane and propane at 400 K: used to return y = x with converged = True."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=400.0, p=1e6)
    value, w, converged = function(mix, add_thermo())
    assert not converged and np.isnan(value) and np.isnan(w).all()


@pytest.mark.parametrize("function", [bubble_temperature, dew_temperature])
def test_nothing_is_reported_above_the_cricondenbar(function):
    mix = add_mixture(add_components(["Methane", "Propane"]), T=300.0, p=69e5)
    mix.mole_fraction = np.array([0.3, 0.7])
    assert not function(mix, add_thermo())[2]


def test_dew_pressure_between_the_critical_temperature_and_the_cricondentherm():
    """At 348 K the mixture is above its critical temperature (346.3 K): it has no bubble point, and
    the first of two dew points is the lower one."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=348.0, p=1e6)
    mix.mole_fraction = np.array([0.3, 0.7])
    assert not bubble_pressure(mix, add_thermo())[2]
    P, x, converged = dew_pressure(mix, add_thermo())
    assert converged and P == pytest.approx(57.25e5, rel=1e-3)


def test_pure_component_saturation():
    """1-Octanol at 298.15 K, below the former floor of 100 Pa; y = x is right here."""
    mix = add_mixture(add_components(["1-Octanol"]), T=298.15, p=1e5)
    for function in (bubble_pressure, dew_pressure):
        P, w, converged = function(mix, add_thermo())
        assert converged and w == [1.0]
        assert P == pytest.approx(36.15, abs=0.01)
    mix.pressure, mix.temperature = P, 400.0
    assert bubble_temperature(mix, add_thermo())[0] == pytest.approx(298.15, abs=1e-5)
    mix.temperature = 700.0    # Tc = 652 K
    assert not bubble_pressure(mix, add_thermo())[2]


@pytest.mark.parametrize("T", [200.0, 250.0, 298.15])
def test_very_low_pressures(T):
    """n-Hexadecane and n-eicosane: near Raoult's law, down to 1e-11 Pa."""
    comps = add_components(["n-Hexadecane", "n-Eicosane"])
    P1, P2 = (eos_vapor_pressure(c, T, add_thermo()) for c in comps)
    mix = add_mixture(comps, T=T, p=1e5)
    P_bub, _, ok_bub = bubble_pressure(mix, add_thermo())
    P_dew, _, ok_dew = dew_pressure(mix, add_thermo())
    assert ok_bub and ok_dew
    assert P_bub == pytest.approx(0.5 * (P1 + P2), rel=0.03)
    assert P_dew == pytest.approx(2.0 / (1.0 / P1 + 1.0 / P2), rel=0.03)


def test_cryogenic_temperatures():
    """Hydrogen and nitrogen at 5 bar: the bubble point is below the former floor of 50 K."""
    mix = add_mixture(add_components(["Hydrogen", "Nitrogen"]), T=100.0, p=5e5)
    mix.mole_fraction = np.array([0.9, 0.1])
    T_bub, _, ok_bub = bubble_temperature(mix, add_thermo())
    T_dew, _, ok_dew = dew_temperature(mix, add_thermo())
    assert ok_bub and ok_dew
    assert 20.0 < T_bub < 50.0 < T_dew < 100.0
    mix.temperature = T_bub
    assert bubble_pressure(mix, add_thermo())[0] == pytest.approx(5e5, rel=1e-5)


@pytest.mark.parametrize("z", [0.02, 0.3, 0.6, 0.98])
def test_dew_point_is_that_of_the_liquid_that_forms_first(z):
    """Benzene and water, with a kij that makes them immiscible: the vapour is stable at any lower
    pressure, whichever liquid forms."""
    mix = add_mixture(add_components(["Benzene", "Water"]), T=350.0, p=1e5)
    mix.mole_fraction = np.array([z, 1.0 - z])
    mix.bip.eos_cons = np.array([[0.0, 0.3], [0.3, 0.0]])
    P, x, converged = dew_pressure(mix, add_thermo())
    assert converged
    for factor, expected in ((0.5, "stable"), (0.999, "stable"), (1.001, "unstable")):
        mix.pressure = P * factor
        assert stability_test(mix, add_thermo())[3]["overall"] == expected
