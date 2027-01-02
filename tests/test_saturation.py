"""Tests for bubble and dew point calculations."""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    Component,
    FlashOptions,
    Mixture,
    SaturationResult,
    ThermoModel,
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    dew_temperature,
    eos_vapor_pressure,
    stability_test,
)


@pytest.fixture
def ch4_c3_mix():
    comps = Component.from_database_array(["Methane", "Propane"])
    return Mixture(comps, temperature=250.0, pressure=1e6, mole_fraction=[0.5, 0.5])


@pytest.fixture
def opts():
    return FlashOptions()


def test_bubble_pressure_converges(ch4_c3_mix, opts):
    res = bubble_pressure(ch4_c3_mix, ThermoModel(), opts)
    assert isinstance(res, SaturationResult)
    assert res.converged, "bubble_pressure should converge"
    assert res.T == ch4_c3_mix.temperature
    assert res.P > 0
    assert abs(res.incipient.sum() - 1.0) < 1e-5
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.P = 1.0


def test_bubble_pressure_physical_range(ch4_c3_mix, opts):
    res = bubble_pressure(ch4_c3_mix, ThermoModel(), opts)
    # Bubble pressure for 50/50 CH4-C3H8 at 250 K should be in MPa range
    assert 1e5 < res.P < 1e8
    assert all(res.incipient >= 0)


def test_dew_pressure_converges(ch4_c3_mix, opts):
    res = dew_pressure(ch4_c3_mix, ThermoModel(), opts)
    assert res.converged, "dew_pressure should converge"
    assert res.P > 0
    assert abs(res.incipient.sum() - 1.0) < 1e-5


def test_bubble_temperature_converges(ch4_c3_mix, opts):
    res = bubble_temperature(ch4_c3_mix, ThermoModel(), opts)
    assert res.converged, "bubble_temperature should converge"
    assert res.P == ch4_c3_mix.pressure
    assert 100.0 < res.T < 500.0
    assert abs(res.incipient.sum() - 1.0) < 1e-5


def test_dew_temperature_converges(ch4_c3_mix, opts):
    res = dew_temperature(ch4_c3_mix, ThermoModel(), opts)
    assert res.converged, "dew_temperature should converge"
    assert 100.0 < res.T < 500.0
    assert abs(res.incipient.sum() - 1.0) < 1e-5


def test_bubble_pressure_is_above_dew_pressure(ch4_c3_mix, opts):
    th = ThermoModel()
    assert bubble_pressure(ch4_c3_mix, th, opts).P > dew_pressure(ch4_c3_mix, th, opts).P


def test_methanol_water_bubble_pressure():
    """Methanol-water bubble pressure at 322.91 K near experimental 15932 Pa."""
    comps = Component.from_database_array(["Methanol", "Water"])
    mix = Mixture(comps, temperature=322.91, pressure=15932.0, mole_fraction=[0.1, 0.9])
    mix.bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])
    res = bubble_pressure(mix, ThermoModel(), FlashOptions())
    assert res.converged
    assert res.P > 0
    assert 1e3 < res.P < 1e6


@pytest.mark.parametrize("pressure, temperature", [
    (bubble_pressure, bubble_temperature), (dew_pressure, dew_temperature)])
@pytest.mark.parametrize("T", [180.0, 250.0, 300.0, 335.0])
def test_pressure_and_temperature_are_inverse(pressure, temperature, T):
    """Bubble points at 300 K and above used to be the trivial solution."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=T, pressure=1e6,
                  mole_fraction=[0.3, 0.7])
    res_p = pressure(mix, ThermoModel())
    assert res_p.converged and abs(res_p.incipient[0] - 0.3) > 0.1
    mix.temperature, mix.pressure = 300.0, res_p.P
    res_t = temperature(mix, ThermoModel())
    assert res_t.converged
    assert res_t.T == pytest.approx(T, rel=1e-6)
    np.testing.assert_allclose(res_t.incipient, res_p.incipient, atol=1e-5)


def test_saturation_points_bound_the_two_phase_region():
    mix = Mixture(Component.from_database_array(["Methane", "Propane", "n-Decane"]), temperature=300.0,
                  pressure=1e6, mole_fraction=[0.4, 0.3, 0.3])
    for P, inside in ((bubble_pressure(mix, ThermoModel()).P, 0.999),
                      (dew_pressure(mix, ThermoModel()).P, 1.001)):
        mix.pressure = P * inside
        assert stability_test(mix, ThermoModel())[3]["overall"] == "unstable"
        mix.pressure = P / inside
        assert stability_test(mix, ThermoModel())[3]["overall"] == "stable"


@pytest.mark.slow
@pytest.mark.parametrize("function", [bubble_pressure, dew_pressure])
def test_nothing_is_reported_above_the_critical_region(function):
    """Methane and propane at 400 K: used to return y = x with converged = True."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=400.0, pressure=1e6)
    res = function(mix, ThermoModel())
    assert not res.converged and np.isnan(res.P) and np.isnan(res.incipient).all()


@pytest.mark.slow
@pytest.mark.parametrize("function", [bubble_temperature, dew_temperature])
def test_nothing_is_reported_above_the_cricondenbar(function):
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=300.0, pressure=69e5,
                  mole_fraction=[0.3, 0.7])
    assert not function(mix, ThermoModel()).converged


@pytest.mark.slow
def test_dew_pressure_between_the_critical_temperature_and_the_cricondentherm():
    """At 348 K the mixture is above its critical temperature (346.3 K): it has no bubble point, and
    the first of two dew points is the lower one."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=348.0, pressure=1e6,
                  mole_fraction=[0.3, 0.7])
    assert not bubble_pressure(mix, ThermoModel()).converged
    res = dew_pressure(mix, ThermoModel())
    assert res.converged and res.P == pytest.approx(57.25e5, rel=1e-3)


def test_pure_component_saturation():
    """1-Octanol at 298.15 K, below the former floor of 100 Pa; y = x is right here."""
    mix = Mixture(Component.from_database_array(["1-Octanol"]), temperature=298.15, pressure=1e5)
    for function in (bubble_pressure, dew_pressure):
        res = function(mix, ThermoModel())
        assert res.converged and res.incipient == pytest.approx([1.0])
        assert res.P == pytest.approx(36.15, abs=0.01)
    mix.pressure, mix.temperature = res.P, 400.0
    assert bubble_temperature(mix, ThermoModel()).T == pytest.approx(298.15, abs=1e-5)
    mix.temperature = 700.0    # Tc = 652 K
    assert not bubble_pressure(mix, ThermoModel()).converged


@pytest.mark.parametrize("T", [200.0, 250.0, 298.15])
def test_very_low_pressures(T):
    """n-Hexadecane and n-eicosane: near Raoult's law, down to 1e-11 Pa."""
    comps = Component.from_database_array(["n-Hexadecane", "n-Eicosane"])
    P1, P2 = (eos_vapor_pressure(c, T, ThermoModel()) for c in comps)
    mix = Mixture(comps, temperature=T, pressure=1e5)
    bub = bubble_pressure(mix, ThermoModel())
    dew = dew_pressure(mix, ThermoModel())
    assert bub.converged and dew.converged
    assert bub.P == pytest.approx(0.5 * (P1 + P2), rel=0.03)
    assert dew.P == pytest.approx(2.0 / (1.0 / P1 + 1.0 / P2), rel=0.03)


def test_cryogenic_temperatures():
    """Hydrogen and nitrogen at 5 bar: the bubble point is below the former floor of 50 K."""
    mix = Mixture(Component.from_database_array(["Hydrogen", "Nitrogen"]), temperature=100.0, pressure=5e5,
                  mole_fraction=[0.9, 0.1])
    bub = bubble_temperature(mix, ThermoModel())
    dew = dew_temperature(mix, ThermoModel())
    assert bub.converged and dew.converged
    assert 20.0 < bub.T < 50.0 < dew.T < 100.0
    mix.temperature = bub.T
    assert bubble_pressure(mix, ThermoModel()).P == pytest.approx(5e5, rel=1e-5)


@pytest.mark.parametrize("z", [0.02, 0.3, 0.6, 0.98])
def test_dew_point_is_that_of_the_liquid_that_forms_first(z):
    """Benzene and water, with a kij that makes them immiscible: the vapour is stable at any lower
    pressure, whichever liquid forms."""
    mix = Mixture(Component.from_database_array(["Benzene", "Water"]), temperature=350.0, pressure=1e5,
                  mole_fraction=[z, 1.0 - z])
    mix.bip.eos_cons = np.array([[0.0, 0.3], [0.3, 0.0]])
    res = dew_pressure(mix, ThermoModel())
    assert res.converged
    for factor, expected in ((0.5, "stable"), (0.999, "stable"), (1.001, "unstable")):
        mix.pressure = res.P * factor
        assert stability_test(mix, ThermoModel())[3]["overall"] == expected
