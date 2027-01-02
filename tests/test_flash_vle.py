"""Integration tests for VLE flash."""

import dataclasses
import warnings

import numpy as np
import pytest

from pvttool import (
    Component,
    FlashOptions,
    Mixture,
    ThermoModel,
    VLEResult,
    vle_flash,
    vle_flash_negative,
)
from pvttool.flash._kvalue import kval_estimate
from pvttool.flash._rachford_rice import rachford_rice_nr, xy_calc


# Experimental data: Ochi et al. (1986) methanol-water at 322.91 K
_P_EXP = [15932.0, 26131.0, 52142.0]
_Y1_EXP = [0.2741, 0.6294, 0.9736]  # vapor methanol mole fraction


@pytest.fixture
def mw_comps():
    return Component.from_database_array(["Methanol", "Water"])


def _make_mw_mix(comps, p):
    mix = Mixture(comps, temperature=322.91, pressure=p)
    mix.bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])
    return mix


def test_vle_flash_negative_finite(mw_comps):
    """vle_flash_negative produces finite, normalised compositions."""
    thermo = ThermoModel()
    opts = FlashOptions()
    for p_val in _P_EXP:
        mix = _make_mw_mix(mw_comps, p_val)
        res = vle_flash_negative(mix, thermo, opts)
        assert isinstance(res, VLEResult)
        assert res.converged and res.state == "VL"
        assert np.isfinite(res.beta_v)
        assert np.isfinite(res.y.sum())
        assert np.isfinite(res.x.sum())
        assert abs(res.y.sum() - 1.0) < 1e-4
        assert abs(res.x.sum() - 1.0) < 1e-4


def test_vle_flash_negative_two_phase(mw_comps):
    """At p=26131 Pa equimolar feed is two-phase; vapor fraction in [0,1]."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    res = vle_flash_negative(mix, ThermoModel())
    assert 0.0 <= res.beta_v <= 1.0


def test_vle_flash_negative_vapor_composition(mw_comps):
    """Vapor methanol fraction matches experiment within 0.05 at p=26131 Pa."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    res = vle_flash_negative(mix, ThermoModel())
    assert abs(res.y[0] - _Y1_EXP[1]) < 0.05


def test_vle_flash_mass_balance(mw_comps):
    """z = beta_v*y + (1-beta_v)*x at p=26131 Pa."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    res = vle_flash_negative(mix, ThermoModel())
    z = mix.mole_fraction
    z_check = res.beta_v * res.y + (1.0 - res.beta_v) * res.x
    np.testing.assert_allclose(z_check, z, atol=1e-12)


def test_vle_flash_standard_two_phase(mw_comps):
    """vle_flash with z1=0.35 gives vapor_frac in [0,1] and valid compositions."""
    mix = _make_mw_mix(mw_comps, 26131.0)
    mix.mole_fraction = np.array([0.35, 0.65])
    res = vle_flash(mix, ThermoModel(), FlashOptions())
    assert isinstance(res, VLEResult)
    assert res.converged and res.state == "VL"
    assert 0.0 <= res.beta_v <= 1.0
    assert abs(res.y.sum() - 1.0) < 1e-6
    assert abs(res.x.sum() - 1.0) < 1e-6
    assert all(res.y >= 0)
    assert all(res.x >= 0)
    z = mix.mole_fraction[0]
    z_check = res.beta_v * res.y[0] + (1.0 - res.beta_v) * res.x[0]
    assert abs(z_check - z) < 1e-4
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.beta_v = 0.5


def test_kval_estimate_positive(mw_comps):
    mix = _make_mw_mix(mw_comps, 26131.0)
    K = kval_estimate(mix)
    assert len(K) == 2
    assert all(K > 0)


@pytest.mark.parametrize("p, V, state", [(1e5, 1.0, "V"), (1e7, 0.0, "L")])
def test_vle_flash_of_a_pure_component_is_a_single_phase(p, V, state):
    """Methane at 150 K (vapour pressure 10.4 bar)."""
    mix = Mixture(Component.from_database_array(["Methane"]), temperature=150.0, pressure=p)
    res = vle_flash(mix, ThermoModel())
    assert res.y == pytest.approx([1.0]) and res.x == pytest.approx([1.0])
    assert res.beta_v == V and res.state == state and res.converged


def _ln_f(mix, x, phase):
    m = dataclasses.replace(mix)
    m.mole_fraction, m.bip = x, mix.bip
    thermo = ThermoModel(phase=phase)
    return np.log(x * thermo.eos(m, thermo).fugacity)


@pytest.mark.parametrize("p", [0.46e6, 0.6e6, 1.2e6, 1910380.4, 1910400.0, 3e6, 4.5e6, 6.07e6])
def test_vle_flash_gives_equal_fugacities(p):
    """Equimolar methane and propane at 250 K.  At 1 910 380.4 Pa Wilson's K-values solve the
    Rachford-Rice equation at V = 0.5, where the flash used to start, and stop."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=250.0, pressure=p)
    res = vle_flash(mix, ThermoModel())
    assert res.state == "VL" and res.converged and 0.0 < res.beta_v < 1.0
    np.testing.assert_allclose(_ln_f(mix, res.y, "vapor"), _ln_f(mix, res.x, "liquid"), atol=1e-7)
    np.testing.assert_allclose(res.beta_v * res.y + (1.0 - res.beta_v) * res.x, mix.mole_fraction, atol=1e-12)


@pytest.mark.parametrize("T, p, V, state", [(298.15, 1e5, 0.0, "L"), (400.0, 1e5, 1.0, "V")])
def test_vle_flash_of_a_single_phase_returns_the_feed(T, p, V, state):
    mix = Mixture(Component.from_database_array(["Benzene", "Toluene"]), temperature=T, pressure=p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = vle_flash(mix, ThermoModel())
    assert res.beta_v == V and res.state == state and res.converged
    np.testing.assert_array_equal([res.y, res.x], [mix.mole_fraction] * 2)


def test_vle_flash_near_the_critical_point():
    """30 % methane in propane, 340 K: two phases between the dew and bubble pressures of 43.03 and
    68.05 bar."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=340.0, pressure=68.0e5,
                  mole_fraction=[0.3, 0.7])
    res = vle_flash(mix, ThermoModel())
    assert 0.0 < res.beta_v < 0.02 and res.y[0] - res.x[0] > 0.05
    mix.pressure = 68.1e5
    assert vle_flash(mix, ThermoModel()).beta_v in (0.0, 1.0)


def test_vle_flash_warns_when_the_feed_splits_into_two_liquids():
    """Methanol and ethanol with a large kij, well above their bubble pressure."""
    mix = Mixture(Component.from_database_array(["Methanol", "Ethanol"]), temperature=210.0, pressure=2e5)
    mix.bip.eos_cons = np.array([[0.0, 0.3], [0.3, 0.0]])
    with pytest.warns(RuntimeWarning, match="two liquids"):
        res = vle_flash(mix, ThermoModel())
    assert res.beta_v == 0.0 and not res.converged and res.state == "L"


def test_vle_flash_negative_outside_the_two_phase_region():
    """Binary phases do not depend on the feed, which can lie outside their tie line."""
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=250.0, pressure=2e6)
    base = vle_flash(mix, ThermoModel())
    for z in (0.5 * base.x[0], 0.5 * (1.0 + base.y[0])):
        mix.mole_fraction = np.array([z, 1.0 - z])
        res = vle_flash_negative(mix, ThermoModel())
        assert res.converged and res.state == "VL"
        np.testing.assert_allclose([res.y, res.x], [base.y, base.x], atol=1e-6)
        assert res.beta_v == pytest.approx((z - base.x[0]) / (base.y[0] - base.x[0]), abs=1e-5)


def test_vle_flash_negative_warns_when_there_are_no_two_phases():
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=400.0, pressure=39.8e6)
    with pytest.warns(RuntimeWarning, match="no two phases"):
        res = vle_flash_negative(mix, ThermoModel())
    assert np.isnan(res.beta_v) and not res.converged and res.state in ("L", "V")


def test_an_absent_component_changes_nothing():
    mix = Mixture(Component.from_database_array(["Methane", "Propane"]), temperature=250.0, pressure=2e6)
    r2 = vle_flash(mix, ThermoModel())
    mix3 = Mixture(Component.from_database_array(["Methane", "n-Decane", "Propane"]), temperature=250.0,
                   pressure=2e6, mole_fraction=[0.5, 0.0, 0.5])
    r3 = vle_flash(mix3, ThermoModel())
    np.testing.assert_allclose([r3.y[[0, 2]], r3.x[[0, 2]]], [r2.y, r2.x], atol=1e-9)
    assert r3.y[1] == r3.x[1] == 0.0 and r3.beta_v == pytest.approx(r2.beta_v, abs=1e-9)


def test_rachford_rice_finds_the_root():
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = rng.integers(2, 8)
        z = rng.dirichlet(np.ones(n))
        K = np.exp(rng.normal(0.0, rng.choice([0.01, 1.0, 5.0]), n))
        V, converged = rachford_rice_nr(z, K)
        assert converged == (K.max() > 1.0 > K.min())
        if converged:
            x, y = xy_calc(z, V, K)
            assert x.sum() == pytest.approx(1.0, abs=1e-8) and y.sum() == pytest.approx(1.0, abs=1e-8)
            assert min(x.min(), y.min()) >= 0.0
