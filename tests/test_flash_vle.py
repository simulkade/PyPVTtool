"""Integration tests for VLE flash."""

import dataclasses
import warnings

import numpy as np
import pytest

from pvttool import (
    FlashOptions,
    ThermoModel,
    add_components,
    add_mixture,
    add_thermo,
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
    return add_components(["Methanol", "Water"])


def _make_mw_mix(comps, p):
    mix = add_mixture(comps, T=322.91, p=p)
    mix.bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])
    return mix


def test_vle_flash_negative_finite(mw_comps):
    """vle_flash_negative produces finite, normalised compositions."""
    thermo = add_thermo()
    opts = FlashOptions()
    for p_val in _P_EXP:
        mix = _make_mw_mix(mw_comps, p_val)
        y, x, V = vle_flash_negative(mix, thermo, opts)
        assert np.isfinite(V)
        assert np.isfinite(y.sum())
        assert np.isfinite(x.sum())
        assert abs(y.sum() - 1.0) < 1e-4
        assert abs(x.sum() - 1.0) < 1e-4


def test_vle_flash_negative_two_phase(mw_comps):
    """At p=26131 Pa equimolar feed is two-phase; vapor fraction in [0,1]."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    thermo = add_thermo()
    y, x, V = vle_flash_negative(mix, thermo)
    assert 0.0 <= V <= 1.0


def test_vle_flash_negative_vapor_composition(mw_comps):
    """Vapor methanol fraction matches experiment within 0.05 at p=26131 Pa."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    thermo = add_thermo()
    y, x, V = vle_flash_negative(mix, thermo)
    assert abs(y[0] - _Y1_EXP[1]) < 0.05


def test_vle_flash_mass_balance(mw_comps):
    """z = V*y + (1-V)*x at p=26131 Pa."""
    mix = _make_mw_mix(mw_comps, _P_EXP[1])
    thermo = add_thermo()
    y, x, V = vle_flash_negative(mix, thermo)
    z = mix.mole_fraction
    z_check = V * y + (1.0 - V) * x
    np.testing.assert_allclose(z_check, z, atol=1e-12)


def test_vle_flash_standard_two_phase(mw_comps):
    """vle_flash with z1=0.35 gives vapor_frac in [0,1] and valid compositions."""
    mix = _make_mw_mix(mw_comps, 26131.0)
    mix.mole_fraction = np.array([0.35, 0.65])
    thermo = add_thermo()
    opts = FlashOptions()
    y, x, V = vle_flash(mix, thermo, opts)
    assert 0.0 <= V <= 1.0
    assert abs(y.sum() - 1.0) < 1e-6
    assert abs(x.sum() - 1.0) < 1e-6
    assert all(y >= 0)
    assert all(x >= 0)
    # mass balance
    z = mix.mole_fraction[0]
    z_check = V * y[0] + (1.0 - V) * x[0]
    assert abs(z_check - z) < 1e-4


def test_kval_estimate_positive(mw_comps):
    mix = _make_mw_mix(mw_comps, 26131.0)
    K = kval_estimate(mix)
    assert len(K) == 2
    assert all(K > 0)


@pytest.mark.parametrize("p, V", [(1e5, 1.0), (1e7, 0.0)])
def test_vle_flash_of_a_pure_component_is_a_single_phase(p, V):
    """Methane at 150 K (vapour pressure 10.4 bar)."""
    mix = add_mixture(add_components(["Methane"]), T=150.0, p=p)
    y, x, vapor_frac = vle_flash(mix, add_thermo())
    assert (y, x, vapor_frac) == ([1.0], [1.0], V)


def _ln_f(mix, x, phase):
    m = dataclasses.replace(mix)
    m.mole_fraction, m.bip = x, mix.bip
    thermo = ThermoModel(phase=phase)
    return np.log(x * thermo.eos(m, thermo)[2])


@pytest.mark.parametrize("p", [0.46e6, 0.6e6, 1.2e6, 1910380.4, 1910400.0, 3e6, 4.5e6, 6.07e6])
def test_vle_flash_gives_equal_fugacities(p):
    """Equimolar methane and propane at 250 K.  At 1 910 380.4 Pa Wilson's K-values solve the
    Rachford-Rice equation at V = 0.5, where the flash used to start, and stop."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=250.0, p=p)
    y, x, V = vle_flash(mix, add_thermo())
    assert 0.0 < V < 1.0
    np.testing.assert_allclose(_ln_f(mix, y, 2), _ln_f(mix, x, 1), atol=1e-7)
    np.testing.assert_allclose(V * y + (1.0 - V) * x, mix.mole_fraction, atol=1e-12)


@pytest.mark.parametrize("T, p, V", [(298.15, 1e5, 0.0), (400.0, 1e5, 1.0)])
def test_vle_flash_of_a_single_phase_returns_the_feed(T, p, V):
    mix = add_mixture(add_components(["Benzene", "Toluene"]), T=T, p=p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, x, vapor_frac = vle_flash(mix, add_thermo())
    assert vapor_frac == V
    np.testing.assert_array_equal([y, x], [mix.mole_fraction] * 2)


def test_vle_flash_near_the_critical_point():
    """30 % methane in propane, 340 K: two phases between the dew and bubble pressures of 43.03 and
    68.05 bar."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=340.0, p=68.0e5)
    mix.mole_fraction = np.array([0.3, 0.7])
    y, x, V = vle_flash(mix, add_thermo())
    assert 0.0 < V < 0.02 and y[0] - x[0] > 0.05
    mix.pressure = 68.1e5
    assert vle_flash(mix, add_thermo())[2] in (0.0, 1.0)


def test_vle_flash_warns_when_the_feed_splits_into_two_liquids():
    """Methanol and ethanol with a large kij, well above their bubble pressure."""
    mix = add_mixture(add_components(["Methanol", "Ethanol"]), T=210.0, p=2e5)
    mix.bip.eos_cons = np.array([[0.0, 0.3], [0.3, 0.0]])
    with pytest.warns(RuntimeWarning, match="two liquids"):
        assert vle_flash(mix, add_thermo())[2] == 0.0


def test_vle_flash_negative_outside_the_two_phase_region():
    """Binary phases do not depend on the feed, which can lie outside their tie line."""
    mix = add_mixture(add_components(["Methane", "Propane"]), T=250.0, p=2e6)
    y, x, _ = vle_flash(mix, add_thermo())
    for z in (0.5 * x[0], 0.5 * (1.0 + y[0])):
        mix.mole_fraction = np.array([z, 1.0 - z])
        y1, x1, V = vle_flash_negative(mix, add_thermo())
        np.testing.assert_allclose([y1, x1], [y, x], atol=1e-6)
        assert V == pytest.approx((z - x[0]) / (y[0] - x[0]), abs=1e-5)


def test_vle_flash_negative_warns_when_there_are_no_two_phases():
    mix = add_mixture(add_components(["Methane", "Propane"]), T=400.0, p=39.8e6)
    with pytest.warns(RuntimeWarning, match="no two phases"):
        assert np.isnan(vle_flash_negative(mix, add_thermo())[2])


def test_an_absent_component_changes_nothing():
    mix = add_mixture(add_components(["Methane", "Propane"]), T=250.0, p=2e6)
    y, x, V = vle_flash(mix, add_thermo())
    mix3 = add_mixture(add_components(["Methane", "n-Decane", "Propane"]), T=250.0, p=2e6)
    mix3.mole_fraction = np.array([0.5, 0.0, 0.5])
    y3, x3, V3 = vle_flash(mix3, add_thermo())
    np.testing.assert_allclose([y3[[0, 2]], x3[[0, 2]]], [y, x], atol=1e-9)
    assert y3[1] == x3[1] == 0.0 and V3 == pytest.approx(V, abs=1e-9)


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
