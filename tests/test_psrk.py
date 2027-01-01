"""The PSRK equation of state (pvttool.eos.psrk)."""

import numpy as np
import pytest

from pvttool._constants import R
from pvttool import ThermoModel, add_components, add_mixture, srkeos
from pvttool.activity.unifac import gamma_infinite, unifac
from pvttool.eos.psrk import (
    eos_vapor_pressure,
    fugacity_coefficient_infinite_dilution,
    mathias_copeman,
    psrkeos,
)


def _component(name, cas, groups):
    c = add_components([name])[0]
    c.cas = cas
    c.mathias_copeman = mathias_copeman(cas)
    c.unifac_groups = {"PSRK": groups, "UNIFAC": groups}
    return c


@pytest.fixture
def benzene():
    return _component("Benzene", "71-43-2", {9: 6})


@pytest.fixture
def water():
    return _component("Water", "7732-18-5", {16: 1})


def test_mathias_copeman_table():
    assert mathias_copeman("71-43-2") == (0.8356, -0.375, 0.9715)
    assert mathias_copeman("no-such-cas") is None


@pytest.mark.parametrize("name, cas", [("Benzene", "71-43-2"), ("Water", "7732-18-5"),
                                       ("Toluene", "108-88-3")])
def test_vapor_pressure_by_its_alpha_function(name, cas):
    """Mathias-Copeman constants are fitted to the vapour pressure: PSRK
    gives it within 1 % of the component's correlation at 25 °C."""
    c = _component(name, cas, {})
    assert eos_vapor_pressure(c, 298.15) == pytest.approx(c.vapor_pressure(298.15), rel=0.01)


def test_without_constants_it_is_srk(benzene):
    benzene.mathias_copeman = None
    T = 298.15
    assert eos_vapor_pressure(benzene, T) == pytest.approx(
        eos_vapor_pressure(benzene, T, ThermoModel(eos=srkeos)), rel=1e-9)


def test_vapor_pressure_refuses_supercritical(benzene):
    with pytest.raises(ValueError, match="not below Tc"):
        eos_vapor_pressure(benzene, 600.0)


def test_infinite_dilution(benzene, water):
    """Benzene in water at 25 °C: the fugacity coefficient at infinite
    dilution gives Henry's constant phi P v_w (measured 557 Pa m3/mol;
    PSRK's MHV1 rule takes gamma_inf from 2413 to about 2060, so within 25 %)."""
    T = 298.15
    phi = fugacity_coefficient_infinite_dilution(benzene, [water], [1.0], T)
    H = phi * 101325.0 * 18.07e-6
    assert H == pytest.approx(557.0, rel=0.25)
    g_eff = phi * 101325.0 / eos_vapor_pressure(benzene, T)
    g = gamma_infinite(T, {9: 6}, [{16: 1}], variant="PSRK")
    assert 0.7 * g < g_eff < g


def test_srk_with_a_gE_mixing_rule_runs(benzene, water):
    """SRK with Huron-Vidal, MHV1 and MHV2 (its fugacity read an undefined
    pressure before)."""
    mix = add_mixture([benzene, water], T=298.15, p=101325.0)
    mix.mole_fraction = np.array([0.001, 0.999])
    for rule in (2, 3, 4):
        th = ThermoModel(eos=srkeos, activity_model=unifac, mixing_rule=rule)
        _, _, phi, _, _ = srkeos(mix, th)
        assert np.all(np.isfinite(phi)) and np.all(phi > 0)


def test_psrk_pure_residual_enthalpy_matches_finite_difference(benzene):
    """HR = -R T^2 d(ln phi)/dT at constant P for a pure component."""
    mix = add_mixture([benzene], T=350.0, p=2e5)
    mix.mole_fraction = np.array([1.0])
    th = ThermoModel(eos=psrkeos, phase=2)
    _, _, _, HR, props = psrkeos(mix, th)

    def ln_phi(T):
        m = add_mixture([benzene], T=T, p=2e5)
        m.mole_fraction = np.array([1.0])
        return float(np.log(psrkeos(m, th)[2][0]))

    h = 1e-3
    fd = -R * 350.0**2 * (ln_phi(350.0 + h) - ln_phi(350.0 - h)) / (2 * h)
    assert HR == pytest.approx(fd, rel=1e-5)
    assert props["GR"] == pytest.approx(HR - 350.0 * props["SR"])
