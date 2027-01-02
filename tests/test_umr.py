"""Tests for the UMR-PRU predictive equation of state."""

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
    umrprueos,
    volume_shift,
)
from pvttool.eos import umr_pru_model


def test_umr_pure_component_limit_matches_pr78():
    for name in ("Methane", "n-Decane", "Ethanol", "Water"):
        c = Component.from_database(name)
        mix = Mixture([c], min(350.0, 0.8 * c.Tc), 5e5, [1.0])
        u = umrprueos(mix, ThermoModel(eos=umrprueos, phase="liquid"))
        p = pr78eos(mix, ThermoModel(eos=pr78eos, phase="liquid"))
        assert u.z_liq == pytest.approx(p.z_liq, rel=1e-12)
        assert u.z_vap == pytest.approx(p.z_vap, rel=1e-12)
        np.testing.assert_allclose(u.fugacity, p.fugacity, rtol=1e-12)
        assert u.HR == pytest.approx(p.HR, rel=1e-9)


def test_umr_gibbs_duhem():
    comps = Component.from_database_array(["Ethanol", "Water"])
    x = np.array([0.35, 0.65])
    dx = 1e-6
    th = ThermoModel(eos=umrprueos, phase="liquid")
    m1 = Mixture(comps, 350.0, 2e5, x + [dx, -dx])
    m2 = Mixture(comps, 350.0, 2e5, x + [-dx, dx])
    dlnphi = (np.log(umrprueos(m1, th).fugacity) - np.log(umrprueos(m2, th).fugacity)) / (2.0 * dx)
    assert abs(float(x @ dlnphi)) < 1e-6


@pytest.mark.parametrize("pair, T, x, expected_kpa, rel", [
    (["Ethanol", "Water"], 351.45, [0.5, 0.5], 95.0, 0.15),
    (["Acetone", "Water"], 323.15, [0.5, 0.5], 63.0, 0.20),
    (["Methane", "n-Decane"], 310.93, [0.3, 0.7], 8100.0, 0.20),
    (["CO2", "Water"], 300.0, [0.01, 0.99], 1700.0, 0.90),
])
def test_umr_vle_bubble_pressure(pair, T, x, expected_kpa, rel):
    mix = Mixture(Component.from_database_array(pair), T, expected_kpa * 1e3, x)
    bub = bubble_pressure(mix, ThermoModel(eos=umrprueos))
    assert bub.converged and bub.P / 1e3 == pytest.approx(expected_kpa, rel=rel)
    assert 0.0 < bub.incipient[0] < 1.0


def test_umr_phase_properties_volume_shift_and_envelope():
    comps = Component.from_database_array(["Methane", "Propane", "Carbon dioxide"])
    th = ThermoModel(eos=umrprueos)
    shift = volume_shift(comps, th)
    assert shift.shape == (3,) and np.all(np.isfinite(shift))

    mix = Mixture(comps, 250.0, 5e6, [0.6, 0.3, 0.1])
    props = phase_properties(mix, th, phase="liquid", volume_shift=shift)
    assert props.density > 0.0 and np.isfinite(props.Cp)


@pytest.mark.slow
def test_umr_phase_envelope():
    th = ThermoModel(eos=umrprueos)
    env = phase_envelope(Mixture(Component.from_database_array(["Methane", "Propane"]), 250.0, 1e6, [0.7, 0.3]), th)
    assert env.complete and env.critical_point is not None


def test_umr_pru_model_unifac_2():
    eos = umr_pru_model("UNIFAC 2.0")
    mix = Mixture(Component.from_database_array(["Ethanol", "Water"]), 351.45, 95e3, [0.5, 0.5])
    bub = bubble_pressure(mix, ThermoModel(eos=eos))
    assert bub.converged and 70e3 < bub.P < 120e3 and 0.5 < bub.incipient[0] < 0.8
