"""Tests for the UMR-PRU predictive equation of state."""

import numpy as np
import pytest

from pvttool import (
    ThermoModel,
    add_components,
    add_mixture,
    bubble_pressure,
    phase_envelope,
    phase_properties,
    pr78eos,
    umr_pru_model,
    umrprueos,
    volume_shift,
)


def test_umr_pure_component_limit_matches_pr78():
    for name in ("Methane", "n-Decane", "Ethanol", "Water"):
        c = add_components([name])[0]
        mix = add_mixture([c], min(350.0, 0.8 * c.Tc), 5e5, [1.0])
        u = umrprueos(mix, ThermoModel(eos=umrprueos, phase=1))
        p = pr78eos(mix, ThermoModel(eos=pr78eos, phase=1))
        assert u[:2] == pytest.approx(p[:2], rel=1e-12)
        np.testing.assert_allclose(u[2], p[2], rtol=1e-12)
        assert u[3] == pytest.approx(p[3], rel=1e-9)


def test_umr_gibbs_duhem():
    comps = add_components(["Ethanol", "Water"])
    x = np.array([0.35, 0.65])
    dx = 1e-6
    th = ThermoModel(eos=umrprueos, phase=1)
    m1 = add_mixture(comps, 350.0, 2e5, x + [dx, -dx])
    m2 = add_mixture(comps, 350.0, 2e5, x + [-dx, dx])
    dlnphi = (np.log(umrprueos(m1, th)[2]) - np.log(umrprueos(m2, th)[2])) / (2.0 * dx)
    assert abs(float(x @ dlnphi)) < 1e-6


@pytest.mark.parametrize("pair, T, x, expected_kpa, rel", [
    (["Ethanol", "Water"], 351.45, [0.5, 0.5], 95.0, 0.15),
    (["Acetone", "Water"], 323.15, [0.5, 0.5], 63.0, 0.20),
    (["Methane", "n-Decane"], 310.93, [0.3, 0.7], 8100.0, 0.20),
    (["CO2", "Water"], 300.0, [0.01, 0.99], 1700.0, 0.90),
])
def test_umr_vle_bubble_pressure(pair, T, x, expected_kpa, rel):
    mix = add_mixture(add_components(pair), T, expected_kpa * 1e3, x)
    P, y, ok = bubble_pressure(mix, ThermoModel(eos=umrprueos))
    assert ok and P / 1e3 == pytest.approx(expected_kpa, rel=rel)
    assert 0.0 < y[0] < 1.0


def test_umr_phase_properties_volume_shift_and_envelope():
    comps = add_components(["Methane", "Propane", "Carbon dioxide"])
    th = ThermoModel(eos=umrprueos)
    shift = volume_shift(comps, th)
    assert shift.shape == (3,) and np.all(np.isfinite(shift))

    mix = add_mixture(comps, 250.0, 5e6, [0.6, 0.3, 0.1])
    props = phase_properties(mix, th, phase=1, volume_shift=shift)
    assert props.density > 0.0 and np.isfinite(props.Cp)

    env = phase_envelope(add_mixture(add_components(["Methane", "Propane"]), 250.0, 1e6, [0.7, 0.3]), th)
    assert env.complete and env.critical_point is not None


def test_umr_pru_model_unifac_2():
    eos = umr_pru_model("UNIFAC 2.0")
    mix = add_mixture(add_components(["Ethanol", "Water"]), 351.45, 95e3, [0.5, 0.5])
    P, y, ok = bubble_pressure(mix, ThermoModel(eos=eos))
    assert ok and 70e3 < P < 120e3 and 0.5 < y[0] < 0.8
