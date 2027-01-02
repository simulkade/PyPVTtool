"""The phase envelope (pvttool.flash.envelope)."""

import numpy as np
import pytest

from pvttool import (
    add_components,
    add_mixture,
    add_thermo,
    bubble_pressure,
    dew_pressure,
    dew_temperature,
    phase_envelope,
    stability_test,
)


def _mixture(names, z):
    mix = add_mixture(add_components(names), T=300.0, p=1e6)
    mix.mole_fraction = np.array(z)
    return mix


@pytest.fixture(scope="module")
def ch4_c3():
    mix = _mixture(["Methane", "Propane"], [0.3, 0.7])
    return mix, phase_envelope(mix, add_thermo())


def test_characteristic_points(ch4_c3):
    """Against an envelope traced independently (audit_plan.md, finding 1.3.9)."""
    _, env = ch4_c3
    assert env.complete
    for point, T, bar in ((env.critical_point, 346.3, 65.9), (env.cricondenbar, 338.6, 68.1),
                          (env.cricondentherm, 348.4, 60.6)):
        assert point[0] == pytest.approx(T, abs=0.1)
        assert point[1] / 1e5 == pytest.approx(bar, abs=0.05)


def test_the_maxima_bound_all_points(ch4_c3):
    _, env = ch4_c3
    assert env.pressure.max() <= env.cricondenbar[1] * (1 + 1e-9)
    assert env.temperature.max() <= env.cricondentherm[0] * (1 + 1e-9)


def test_no_point_is_trivial(ch4_c3):
    mix, env = ch4_c3
    difference = env.incipient[:, 0] - mix.mole_fraction[0]
    assert np.abs(difference).min() > 1e-3
    np.testing.assert_array_equal(difference > 0, env.is_bubble)   # the vapour is richer in methane
    assert np.count_nonzero(np.diff(env.is_bubble.astype(int))) == 1


def test_points_agree_with_the_bubble_and_dew_pressures(ch4_c3):
    mix, env = ch4_c3
    dew_rising = ~env.is_bubble & (env.pressure < env.cricondentherm[1])
    for mask, function in ((env.is_bubble, bubble_pressure), (dew_rising, dew_pressure)):
        for i in np.nonzero(mask)[0][::6]:
            mix.temperature = env.temperature[i]
            P, w, converged = function(mix, add_thermo())
            assert converged
            assert P == pytest.approx(env.pressure[i], rel=1e-5)
            np.testing.assert_allclose(w, env.incipient[i], atol=1e-5)


@pytest.mark.parametrize("names, z", [
    (["Methane", "n-Decane"], [0.6, 0.4]),       # the density ratio passes 1 away from the critical point
    (["Ethane", "Propane"], [0.5, 0.5]),         # close-boiling
    (["Methane", "Ethane", "Propane", "n-Butane", "n-Pentane"], [0.8, 0.1, 0.05, 0.03, 0.02]),
])
def test_the_mixture_is_unstable_inside_and_stable_outside(names, z):
    mix = _mixture(names, z)
    env = phase_envelope(mix, add_thermo())
    assert env.complete and env.critical_point and env.cricondenbar and env.cricondentherm
    ln_T, ln_P = np.log(env.temperature), np.log(env.pressure)
    for i in range(2, len(ln_T) - 2, 5):
        # A small step normal to the curve; the two-phase region is on its left
        normal = np.array([-(ln_P[i + 1] - ln_P[i - 1]), 10 * (ln_T[i + 1] - ln_T[i - 1])])
        normal *= 2e-3 / np.hypot(*normal)
        for side, expected in ((1, "unstable"), (-1, "stable")):
            mix.temperature = np.exp(ln_T[i] + side * normal[0] / 10)
            mix.pressure = np.exp(ln_P[i] + side * normal[1])
            assert stability_test(mix, add_thermo())[3]["overall"] == expected, (i, side)


def test_an_azeotrope_is_not_a_critical_point():
    """Carbon dioxide and ethane: the phases have the same composition once on each branch."""
    mix = _mixture(["Carbon dioxide", "Ethane"], [0.62, 0.38])
    mix.bip.eos_cons = np.array([[0.0, 0.13], [0.13, 0.0]])
    env = phase_envelope(mix, add_thermo())
    assert env.complete
    assert np.count_nonzero(np.diff(env.is_bubble.astype(int))) == 1
    for branch in (env.is_bubble, ~env.is_bubble):
        difference = np.sign(env.incipient[branch, 0] - 0.62)
        assert np.count_nonzero(np.diff(difference)) == 1


def test_a_nearly_pure_mixture():
    """Its critical point is that of the main component, n-hexane (507.6 K, 30.25 bar)."""
    comps = add_components(["n-Hexane", "Benzene"])
    mix = add_mixture(comps, T=300.0, p=1e6)
    mix.mole_fraction = np.array([0.999, 0.001])
    env = phase_envelope(mix, add_thermo())
    assert env.complete
    assert env.critical_point[0] == pytest.approx(comps[0].Tc, rel=1e-3)
    assert env.critical_point[1] == pytest.approx(comps[0].Pc, rel=1e-3)


def test_a_curve_that_does_not_close_is_incomplete():
    """Equimolar nitrogen and benzene: the pressure rises without limit at low temperature."""
    with pytest.warns(RuntimeWarning, match="without closing"):
        env = phase_envelope(_mixture(["Nitrogen", "Benzene"], [0.5, 0.5]), add_thermo(), p_max=5e7)
    assert not env.complete
    assert env.pressure[-1] > 5e7


def test_start_pressure_and_absent_components():
    mix = _mixture(["Methane", "n-Decane", "Propane"], [0.3, 0.0, 0.7])
    env = phase_envelope(mix, add_thermo(), p_start=5e5)
    assert env.pressure[[0, -1]] == pytest.approx([5e5, 5e5])
    assert env.critical_point[0] == pytest.approx(346.3, abs=0.1)
    np.testing.assert_array_equal(env.incipient[:, 1], 0.0)
    mix.pressure = 5e5
    assert dew_temperature(mix, add_thermo())[0] == pytest.approx(env.temperature[0], rel=1e-6)


def test_a_single_component_has_no_envelope():
    with pytest.raises(ValueError, match="single component"):
        phase_envelope(_mixture(["Methane"], [1.0]), add_thermo())


def test_gamma_phi_is_rejected_cleanly():
    import warnings
    from pvttool import ThermoModel, gamma_phi, unifac

    mix = _mixture(["Ethanol", "Water"], [0.5, 0.5])
    th = ThermoModel(eos=gamma_phi, activity_model=unifac)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="gamma_phi"):
            phase_envelope(mix, th)
    assert not caught
