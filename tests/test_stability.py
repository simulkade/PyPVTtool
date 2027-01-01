"""Tests for VLE and LLE stability tests."""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    FlashOptions,
    add_components,
    add_mixture,
    add_thermo,
    eos_vapor_pressure,
    stability_lle_test,
    stability_test,
)


def test_stability_test_returns_correct_structure():
    comps = add_components(["Methane", "n-Decane"])
    mix = add_mixture(comps, T=300.0, p=5e6)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    flags, SL, SV, result = stability_test(mix, thermo)
    assert len(flags) == 2
    assert all(f in (1, 2, 3) for f in flags)
    assert np.isfinite(SL)
    assert np.isfinite(SV)
    assert "overall" in result
    assert result["overall"] in ("stable", "unstable", "inconclusive")
    assert "message" in result


def test_stability_test_unstable_ch4_c10():
    """CH4-Decane 50:50 at 300 K, 5 MPa is typically unstable (two-phase)."""
    comps = add_components(["Methane", "n-Decane"])
    mix = add_mixture(comps, T=300.0, p=5e6)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    flags, SL, SV, result = stability_test(mix, thermo)
    assert result["overall"] == "unstable"
    assert flags == [2, 2]
    assert SL > 1.0 and SV > 1.0


def test_stability_test_stable_pure_methane_gas():
    """Pure methane at 300 K, 1 bar is a single-phase gas (stable)."""
    comps = add_components(["Methane"])
    mix = add_mixture(comps, T=300.0, p=1e5)
    mix.mole_fraction = np.array([1.0])
    thermo = add_thermo()
    flags, SL, SV, result = stability_test(mix, thermo)
    assert result["overall"] == "stable"


def test_stability_lle_test_structure():
    comps = add_components(["Methanol", "Water"])
    mix = add_mixture(comps, T=300.0, p=1e5)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    flags, SL, SV, result = stability_lle_test(mix, thermo)
    assert len(flags) == 2
    assert "overall" in result
    assert result["overall"] in ("stable", "unstable", "inconclusive")


def test_stability_result_message_contains_temperature():
    comps = add_components(["Methane", "n-Decane"])
    mix = add_mixture(comps, T=300.0, p=5e6)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    _, _, _, result = stability_test(mix, thermo)
    assert "300.00" in result["message"]


def test_stability_with_options():
    comps = add_components(["Methane", "n-Decane"])
    mix = add_mixture(comps, T=300.0, p=5e6)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    opts = FlashOptions(max_iteration=30, convergence_max_error=1e-8)
    flags, SL, SV, result = stability_test(mix, thermo, opts)
    assert len(flags) == 2


@pytest.mark.parametrize("names, T, p", [
    (["Water"], 298.15, 1e5),                 # subcooled liquids
    (["Benzene"], 298.15, 1e5),
    (["Benzene", "Toluene"], 298.15, 1e5),
    (["Benzene", "Toluene"], 400.0, 1e5),     # superheated vapor
    (["Methane", "Propane"], 400.0, 39.8e6),  # supercritical
])
def test_a_single_phase_is_stable(names, T, p):
    flags, SL, SV, result = stability_test(add_mixture(add_components(names), T, p), add_thermo())
    assert result["overall"] == "stable"
    assert flags == [1, 1]
    assert SL <= 1.0 + 1e-5 and SV <= 1.0 + 1e-5


def test_stability_of_a_pure_component_changes_at_its_vapour_pressure():
    """S is the ratio of the fugacity coefficients: 1 at the vapour pressure, less on both sides."""
    comp = add_components(["Propane"])
    P = eos_vapor_pressure(comp[0], 280.0, add_thermo())
    for p in (0.5 * P, 0.99 * P, 1.01 * P, 2.0 * P):
        flags, SL, SV, _ = stability_test(add_mixture(comp, 280.0, p), add_thermo())
        assert flags == [1, 1]
        assert (SV if p > P else SL) < 1.0


@pytest.mark.parametrize("z", [0.02, 0.2, 0.5, 0.8, 0.98])
@pytest.mark.parametrize("p", [1e5, 2e6, 6e6])
def test_stability_agrees_with_a_scan_of_the_tangent_plane_distance(z, p):
    """Carbon dioxide and n-decane with kij: the same answer as all trial compositions give."""
    mix = add_mixture(add_components(["Carbon dioxide", "n-Decane"]), 320.0, p)
    mix.mole_fraction = np.array([z, 1.0 - z])
    mix.bip.eos_cons = np.array([[0.0, 0.11], [0.11, 0.0]])
    thermo = add_thermo()

    def potentials(x):
        out = []
        for phase in (1, 2):
            m = dataclasses.replace(mix)
            m.mole_fraction, m.bip = x, mix.bip
            th = dataclasses.replace(thermo, phase=phase, residual_switch=0)
            out.append(np.log(x) + np.log(th.eos(m, th)[2]))
        return out

    feed = min(potentials(mix.mole_fraction), key=lambda mu: mix.mole_fraction @ mu)
    x1 = np.concatenate([np.logspace(-8, -2, 20), np.linspace(0.01, 0.99, 99),
                         1.0 - np.logspace(-8, -2, 20)])
    lowest = min(np.array([x, 1.0 - x]) @ (mu - feed)
                 for x in x1 for mu in potentials(np.array([x, 1.0 - x])))
    assert not -1e-6 < lowest < -1e-12     # the scan is conclusive; 0 is the feed itself
    expected = "unstable" if lowest < -1e-6 else "stable"
    assert stability_test(mix, thermo)[3]["overall"] == expected
