"""Tests for multicomponent activity_lle_flash and co-solvent solid_solubility."""

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    UnifacError,
    activity_lle_flash,
    add_components,
    binary_solubility,
    nrtl,
    solid_solubility,
    unifac_fv,
    uniquac,
)


@pytest.mark.parametrize("variant", ["UNIFAC", "UNIFAC-LLE", "Dortmund"])
def test_binary_activity_lle_matches_binary_solubility_unifac(variant):
    but, water = add_components(["1-Butanol", "Water"])
    bs = binary_solubility(298.15, but.unifac_groups[variant], water.unifac_groups[variant], variant)
    assert bs.state == "lle"
    z = [0.5 * (bs.x1 + bs.x1_rich), 1.0 - 0.5 * (bs.x1 + bs.x1_rich)]
    res = activity_lle_flash(298.15, z, [but, water], variant)
    assert res.split and res.converged
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([bs.x1, bs.x1_rich], abs=1e-6)
    np.testing.assert_allclose(res.x1 * res.gamma1, res.x2 * res.gamma2, rtol=1e-7)
    np.testing.assert_allclose((1.0 - res.beta) * res.x1 + res.beta * res.x2, z, atol=1e-12)


@pytest.mark.parametrize("model_name, model", [("NRTL", nrtl), ("UNIQUAC", uniquac)])
def test_binary_activity_lle_matches_binary_solubility_parametric(model_name, model):
    comps = add_components(["1-Butanol", "Water"])
    bip = BIP(2)
    if model_name == "NRTL":
        bip.nrtl_cons = np.array([[0.0, 1200.0], [8700.0, 0.0]])
        bip.nrtl_alfa = np.array([[0.0, 0.2], [0.2, 0.0]])
    else:
        bip.uniquac_cons = np.array([[0.0, 500.0], [1500.0, 0.0]])
    bs = binary_solubility(298.15, comps[0], comps[1], model, bip=bip)
    assert bs.state == "lle"
    z = [0.5 * (bs.x1 + bs.x1_rich), 1.0 - 0.5 * (bs.x1 + bs.x1_rich)]
    res = activity_lle_flash(298.15, z, comps, model, bip=bip)
    assert res.split and res.converged
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([bs.x1, bs.x1_rich], abs=1e-6)


def test_binary_activity_lle_unifac_fv():
    comps = add_components(["Toluene", "Water"])
    bs = binary_solubility(298.15, comps[0], comps[1], unifac_fv)
    assert bs.state == "lle"
    z = [0.5 * (bs.x1 + bs.x1_rich), 1.0 - 0.5 * (bs.x1 + bs.x1_rich)]
    res = activity_lle_flash(298.15, z, comps, unifac_fv)
    assert res.split and res.converged
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([bs.x1, bs.x1_rich], abs=1e-6)


def test_activity_lle_single_phase_miscible():
    comps = add_components(["Ethanol", "Water"])
    res = activity_lle_flash(298.15, [0.5, 0.5], comps, "UNIFAC")
    assert not res.split and res.converged and res.beta == 0.0
    np.testing.assert_allclose(res.x1, [0.5, 0.5])
    np.testing.assert_allclose(res.x2, [0.5, 0.5])
    np.testing.assert_allclose(res.gamma1, res.gamma2)


@pytest.mark.parametrize("names, z", [
    (["Water", "1-Octanol", "Toluene"], [0.45, 0.35, 0.20]),
    (["Water", "Ethanol", "n-Hexane"], [0.45, 0.10, 0.45]),
])
def test_ternary_lle_isoactivity_mass_balance_and_tie_line_invariance(names, z):
    comps = add_components(names)
    res = activity_lle_flash(298.15, z, comps, "UNIFAC-LLE")
    assert res.split and res.converged
    assert 0.0 < res.beta < 1.0
    np.testing.assert_allclose((1.0 - res.beta) * res.x1 + res.beta * res.x2, z, atol=1e-12)
    np.testing.assert_allclose(res.x1 * res.gamma1, res.x2 * res.gamma2, rtol=1e-7)

    # Another feed on the same tie-line gives the same equilibrium phase compositions.
    z2 = 0.25 * res.x1 + 0.75 * res.x2
    res2 = activity_lle_flash(298.15, z2, comps, "UNIFAC-LLE")
    assert res2.split and res2.converged
    np.testing.assert_allclose(res2.x1, res.x1, atol=1e-6)
    np.testing.assert_allclose(res2.x2, res.x2, atol=1e-6)
    assert res2.beta == pytest.approx(0.75, abs=1e-6)


def test_ternary_lle_nrtl():
    comps = add_components(["Water", "Ethanol", "n-Hexane"])
    bip = BIP(3)
    # Immiscible Water (0) / n-Hexane (2); miscible Ethanol (1) co-solvent
    bip.nrtl_cons[0, 2] = 9000.0
    bip.nrtl_cons[2, 0] = 9000.0
    bip.nrtl_alfa[0, 2] = bip.nrtl_alfa[2, 0] = 0.2
    z = [0.45, 0.10, 0.45]
    res = activity_lle_flash(298.15, z, comps, nrtl, bip=bip)
    assert res.split and res.converged
    np.testing.assert_allclose((1.0 - res.beta) * res.x1 + res.beta * res.x2, z, atol=1e-12)
    np.testing.assert_allclose(res.x1 * res.gamma1, res.x2 * res.gamma2, rtol=1e-7)


def test_trace_component_gets_infinite_dilution_gammas():
    comps = add_components(["Water", "1-Octanol", "Toluene"])
    res = activity_lle_flash(298.15, [0.5, 0.5, 0.0], comps, "UNIFAC-LLE")
    assert res.split and res.converged
    assert res.x1[2] == 0.0 and res.x2[2] == 0.0
    assert np.all(np.isfinite(res.gamma1)) and np.all(np.isfinite(res.gamma2))
    assert res.gamma1[2] > 1.0 and res.gamma2[2] > 1.0
    assert res.gamma1[2] != pytest.approx(res.gamma2[2], rel=0.1)


def test_solid_solubility_pure_and_cosolvent():
    nap = Component.from_database("Naphthalene")
    water = Component.from_database("Water")
    eth = Component.from_database("Ethanol")
    T = 298.15

    # Matches binary_solubility for pure solvent.
    bs = binary_solubility(T, nap.unifac_groups["UNIFAC"], water.unifac_groups["UNIFAC"], "UNIFAC",
                           ln_f=nap.solid_fugacity_ratio(T))
    ss = solid_solubility(T, nap, water, model="UNIFAC")
    assert ss.state == "sle" and ss.lle is None
    assert ss.x1 == pytest.approx(bs.x1, rel=1e-6)

    # Monotonically increases with Ethanol co-solvent fraction.
    sols = [solid_solubility(T, nap, [water, eth], [1.0 - f, f], model="UNIFAC").x1
            for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a < b for a, b in zip(sols, sols[1:]))


def test_solid_solubility_validation_and_slle():
    nap, water, octanol = add_components(["Naphthalene", "Water", "1-Octanol"])
    with pytest.raises(ValueError, match="x_solvent"):
        solid_solubility(298.15, nap, [water, octanol])
    with pytest.raises(ValueError, match="ln_f"):
        solid_solubility(298.15, nap.unifac_groups["UNIFAC"], water.unifac_groups["UNIFAC"])

    # Naphthalene in an immiscible Water/1-Octanol mixture triggers SLLE.
    ss = solid_solubility(298.15, nap, [water, octanol], [0.5, 0.5], model="UNIFAC-LLE")
    assert ss.state == "slle" and ss.lle is not None and ss.lle.split
