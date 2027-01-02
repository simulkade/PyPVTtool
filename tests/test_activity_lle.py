"""Tests for multicomponent activity_lle_flash and co-solvent solid_solubility."""

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    activity_lle_flash,
    binary_solubility,
    nrtl,
    solid_solubility,
    unifac_fv,
    uniquac,
)
from pvttool.activity import UnifacError


@pytest.mark.parametrize("variant", ["UNIFAC", "UNIFAC-LLE", "Dortmund"])
def test_binary_activity_lle_matches_binary_solubility_unifac(variant):
    but, water = Component.from_database_array(["1-Butanol", "Water"])
    bs = binary_solubility(298.15, but.groups[variant], water.groups[variant], variant)
    assert bs.state == "lle"
    z = [0.5 * (bs.x1 + bs.x1_rich), 1.0 - 0.5 * (bs.x1 + bs.x1_rich)]
    res = activity_lle_flash(298.15, z, [but, water], variant)
    assert res.split and res.converged
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([bs.x1, bs.x1_rich], abs=1e-6)
    np.testing.assert_allclose(res.x1 * res.gamma1, res.x2 * res.gamma2, rtol=1e-7)
    np.testing.assert_allclose((1.0 - res.beta) * res.x1 + res.beta * res.x2, z, atol=1e-12)


@pytest.mark.parametrize("model_name, model", [("NRTL", nrtl), ("UNIQUAC", uniquac)])
def test_binary_activity_lle_matches_binary_solubility_parametric(model_name, model):
    comps = Component.from_database_array(["1-Butanol", "Water"])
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
    comps = Component.from_database_array(["Toluene", "Water"])
    with pytest.warns(RuntimeWarning, match="aqueous"):
        bs = binary_solubility(298.15, comps[0], comps[1], unifac_fv)
    assert bs.state == "lle"
    z = [0.5 * (bs.x1 + bs.x1_rich), 1.0 - 0.5 * (bs.x1 + bs.x1_rich)]
    with pytest.warns(RuntimeWarning, match="aqueous"):
        res = activity_lle_flash(298.15, z, comps, unifac_fv)
    assert res.split and res.converged
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([bs.x1, bs.x1_rich], abs=1e-6)


def test_activity_lle_single_phase_miscible():
    comps = Component.from_database_array(["Ethanol", "Water"])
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
    comps = Component.from_database_array(names)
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


@pytest.mark.parametrize("names, T, model", [
    (["Nitromethane", "n-Hexane", "Water"], 312.9, "Dortmund"),
    (["Acetonitrile", "n-Hexane", "Water"], 298.15, "Dortmund"),
])
def test_two_of_three_liquids_are_not_reported_as_converged(names, T, model):
    comps = Component.from_database_array(names)
    with pytest.warns(RuntimeWarning, match="unstable against a third"):
        res = activity_lle_flash(T, [0.34, 0.33, 0.33], comps, model)
    assert res.split and not res.converged
    # the two liquids are in equilibrium; they are only not the whole answer
    np.testing.assert_allclose(res.x1 * res.gamma1, res.x2 * res.gamma2, rtol=1e-7)


def test_ternary_lle_nrtl():
    comps = Component.from_database_array(["Water", "Ethanol", "n-Hexane"])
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
    comps = Component.from_database_array(["Water", "1-Octanol", "Toluene"])
    res = activity_lle_flash(298.15, [0.5, 0.5, 0.0], comps, "UNIFAC-LLE")
    assert res.split and res.converged
    assert res.x1[2] == 0.0 and res.x2[2] == 0.0
    assert np.all(np.isfinite(res.gamma1)) and np.all(np.isfinite(res.gamma2))
    assert res.gamma1[2] > 1.0 and res.gamma2[2] > 1.0
    assert res.gamma1[2] != pytest.approx(res.gamma2[2], rel=0.1)


@pytest.mark.slow
def test_solid_solubility_rises_with_cosolvent():
    nap = Component.from_database("Naphthalene")
    water = Component.from_database("Water")
    eth = Component.from_database("Ethanol")
    T = 298.15

    # Monotonically increases with Ethanol co-solvent fraction.
    sols = [solid_solubility(T, nap, [water, eth], [1.0 - f, f], model="UNIFAC").x1
            for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a < b for a, b in zip(sols, sols[1:]))


def test_solid_solubility_validation_and_slle():
    nap, water, octanol = Component.from_database_array(["Naphthalene", "Water", "1-Octanol"])
    with pytest.raises(ValueError, match="x_solvent"):
        solid_solubility(298.15, nap, [water, octanol])
    with pytest.raises(ValueError, match="ln_f"):
        solid_solubility(298.15, nap.groups["UNIFAC"], water.groups["UNIFAC"])


#: Solids whose activity reaches the solid's only in a solute-rich liquid, or there as well.
SEVERAL_ROOTS = [
    ("n-Octadecane", "Methanol", 300.0, "lle", 0.00498),
    ("Biphenyl", "Ethylene Glycol", 340.0, "lle", 0.00656),
    ("1,4-Dichlorobenzene", "Water", 320.0, "lle", 0.00600),
    ("p-Cresol", "Water", 300.0, "lle", 0.0167),
    ("n-Octadecane", "Ethanol", 300.0, "sle", 0.02297),
    ("Naphthalene", "Water", 298.15, "sle", 2.1785e-6),
]


@pytest.mark.slow
@pytest.mark.parametrize("solute, solvent, T, state, x1", SEVERAL_ROOTS)
def test_solid_solubility_is_the_solvent_rich_one(solute, solvent, T, state, x1):
    solid, liquid, other = Component.from_database_array([solute, solvent, "Acetone"])
    ref = binary_solubility(T, solid, liquid, ln_f=solid.solid_fugacity_ratio(T))
    assert ref.x1 == pytest.approx(x1, rel=3e-3)
    # the mixed-solvent solver, with none of its second solvent, is independent of binary_solubility
    for r in (solid_solubility(T, solid, liquid), solid_solubility(T, solid, [liquid, other], [1.0, 0.0])):
        assert r.state == ref.state == state
        assert r.x1 == r.liquid[0] == pytest.approx(ref.x1, rel=1e-7)
        if state == "lle":
            assert r.lle.x2[0] == pytest.approx(ref.x1_rich, rel=1e-6)
            keep = r.liquid > 0.0
            np.testing.assert_allclose((r.lle.x1 * r.lle.gamma1)[keep], (r.lle.x2 * r.lle.gamma2)[keep], rtol=1e-7)


@pytest.mark.slow
def test_solid_solubility_in_a_mixed_solvent_stops_at_the_second_liquid():
    T = 300.0
    comps = Component.from_database_array(["n-Octadecane", "Methanol", "Ethanol"])
    r = solid_solubility(T, comps[0], comps[1:], [0.5, 0.5])
    assert r.state == "lle" and r.lle.beta == 0.0
    np.testing.assert_allclose(r.lle.x1 * r.lle.gamma1, r.lle.x2 * r.lle.gamma2, rtol=1e-7)
    assert np.log(r.lle.x1[0] * r.lle.gamma1[0]) < comps[0].solid_fugacity_ratio(T)

    def splits(factor):
        x1 = factor * r.x1
        return activity_lle_flash(T, [x1, 0.5 * (1 - x1), 0.5 * (1 - x1)], comps).split

    assert not splits(0.99) and splits(1.01)


@pytest.mark.slow
def test_solid_solubility_of_a_liquid_solute():
    hexane, acetone, water, ethanol, octanol = Component.from_database_array(
        ["n-Hexane", "Acetone", "Water", "Ethanol", "1-Octanol"])
    r = solid_solubility(298.15, hexane, [water, ethanol], [0.5, 0.5], ln_f=0.0)
    assert r.state == "lle" and r.lle.x2[0] > 0.9
    assert solid_solubility(298.15, acetone, [water, ethanol], [0.5, 0.5], ln_f=0.0).state == "miscible"
    with pytest.warns(RuntimeWarning, match="solvents do not mix"):
        r = solid_solubility(298.15, hexane, [water, octanol], [0.5, 0.5], ln_f=0.0)
    assert r.state == "fail" and np.isnan(r.x1)


@pytest.mark.slow
def test_solid_solubility_finds_a_gap_away_from_both_ends():
    # two liquids only between x1 = 0.21 and 0.37
    tetradecane, aniline, octanol = Component.from_database_array(["n-Tetradecane", "Aniline", "1-Octanol"])
    r = solid_solubility(359.09, tetradecane, [aniline, octanol], [0.8844, 0.1156], ln_f=0.0, model="Dortmund")
    assert r.state == "lle" and r.x1 == pytest.approx(0.205, abs=0.01)


@pytest.mark.slow
def test_solid_solubility_in_solvents_that_do_not_mix():
    T = 298.15
    nap, water, octanol = Component.from_database_array(["Naphthalene", "Water", "1-Octanol"])
    r = solid_solubility(T, nap, [water, octanol], [0.5, 0.5], model="UNIFAC-LLE")
    assert r.state == "slle" and 0.0 < r.lle.beta < 1.0
    np.testing.assert_allclose((1 - r.lle.beta) * r.lle.x1 + r.lle.beta * r.lle.x2, r.liquid, atol=1e-10)
    for x, gamma in ((r.lle.x1, r.lle.gamma1), (r.lle.x2, r.lle.gamma2)):    # both are saturated
        assert np.log(x[0] * gamma[0]) == pytest.approx(nap.solid_fugacity_ratio(T), abs=1e-8)


def test_in_two_liquids_avoids_underflow_in_lean_phase():
    """Ultra-hydrophobic solute where x1[0] underflows to 0 in the aqueous phase."""
    import math
    from pvttool.activity.lle import _in_two_liquids

    nap, water, octanol = Component.from_database_array(["Naphthalene", "Water", "1-Octanol"])

    def line(v: float) -> np.ndarray:
        return np.array([math.exp(v), -0.5 * math.expm1(v), -0.5 * math.expm1(v)])

    def model(T, x, components, bip=None):
        # Forces x[0] to be ~0 in phase 1 (aqueous) while remaining finite in phase 2 (octanol).
        lng = np.array([1000.0 * x[1], 4.0 * x[2] ** 2, 4.0 * x[1] ** 2])
        return float(x @ lng), np.exp(np.clip(lng, -700.0, 700.0))

    # Build a synthetic ActivityLLEResult where x1[0] == 0.0 while x2[0] > 0.0.
    from pvttool.activity import lle as lle_mod

    orig_flash = lle_mod._lle_flash

    def fake_flash(T, z, comps, m, bip, tol):
        x1 = np.array([0.0, 0.99, 0.01])
        x2 = np.array([z[0] * 2.0, 0.01, 0.99 - z[0] * 2.0])
        g1 = np.array([1e300, 1.0, 1.0])
        g2 = np.array([2.0, 1.0, 1.0])
        return lle_mod.ActivityLLEResult(
            x1=x1, x2=x2, beta=0.5, split=True, converged=True, gamma1=g1, gamma2=g2,
        ), None

    lle_mod._lle_flash = fake_flash
    try:
        res = _in_two_liquids(298.15, [nap, water, octanol], line, -20.0, -5.0, model, None, 1e-10)
    finally:
        lle_mod._lle_flash = orig_flash
    assert res.state == "slle" and res.x1 > 0.0
