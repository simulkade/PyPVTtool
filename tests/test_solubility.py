"""Binary solubility from UNIFAC (pvttool.activity.solubility)."""
import numpy as np
import pytest

from pvttool.activity.solubility import binary_solubility
from pvttool.activity.unifac import (
    UNIFAC_VARIANTS,
    extend_parameters,
    gamma_infinite,
    unifac_gammas,
)
from pvttool.groups import unifac_groups

T = 298.15
TABLE = "UNIFAC 2.0"


def _g(smiles):
    return unifac_groups(smiles, TABLE)


def test_water_octanol_lle_is_isoactive_and_matches_the_two_phase_split():
    r = binary_solubility(T, _g("CCCCCCCCO"), _g("O"), TABLE)
    assert r.state == "lle"
    assert r.x1 == pytest.approx(1.39e-4, rel=0.02)
    assert 1 - r.x1_rich == pytest.approx(0.263, abs=0.002)
    groups = [_g("CCCCCCCCO"), _g("O")]
    _, g_lean = unifac_gammas(T, [r.x1, 1 - r.x1], groups, TABLE)
    _, g_rich = unifac_gammas(T, [r.x1_rich, 1 - r.x1_rich], groups, TABLE)
    a_lean = np.array([r.x1, 1 - r.x1]) * g_lean
    a_rich = np.array([r.x1_rich, 1 - r.x1_rich]) * g_rich
    np.testing.assert_allclose(a_lean, a_rich, rtol=1e-7)


@pytest.mark.parametrize("smiles", ["CCCCCC", "ClC(Cl)(Cl)Cl", "CCCCCCCCCCCCCCCC"])
def test_a_sparingly_soluble_liquid_is_near_its_dilute_limit(smiles):
    r = binary_solubility(T, _g(smiles), _g("O"), TABLE)
    g_inf = float(np.atleast_1d(gamma_infinite(T, _g(smiles), [_g("O")], None, TABLE))[0])
    assert r.state == "lle"
    assert r.x1 == pytest.approx(1 / g_inf, rel=0.02)


@pytest.mark.parametrize("smiles", ["CCO", "CC(C)=O"])
def test_a_miscible_liquid_has_no_solubility(smiles):
    r = binary_solubility(T, _g(smiles), _g("O"), TABLE)
    assert r.state == "miscible" and np.isnan(r.x1)


def test_a_solid_saturates_where_its_activity_equals_the_fugacity_ratio():
    ln_f = np.log(0.3)
    r = binary_solubility(T, _g("c1ccc2ccccc2c1"), _g("O"), TABLE, ln_f=ln_f)
    assert r.state == "sle"
    groups = [_g("c1ccc2ccccc2c1"), _g("O")]
    _, g = unifac_gammas(T, [r.x1, 1 - r.x1], groups, TABLE)
    assert np.log(r.x1 * g[0]) == pytest.approx(ln_f, abs=1e-9)


def test_a_solid_whose_liquid_splits_first_oils_out():
    # F close to 1: butanol's lean binodal activity is below it, so the liquid forms first
    lle = binary_solubility(T, _g("CCCCO"), _g("O"), TABLE)
    r = binary_solubility(T, _g("CCCCO"), _g("O"), TABLE, ln_f=-1e-6)
    assert r.state == "lle" and r.x1 == pytest.approx(lle.x1)


WAX = {n: "C" * n for n in (24, 30, 40)}


def _pair(solute, solvent, variant):
    return unifac_groups(solute, variant), unifac_groups(solvent, variant)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
@pytest.mark.parametrize("n", list(WAX))
@pytest.mark.parametrize("ln_f", [-0.3, -5.0, -25.0])
def test_a_very_insoluble_solid_has_its_dilute_limit(variant, n, ln_f):
    """x far below the composition grid (1e-16): Henry's law, x = F / gamma_inf."""
    wax, water = _pair(WAX[n], "O", variant)
    r = binary_solubility(T, wax, water, variant, ln_f=ln_f)
    assert r.state == "sle" and np.isnan(r.x1_rich)
    ln_g = np.log(gamma_infinite(T, wax, [water], variant=variant))
    assert np.log(r.x1) == pytest.approx(ln_f - ln_g, abs=1e-6)


def test_a_high_melting_solid_below_the_grid():
    anthracene, water = _pair("c1ccc2cc3ccccc3cc2c1", "O", "UNIFAC")
    r = binary_solubility(T, anthracene, water, "UNIFAC", ln_f=-25.0)
    assert r.state == "sle" and r.x1 == pytest.approx(2.19e-18, rel=0.01)


def test_solubility_falls_steadily_with_the_fugacity_ratio():
    """No jump where x crosses the grid's lower end."""
    solute, water = _pair("CCCCCCCCCC", "O", "UNIFAC")
    ln_f = np.linspace(-0.5, -40.0, 60)
    x = [binary_solubility(T, solute, water, "UNIFAC", ln_f=f).x1 for f in ln_f]
    np.testing.assert_allclose(np.diff(np.log(x)), np.diff(ln_f), atol=1e-4)


@pytest.mark.parametrize("ln_f", [1e-9, 2.0, np.nan, -np.inf])
def test_an_impossible_fugacity_ratio_is_an_error(ln_f):
    with pytest.raises(ValueError, match="ln_f"):
        binary_solubility(T, _g("CCCCCC"), _g("O"), TABLE, ln_f=ln_f)


def test_a_solid_at_its_melting_point_in_a_miscible_solvent():
    r = binary_solubility(T, _g("CCO"), _g("O"), TABLE, ln_f=-1e-16)
    assert r.state == "sle" and r.x1 == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("variant", ["UNIFAC", "Dortmund", "PSRK"])
def test_a_narrow_gap_near_the_consolute_point_is_found(variant):
    """Tetracontane in octanol splits over a narrow range only; both phases are
    isoactive and the mixture between them is above the tangent line."""
    wax, octanol = _pair(WAX[40], "CCCCCCCCO", variant)
    r = binary_solubility(T, wax, octanol, variant)
    assert r.state == "lle" and 0.01 < r.x1_rich - r.x1 < 0.7
    a = np.array([[xi, 1 - xi] * unifac_gammas(T, [xi, 1 - xi], [wax, octanol], variant)[1]
                  for xi in (r.x1, r.x1_rich)])
    np.testing.assert_allclose(a[0], a[1], rtol=1e-9)
    xs = np.linspace(1e-4, 1 - 1e-4, 999)
    mix = np.array([xi * np.log(xi) + (1 - xi) * np.log(1 - xi)
                    + unifac_gammas(T, [xi, 1 - xi], [wax, octanol], variant)[0] for xi in xs])
    tangent = xs * np.log(a[0, 0]) + (1 - xs) * np.log(a[0, 1])
    assert np.min(mix - tangent) > -1e-10


def test_an_extended_table_gives_the_solubility_of_its_base():
    ext = extend_parameters("UNIFAC")
    solute, water = _pair("c1ccc2ccccc2c1", "O", "UNIFAC")
    for ln_f in (0.0, -2.0):
        a = binary_solubility(T, solute, water, "UNIFAC", ln_f)
        b = binary_solubility(T, solute, water, ext, ln_f)
        assert (a.x1, a.state) == (b.x1, b.state)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
@pytest.mark.parametrize("solute", ["CCCCCCCCO", "CCCCCCCCCCCCCCCC", WAX[40]])
def test_the_gap_is_the_same_from_either_side(variant, solute):
    """Water in a wax as well as the wax in water: 1 - x1_rich may be far below 1e-16."""
    a, b = _pair(solute, "O", variant)
    r, q = binary_solubility(T, a, b, variant), binary_solubility(T, b, a, variant)
    assert r.state == q.state == "lle"
    assert q.x1 == pytest.approx(1 - r.x1_rich, rel=1e-7)
    assert 1 - q.x1_rich == pytest.approx(r.x1, rel=1e-7, abs=2e-16)


@pytest.mark.parametrize("variant, T_, solute, solvent", [
    ("Dortmund", 345.5746434959135, "C1CCCCC1", "Clc1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl"),
    ("Dortmund 2.0", 369.67815551143343, "CCCCC", "Nc1ccccc1"),
])
def test_a_gap_narrower_than_the_old_grid(variant, T_, solute, solvent):
    r = binary_solubility(T_, *_pair(solute, solvent, variant), variant)
    assert r.state == "lle" and r.x1_rich - r.x1 < 0.25
