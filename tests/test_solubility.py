"""Binary solubility from UNIFAC (pvttool.activity.solubility)."""
import numpy as np
import pytest

from pvttool.activity.solubility import binary_solubility
from pvttool.activity.unifac import gamma_infinite, unifac_gammas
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
