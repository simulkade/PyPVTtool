"""Binary solubility from UNIFAC and other activity models (pvttool.activity.solubility)."""
import numpy as np
import pytest

from pvttool import BIP, Component, groups, nrtl, wilson
from pvttool._constants import R
from pvttool.activity.solubility import binary_solubility, solid_fugacity_ratio, solid_vapor_pressure
from pvttool.activity.unifac import (
    UNIFAC_VARIANTS,
    extend_parameters,
    gamma_infinite,
    unifac_dortmund,
    unifac_gammas,
)

T = 298.15
TABLE = "UNIFAC 2.0"


def unifac_groups(smiles, variant):
    pytest.importorskip("ugropy")
    return groups.unifac_groups(smiles, variant)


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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


# --- any activity model ---------------------------------------------------------------------

def _component(name, smiles, variant):
    return Component.from_critical(name, 500.0, 4e6, 0.3,
                                   groups={variant: unifac_groups(smiles, variant)})


@pytest.mark.slow
@pytest.mark.parametrize("solute, solvent, ln_f", [
    ("CCCCCCCCO", "O", 0.0), ("CCO", "O", 0.0), ("c1ccc2ccccc2c1", "CCCCCCCCO", -1.15),
    ("c1ccc2cc3ccccc3cc2c1", "O", -25.0), ("CCCCO", "O", -1e-6), ("C" * 40, "CCCCCCCCO", 0.0),
])
def test_unifac_as_a_model_equals_its_table(solute, solvent, ln_f):
    a = binary_solubility(T, *_pair(solute, solvent, "Dortmund"), "Dortmund", ln_f)
    b = binary_solubility(T, _component("1", solute, "Dortmund"),
                          _component("2", solvent, "Dortmund"), unifac_dortmund, ln_f)
    assert a.state == b.state
    np.testing.assert_allclose([b.x1, b.x1_rich], [a.x1, a.x1_rich], rtol=1e-9)


def _margules(A):
    """ln gamma_i = A (1 - x_i)^2, which splits for A > 2."""
    def model(T, x, components, bip):
        return A * x[0] * x[1], np.exp(A * (1 - np.asarray(x)) ** 2)
    return model


@pytest.mark.parametrize("A", [2.02, 2.5, 4.0, 12.0])
def test_a_symmetric_model_has_its_analytic_binodal(A):
    """ln(x/(1-x)) = A (2x - 1)."""
    r = binary_solubility(T, None, None, _margules(A))
    assert r.state == "lle" and r.x1 + r.x1_rich == pytest.approx(1.0, abs=1e-9)
    assert np.log(r.x1 / (1 - r.x1)) == pytest.approx(A * (2 * r.x1 - 1), abs=1e-8)


def test_an_ideal_model():
    assert binary_solubility(T, None, None, _margules(0.0)).state == "miscible"
    r = binary_solubility(T, None, None, _margules(0.0), ln_f=-1.2)
    assert r.state == "sle" and r.x1 == pytest.approx(np.exp(-1.2), rel=1e-12)


def _nrtl_bip(tau12, tau21):
    bip = BIP(2)
    bip.nrtl_cons = R * T * np.array([[0.0, tau12], [tau21, 0.0]])
    bip.nrtl_alfa = np.array([[0.0, 0.2], [0.2, 0.0]])
    return bip


def test_nrtl_from_either_side():
    comps = Component.from_database_array(["1-Butanol", "Water"])
    bip, swapped = _nrtl_bip(0.5, 3.5), _nrtl_bip(3.5, 0.5)
    r = binary_solubility(T, *comps, nrtl, bip=bip)
    q = binary_solubility(T, *comps[::-1], nrtl, bip=swapped)
    assert r.state == q.state == "lle" and r.x1 < 0.1 < r.x1_rich
    assert [q.x1, q.x1_rich] == pytest.approx([1 - r.x1_rich, 1 - r.x1], rel=1e-8)
    a = [np.array([x, 1 - x]) * nrtl(T, np.array([x, 1 - x]), comps, bip)[1]
         for x in (r.x1, r.x1_rich)]
    np.testing.assert_allclose(a[0], a[1], rtol=1e-8)


def test_wilson_never_splits():
    bip = BIP(2)
    bip.wilson_cons = np.array([[1.0, 0.01], [0.02, 1.0]])
    assert binary_solubility(T, *Component.from_database_array(["1-Butanol", "Water"]), wilson,
                             bip=bip).state == "miscible"


# --- the fugacity ratio of a solid ----------------------------------------------------------

def test_fugacity_ratio_of_naphthalene():
    """Ideal solubility at 298.15 K: 0.30; measured in benzene: 0.296."""
    ln_f = solid_fugacity_ratio(T, 353.4, 19010.0)
    assert np.exp(ln_f) == pytest.approx(0.302, abs=0.002)
    r = binary_solubility(T, *_pair("c1ccc2ccccc2c1", "c1ccccc1", "UNIFAC"), "UNIFAC", ln_f)
    assert r.state == "sle" and r.x1 == pytest.approx(0.296, rel=0.05)


@pytest.mark.parametrize("dCp", [0.0, 40.0])
def test_fugacity_ratio_follows_the_enthalpy_of_fusion(dCp):
    """d ln F / dT = dH(T) / (R T^2), with dH(T) = dH_fus + dCp (T - Tm)."""
    Tm, dH, t, h = 400.0, 2e4, 320.0, 0.01
    slope = (solid_fugacity_ratio(t + h, Tm, dH, dCp)
             - solid_fugacity_ratio(t - h, Tm, dH, dCp)) / (2 * h)
    assert slope == pytest.approx((dH + dCp * (t - Tm)) / (R * t * t), rel=1e-7)


def test_fugacity_ratio_of_liquids_and_missing_values():
    ln_f = solid_fugacity_ratio(T, [250.0, T, 350.0, np.nan, 350.0], [1e4, 1e4, 1e4, 1e4, np.nan])
    assert ln_f[0] == ln_f[1] == 0.0 and ln_f[2] < 0 and np.all(np.isnan(ln_f[3:]))
    for bad in ((0.0, 300.0, 1e4), (300.0, -5.0, 1e4), (300.0, 350.0, -1.0)):
        with pytest.raises(ValueError, match="solid_fugacity_ratio"):
            solid_fugacity_ratio(*bad)


@pytest.mark.parametrize("tau12, tau21, alpha", [
    (4.63, 4.18, 0.45), (4.83, 3.37, 0.4), (3.33, 4.21, 0.45), (5.96, 3.50, 0.4),
    (5.11, 2.77, 0.45)])
def test_two_gaps_give_the_one_on_the_solvent_side(tau12, tau21, alpha):
    """NRTL with a large alpha can have three liquids.  The solvent-rich one is then saturated
    when the middle one forms, and no mixture lies below their common tangent."""
    bip = _nrtl_bip(tau12, tau21)
    bip.nrtl_alfa = np.array([[0.0, alpha], [alpha, 0.0]])

    def ln_a(x):
        return np.log([x, 1 - x]) + np.log(nrtl(T, np.array([x, 1 - x]), None, bip)[1])

    r = binary_solubility(T, None, None, nrtl, bip=bip)
    assert r.state == "lle"
    lean, rich = ln_a(r.x1), ln_a(r.x1_rich)
    np.testing.assert_allclose(lean, rich, atol=1e-7)
    xs = np.linspace(5e-4, 1 - 5e-4, 1999)
    tpd = np.array([np.dot([x, 1 - x], ln_a(x) - lean) for x in xs])
    assert tpd.min() > -1e-7
    assert np.all(np.diff([ln_a(x)[0] for x in xs[xs < r.x1]]) > 0)      # no gap before it
    solid = binary_solubility(T, None, None, nrtl, ln_f=lean[0] - 0.5, bip=bip)
    assert solid.state == "sle" and ln_a(solid.x1)[0] == pytest.approx(lean[0] - 0.5, abs=1e-9)


def test_solid_fugacity_ratio_warns_when_dcp_gives_positive_ln_f():
    with pytest.warns(RuntimeWarning, match="ln\\(f_S/f_L\\) > 0"):
        ln_f = solid_fugacity_ratio(200.0, 300.0, 5000.0, dCp=100.0)
    assert ln_f > 0.0


def test_solid_fugacity_ratio_entropy_mode():
    """dCp='entropy' yields -(dH_fus / (R Tm)) ln(Tm / T), strictly <= 0 for all T < Tm."""
    import warnings

    Tm, dH = 400.0, 20000.0
    Ts = np.array([100.0, 200.0, 298.15, 399.0, 400.0, 450.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ln_f = solid_fugacity_ratio(Ts, Tm, dH, dCp="entropy")
    expected = np.where(Ts >= Tm, 0.0, -(dH / (R * Tm)) * np.log(Tm / Ts))
    np.testing.assert_allclose(ln_f, expected, rtol=1e-14)
    assert np.all(ln_f[:4] < 0.0)
    assert ln_f[4] == 0.0 and ln_f[5] == 0.0

    # Verify van 't Hoff slope d ln F / dT = (dH_fus / Tm) / (R T)
    t, h = 300.0, 0.01
    slope = (solid_fugacity_ratio(t + h, Tm, dH, dCp="entropy")
             - solid_fugacity_ratio(t - h, Tm, dH, dCp="entropy")) / (2.0 * h)
    assert slope == pytest.approx((dH / Tm) / (R * t), rel=1e-8)

    with pytest.raises(ValueError, match="unknown dCp option"):
        solid_fugacity_ratio(300.0, Tm, dH, dCp="invalid")

    # Works via Component method and solid_solubility
    naph = Component.from_database("Naphthalene")
    assert naph.solid_fugacity_ratio(298.15, dCp="entropy") == pytest.approx(
        float(solid_fugacity_ratio(298.15, naph.Tm, naph.dH_fus, dCp="entropy")), rel=1e-14
    )
    from pvttool.activity.lle import solid_solubility
    s = solid_solubility(298.15, naph, Component.from_database("Benzene"), dCp="entropy")
    assert s.state == "sle" and 0.0 < s.x1 < 1.0


def test_solid_vapor_pressure():
    naph = Component.from_database("Naphthalene")
    p_liq = naph.vapor_pressure(298.15)
    p_sub = float(solid_vapor_pressure(298.15, p_liq, naph.Tm, naph.dH_fus))
    assert p_sub == pytest.approx(p_liq * np.exp(naph.solid_fugacity_ratio(298.15)), rel=1e-14)
    assert p_sub < p_liq
    assert naph.solid_vapor_pressure(298.15) == pytest.approx(p_sub, rel=1e-14)
    assert naph.solid_vapor_pressure(298.15, dCp="entropy") == pytest.approx(
        p_liq * np.exp(naph.solid_fugacity_ratio(298.15, dCp="entropy")), rel=1e-14
    )
    assert float(solid_vapor_pressure(naph.Tm + 10.0, p_liq, naph.Tm, naph.dH_fus)) == pytest.approx(p_liq)
    p_arr = solid_vapor_pressure([298.15, naph.Tm + 5.0], [p_liq, p_liq], naph.Tm, naph.dH_fus)
    assert p_arr.shape == (2,) and p_arr[0] < p_arr[1]
    with pytest.raises(ValueError, match="negative"):
        solid_vapor_pressure(298.15, -1.0, naph.Tm, naph.dH_fus)
