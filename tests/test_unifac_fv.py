"""Tests for entropic free-volume UNIFAC (UNIFAC-FV)."""

import numpy as np
import pytest

from pvttool import (
    Component,
    Mixture,
    ThermoModel,
    binary_solubility,
    bubble_pressure,
    gamma_phi,
    saturated_liquid_volume,
    unifac_fv,
)
from pvttool.activity import (
    UnifacError,
    extend_parameters,
    unifac_fv_gammas,
    unifac_fv_model,
    unifac_gammas,
)


def _hexane_hexadecane():
    comps = Component.from_database_array(["n-Hexane", "n-Hexadecane"])
    T = 298.15
    groups = [c.groups["UNIFAC"] for c in comps]
    vols = [float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc)) for c in comps]
    return comps, T, groups, vols


def test_unifac_fv_pure_limit_and_g_ert():
    _, T, groups, vols = _hexane_hexadecane()
    g0, gam0 = unifac_fv_gammas(T, [1.0, 0.0], groups, vols)
    assert g0 == pytest.approx(0.0, abs=1e-12)
    assert gam0[0] == pytest.approx(1.0, rel=1e-12)

    x = np.array([0.3, 0.7])
    g, gam = unifac_fv_gammas(T, x, groups, vols)
    assert g == pytest.approx(float(x @ np.log(gam)), rel=1e-12)


def test_unifac_fv_gibbs_duhem():
    _, T, groups, vols = _hexane_hexadecane()
    x = np.array([0.4, 0.6])
    dx = 1e-6
    g1 = np.log(unifac_fv_gammas(T, x + [dx, -dx], groups, vols)[1])
    g2 = np.log(unifac_fv_gammas(T, x + [-dx, dx], groups, vols)[1])
    assert abs(float(x @ (g1 - g2) / (2.0 * dx))) < 1e-7


def test_unifac_fv_improves_asymmetric_alkane_gamma_inf():
    """n-Hexane in n-Hexadecane at 298.15 K: measured gamma_inf ~ 0.904."""
    _, T, groups, vols = _hexane_hexadecane()
    _, gam_orig = unifac_gammas(T, [0.0, 1.0], groups, "UNIFAC")
    _, gam_fv = unifac_fv_gammas(T, [0.0, 1.0], groups, vols, "UNIFAC")
    assert abs(gam_fv[0] - 0.904) < abs(gam_orig[0] - 0.904)
    assert gam_fv[0] == pytest.approx(0.94, abs=0.05)


def test_unifac_fv_validation_errors():
    _, T, groups, vols = _hexane_hexadecane()
    with pytest.raises(ValueError, match="molar volumes"):
        unifac_fv_gammas(T, [0.5, 0.5], groups, [vols[0]])
    with pytest.raises(ValueError, match="positive and finite"):
        unifac_fv_gammas(T, [0.5, 0.5], groups, [vols[0], -1e-4])
    with pytest.raises(UnifacError, match="non-positive free volume"):
        unifac_fv_gammas(T, [0.5, 0.5], groups, [1e-6, vols[1]])
    with pytest.raises(ValueError, match="temperature"):
        unifac_fv_gammas(0.0, [0.5, 0.5], groups, vols)


def test_unifac_fv_integrates_with_gamma_phi_and_binary_solubility():
    comps = Component.from_database_array(["n-Hexane", "Ethanol"])
    mix = Mixture(comps, 323.15, 7e4, [0.5, 0.5])
    bub = bubble_pressure(mix, ThermoModel(eos=gamma_phi, activity_model=unifac_fv))
    assert bub.converged and 4e4 < bub.P < 1e5 and 0.4 < bub.incipient[0] < 0.9

    tol, water = Component.from_database_array(["Toluene", "Water"])
    with pytest.warns(RuntimeWarning, match="aqueous"):
        sol = binary_solubility(298.15, tol, water, unifac_fv)
    assert sol.state == "lle" and 0.0 < sol.x1 < sol.x1_rich < 1.0


@pytest.mark.parametrize("variant", ["Dortmund", "Dortmund 2.0", "NIST", "VTPR"])
def test_unifac_fv_rejects_tables_without_van_der_waals_volumes(variant):
    """Dortmund's n-hexane has r = 3.795, against 4.50 from van der Waals volumes: a wrong free volume."""
    comps, T, _, vols = _hexane_hexadecane()
    groups = [c.groups[variant] for c in comps]
    for table in (variant, extend_parameters(variant)):
        with pytest.raises(UnifacError, match="van der Waals"):
            unifac_fv_model(table)
        with pytest.raises(UnifacError, match="van der Waals"):
            unifac_fv_gammas(T, [0.5, 0.5], groups, vols, table)


@pytest.mark.parametrize("variant", ["UNIFAC", "UNIFAC-LLE", "UNIFAC 2.0", "PSRK"])
def test_unifac_fv_accepts_original_tables(variant):
    comps, T, groups, vols = _hexane_hexadecane()
    x = np.array([0.5, 0.5])
    expected = unifac_fv_gammas(T, x, groups, vols)[1]
    np.testing.assert_allclose(unifac_fv_model(extend_parameters(variant, variant=variant))(T, x, comps)[1], expected)


def test_unifac_fv_warns_only_for_aqueous_mixtures():
    import warnings

    comps, T, groups, vols = _hexane_hexadecane()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unifac_fv_gammas(T, [0.5, 0.5], groups, vols, "UNIFAC")
        unifac_fv_gammas(T, [0.5, 0.5], [{1: 2, 2: 4}, {16: 1}], [vols[0], vols[1]], "UNIFAC-LLE")

    # UNIFAC-LLE uses subgroup 17 for H2O (16 is P2).
    with pytest.warns(RuntimeWarning, match="aqueous"):
        unifac_fv_gammas(T, [0.5, 0.5], [{1: 2, 2: 4}, {17: 1}], [vols[0], 18.1e-6], "UNIFAC-LLE")

    # Pure water is not a mixture.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unifac_fv_gammas(T, [1.0], [{16: 1}], [18.1e-6], "UNIFAC")
