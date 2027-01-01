"""Tests for liquid-liquid equilibrium flash."""

import warnings

import numpy as np
import pytest

from pvttool import (
    FlashOptions,
    ThermoModel,
    add_components,
    add_mixture,
    add_thermo,
    lle_flash,
    mathias_copeman,
    psrkeos,
    stability_lle_test,
)


def test_lle_flash_returns_valid_compositions():
    """lle_flash returns normalised compositions and fraction in [0,1]."""
    comps = add_components(["Methanol", "Water"])
    mix = add_mixture(comps, T=322.91, p=26131.0)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    opts = FlashOptions()
    y2, x1, frac = lle_flash(mix, thermo, opts)
    assert 0.0 <= frac <= 1.0
    assert abs(y2.sum() - 1.0) < 1e-5
    assert abs(x1.sum() - 1.0) < 1e-5


def test_lle_flash_mass_balance():
    """Mass balance: z = frac*y2 + (1-frac)*x1."""
    comps = add_components(["Methanol", "Water"])
    mix = add_mixture(comps, T=322.91, p=26131.0)
    mix.mole_fraction = np.array([0.5, 0.5])
    thermo = add_thermo()
    y2, x1, frac = lle_flash(mix, thermo)
    z = mix.mole_fraction
    z_check = frac * y2 + (1.0 - frac) * x1
    np.testing.assert_allclose(z_check, z, atol=1e-12)


def _butanol_water(x):
    comps = add_components(["1-Butanol", "Water"])
    for comp, cas, groups in zip(comps, ("71-36-3", "7732-18-5"), ({1: 1, 2: 3, 14: 1}, {16: 1})):
        comp.mathias_copeman = mathias_copeman(cas)
        comp.unifac_groups = {"PSRK": groups}
    mix = add_mixture(comps, 298.15, 101325.0)
    mix.mole_fraction = np.array([x, 1.0 - x])
    return mix, ThermoModel(eos=psrkeos)


@pytest.mark.parametrize("x, splits", [
    (0.01, False), (0.05, True), (0.2, True), (0.4, True), (0.5, False)])
def test_butanol_water_splits_inside_its_miscibility_gap(x, splits):
    """PSRK's gap is 0.0230 to 0.4463 (from a scan for the common tangent of the Gibbs energy).  At
    0.05 and 0.40 the feed is metastable."""
    mix, thermo = _butanol_water(x)
    assert stability_lle_test(mix, thermo)[3]["overall"] == ("unstable" if splits else "stable")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x2, x1, frac = lle_flash(mix, thermo)
    if splits:
        assert sorted([x1[0], x2[0]]) == pytest.approx([0.0230, 0.4463], abs=1e-4)
        assert 0.0 < frac < 1.0
        np.testing.assert_allclose(frac * x2 + (1.0 - frac) * x1, mix.mole_fraction, atol=1e-12)
    else:
        assert frac == 0.0
        np.testing.assert_array_equal(x1, mix.mole_fraction)


def test_phase_2_is_the_more_volatile_one_for_every_feed():
    phases = [lle_flash(*_butanol_water(x))[:2] for x in (0.05, 0.2, 0.4)]
    for x2, x1 in phases:
        np.testing.assert_allclose([x2, x1], phases[0], atol=1e-6)
