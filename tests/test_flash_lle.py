"""Tests for liquid-liquid equilibrium flash."""

import dataclasses
import warnings

import numpy as np
import pytest

from pvttool import (
    Component,
    FlashOptions,
    LLEResult,
    Mixture,
    ThermoModel,
    lle_flash,
    psrkeos,
    stability_lle_test,
)
from pvttool.eos import mathias_copeman


def test_lle_flash_returns_valid_compositions():
    """lle_flash returns normalised compositions and fraction in [0,1]."""
    comps = Component.from_database_array(["Methanol", "Water"])
    mix = Mixture(comps, temperature=322.91, pressure=26131.0, mole_fraction=[0.5, 0.5])
    res = lle_flash(mix, ThermoModel(), FlashOptions())
    assert isinstance(res, LLEResult)
    assert res.converged
    assert 0.0 <= res.beta <= 1.0
    assert abs(res.x2.sum() - 1.0) < 1e-5
    assert abs(res.x1.sum() - 1.0) < 1e-5
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.beta = 0.5


def test_lle_flash_mass_balance():
    """Mass balance: z = beta*x2 + (1-beta)*x1."""
    comps = Component.from_database_array(["Methanol", "Water"])
    mix = Mixture(comps, temperature=322.91, pressure=26131.0, mole_fraction=[0.5, 0.5])
    res = lle_flash(mix, ThermoModel())
    z = mix.mole_fraction
    z_check = res.beta * res.x2 + (1.0 - res.beta) * res.x1
    np.testing.assert_allclose(z_check, z, atol=1e-12)


def _butanol_water(x):
    comps = Component.from_database_array(["1-Butanol", "Water"])
    for comp, cas, groups in zip(comps, ("71-36-3", "7732-18-5"), ({1: 1, 2: 3, 14: 1}, {16: 1})):
        comp.mathias_copeman = mathias_copeman(cas)
        comp.groups = {"PSRK": groups}
    mix = Mixture(comps, 298.15, 101325.0, mole_fraction=[x, 1.0 - x])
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
        res = lle_flash(mix, thermo)
    assert res.converged and res.split == splits
    if splits:
        assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([0.0230, 0.4463], abs=1e-4)
        assert 0.0 < res.beta < 1.0
        np.testing.assert_allclose(res.beta * res.x2 + (1.0 - res.beta) * res.x1, mix.mole_fraction, atol=1e-12)
    else:
        assert res.beta == 0.0
        np.testing.assert_array_equal(res.x1, mix.mole_fraction)


def test_phase_2_is_the_more_volatile_one_for_every_feed():
    phases = [lle_flash(*_butanol_water(x)) for x in (0.05, 0.2, 0.4)]
    for res in phases:
        np.testing.assert_allclose([res.x2, res.x1], [phases[0].x2, phases[0].x1], atol=1e-6)
