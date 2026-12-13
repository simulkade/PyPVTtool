"""Vectorised pure-component cubic saturation (pvttool.eos.pure) and batch
gamma_inf (pvttool.activity.unifac.gamma_infinite_many)."""

import numpy as np
import pytest

from pvttool import ThermoModel, add_components, preos, srkeos
from pvttool.activity.unifac import gamma_infinite, gamma_infinite_many
from pvttool.eos.psrk import eos_vapor_pressure
from pvttool.eos.pure import (
    boiling_temperature,
    saturation_pressure,
    vaporization_enthalpy,
)

_NAMES = ["Benzene", "n-Hexane", "Water", "n-Decane"]


@pytest.mark.parametrize("eos, model", [("PR", preos), ("SRK", srkeos)])
def test_against_the_thermo_model_route(eos, model):
    """The vectorised solver agrees with the per-component ThermoModel solver."""
    comps = add_components(_NAMES)
    T = np.array([298.15, 320.0, 373.15, 450.0])
    p = saturation_pressure([c.Tc for c in comps], [c.Pc for c in comps],
                            [c.acentric_factor for c in comps], T, eos)
    ref = [eos_vapor_pressure(c, t, ThermoModel(eos=model)) for c, t in zip(comps, T)]
    # The ThermoModel route rounds Omega_a, Omega_b to 5-6 digits.
    np.testing.assert_allclose(p, ref, rtol=1e-4)


def test_low_reduced_temperature():
    """Tr = 0.35: the liquid root is ~1e-9 and the pressure still converges and
    is continuous in T."""
    Tc, Pc, w = 800.0, 1.5e6, 1.0
    T = np.linspace(270.0, 300.0, 7)
    p = saturation_pressure(Tc, Pc, w, T)
    assert np.all(np.isfinite(p)) and np.all(p < 1.0)
    # ln P is nearly linear in 1/T: its second differences are small
    slope = np.diff(np.log(p)) / np.diff(1.0 / T)
    assert np.all(slope < 0) and np.ptp(slope) < 0.05 * abs(slope.mean())


def test_supercritical_is_nan():
    p = saturation_pressure([500.0, 300.0], [4e6, 4e6], [0.2, 0.2], 350.0)
    assert np.isfinite(p[0]) and np.isnan(p[1])


def test_enthalpy_is_clapeyron():
    """dH_vap equals R T^2 dZ d ln P / dT by a central difference."""
    comps = add_components(["Benzene", "Ethanol"])
    Tc, Pc, w = ([c.Tc for c in comps], [c.Pc for c in comps],
                 [c.acentric_factor for c in comps])
    T, h = 330.0, 0.01
    p, dh = vaporization_enthalpy(Tc, Pc, w, T)
    dlnp = (np.log(saturation_pressure(Tc, Pc, w, T + h))
            - np.log(saturation_pressure(Tc, Pc, w, T - h))) / (2 * h)
    # dZ from the slope alone is not available here: check against benzene's
    # measured value instead, and Clapeyron to the ideal-gas order.
    assert 30e3 < dh[0] < 34e3          # benzene, about 31.7 kJ/mol at 330 K
    np.testing.assert_allclose(dh, 8.314462618 * T**2 * dlnp, rtol=0.05)


def test_boiling_temperature_inverts_the_pressure():
    comps = add_components(_NAMES)
    Tc, Pc, w = ([c.Tc for c in comps], [c.Pc for c in comps],
                 [c.acentric_factor for c in comps])
    tb = boiling_temperature(Tc, Pc, w)
    np.testing.assert_allclose(saturation_pressure(Tc, Pc, w, tb), 101325.0, rtol=1e-6)
    np.testing.assert_allclose(tb[0], 353.2, atol=2.0)   # benzene, measured 353.2 K


def test_gamma_infinite_many_matches_gamma_infinite():
    water, octanol = {16: 1}, {1: 1, 2: 7, 14: 1}
    solutes = [{9: 6}, {1: 1, 2: 1, 14: 1}, None, {9999: 1}]
    x = [[1.0, 0.0], [0.275, 0.725], [0.0, 1.0]]
    g, err = gamma_infinite_many(298.15, solutes, [water, octanol], x, "UNIFAC 2.0")
    assert g.shape == (4, 3)
    for i in (0, 1):
        for j, xs in enumerate(x):
            solv = [water, octanol] if all(xs) else ([water] if xs[0] else [octanol])
            xs_ = [v for v in xs if v] if not all(xs) else xs
            ref = gamma_infinite(298.15, solutes[i], solv, xs_, "UNIFAC 2.0")
            assert g[i, j] == pytest.approx(ref, rel=1e-10)
    assert err[:2] == [None, None]
    assert err[2] == "no groups" and np.isnan(g[2]).all()
    assert err[3].startswith("UnknownSubgroup") and np.isnan(g[3]).all()


def test_an_overflowed_row_does_not_stop_the_batch():
    # a diverging pressure iterate (qsproves T2: T/Tc 0.25 with an extreme omega) gave
    # A, B ~ 1e103, whose cubic coefficients overflow; eigvals then raised on the batch
    from pvttool.eos.pure import _roots

    A = np.array([3.10532868e103, 0.05])
    B = np.array([7.88270606e102, 0.004])
    zl, zv, n_real = _roots(A, B, 2.0, -1.0)
    assert np.isnan(zl[0]) and np.isnan(zv[0]) and n_real[0] == 0
    ref = _roots(A[1:], B[1:], 2.0, -1.0)
    assert zl[1] == ref[0][0] and zv[1] == ref[1][0]
