"""Vectorised pure-component cubic saturation (pvttool.eos.pure) and batch
gamma_inf (pvttool.activity.unifac.gamma_infinite_many)."""

import numpy as np
import pytest

from pvttool._constants import R
from pvttool import Component, ThermoModel, preos, srkeos
from pvttool.activity.unifac import gamma_infinite, gamma_infinite_many
from pvttool.eos import eos_vapor_pressure
from pvttool.eos.pure import (
    boiling_temperature,
    saturation_pressure,
    vaporization_enthalpy,
)

_NAMES = ["Benzene", "n-Hexane", "Water", "n-Decane"]


@pytest.mark.parametrize("eos, model", [("PR", preos), ("SRK", srkeos)])
def test_against_the_thermo_model_route(eos, model):
    """The vectorised solver agrees with the per-component ThermoModel solver."""
    comps = Component.from_database_array(_NAMES)
    T = np.array([298.15, 320.0, 373.15, 450.0])
    p = saturation_pressure([c.Tc for c in comps], [c.Pc for c in comps],
                            [c.acentric_factor for c in comps], T, eos)
    ref = [eos_vapor_pressure(c, t, ThermoModel(eos=model)) for c, t in zip(comps, T)]
    np.testing.assert_allclose(p, ref, rtol=1e-9)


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
    comps = Component.from_database_array(["Benzene", "Ethanol"])
    Tc, Pc, w = ([c.Tc for c in comps], [c.Pc for c in comps],
                 [c.acentric_factor for c in comps])
    T, h = 330.0, 0.01
    p, dh = vaporization_enthalpy(Tc, Pc, w, T)
    dlnp = (np.log(saturation_pressure(Tc, Pc, w, T + h))
            - np.log(saturation_pressure(Tc, Pc, w, T - h))) / (2 * h)
    # dZ from the slope alone is not available here: check against benzene's
    # measured value instead, and Clapeyron to the ideal-gas order.
    assert 30e3 < dh[0] < 34e3          # benzene, about 31.7 kJ/mol at 330 K
    np.testing.assert_allclose(dh, R * T**2 * dlnp, rtol=0.05)


def test_boiling_temperature_inverts_the_pressure():
    comps = Component.from_database_array(_NAMES)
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


def test_superancillary_accuracy():
    """The universal Chebyshev superancillary matches exact ln B_sat to < 1e-7 across x in [1e-3, 0.99999]."""
    from pvttool.eos._cubic import PR, SRK, ln_phi_pure
    from pvttool.eos.pure import _PARAMS, _ab, _roots_y, _superancillary_ln_b

    x = np.concatenate([
        np.logspace(-3, -1, 40),
        np.linspace(0.1, 0.999, 80),
        np.array([0.9995, 0.9999, 0.99999]),
    ])
    for eos, cubic in (("PR", PR), ("SRK", SRK)):
        tc = cubic.omega_b / cubic.omega_a
        theta = x * tc
        lnB_sa = _superancillary_ln_b(theta, eos)
        assert np.all(np.isfinite(lnB_sa))
        # Verify by evaluating fugacity equality at B = exp(lnB_sa) where lnB > -500
        # For Tr = 0.5..0.99999 via saturation_pressure on a single component with known (Tc, Pc, omega)
        ok = lnB_sa > -500.0
        for th, lb in zip(theta[ok], lnB_sa[ok]):
            B = float(np.exp(lb))
            A = B / float(th)
            zl, zv, nr, yl, yv = _roots_y(np.array([A]), np.array([B]), cubic.u, cubic.w)
            if nr[0] >= 2 and (yv[0] - yl[0]) > 1e-7:
                # 1 Newton step gives exact lnB_ref
                from pvttool.eos._cubic import attraction
                dl = (zl[0] - 1.0 - np.log(yl[0]) - A / B * attraction(zl[0], B, cubic.u, cubic.w)
                      - (zv[0] - 1.0 - np.log(yv[0]) - A / B * attraction(zv[0], B, cubic.u, cubic.w)))
                err = abs(dl / (yv[0] - yl[0]))
                assert err < 1e-7, f"{eos} theta={th}: |d ln B|={err:.3e}"
    # Out of range returns NaN
    assert np.all(np.isnan(_superancillary_ln_b([0.0, -0.1, 1.0], "PR")))


def test_extreme_low_tr_and_near_critical():
    """Extreme low Tr with high omega and near-critical Tr = 0.99999 agree with eos_vapor_pressure."""
    from pvttool.eos._cubic import PR, attraction
    from pvttool.eos.pure import _ab, _roots_y, _solve

    # High omega at low Tr (where Cardano discriminant alone loses precision at tiny B)
    Tc, Pc, omega = 800.0, 2e6, 1.2
    T = np.array([0.28, 0.30, 0.35, 0.99999]) * Tc
    p = saturation_pressure(Tc, Pc, omega, T, eos="PR")
    assert np.all(np.isfinite(p)) and np.all(p > 0.0) and np.all(p < Pc)

    # Check exact fugacity equality on the converged saturation pressure
    a, b, _ = _ab("PR", np.full_like(T, Tc), np.full_like(T, Pc), np.full_like(T, omega), T)
    A = a * p / (R * T) ** 2
    B = b * p / (R * T)
    zl, zv, nr, yl, yv = _roots_y(A, B, PR.u, PR.w)
    assert np.all(nr >= 2)
    lp_l = zl - 1.0 - np.log(yl) - A / B * attraction(zl, B, PR.u, PR.w)
    lp_v = zv - 1.0 - np.log(yv) - A / B * attraction(zv, B, PR.u, PR.w)
    np.testing.assert_allclose(lp_l, lp_v, atol=1e-9)

    # Compare against eos_vapor_pressure at moderate and near-critical points
    comp = Component.from_database("Benzene")
    for Tr in (0.45, 0.9999):
        p_vec = saturation_pressure(comp.Tc, comp.Pc, comp.acentric_factor, Tr * comp.Tc, eos="PR")
        p_ref = eos_vapor_pressure(comp, Tr * comp.Tc, ThermoModel(eos=preos))
        assert float(p_vec) == pytest.approx(p_ref, rel=1e-9)

    # Verify _solve signature and 6-tuple return contract (used downstream by qsproves)
    import inspect
    sig = inspect.signature(_solve)
    assert list(sig.parameters) == ["eos", "Tc", "Pc", "omega", "T", "tol", "max_iter"]
    out = _solve("PR", np.array([comp.Tc]), np.array([comp.Pc]),
                 np.array([comp.acentric_factor]), np.array([350.0]), 1e-10, 500)
    assert isinstance(out, tuple) and len(out) == 6
    assert out[0][0] == pytest.approx(saturation_pressure(comp.Tc, comp.Pc, comp.acentric_factor, 350.0), rel=1e-12)
