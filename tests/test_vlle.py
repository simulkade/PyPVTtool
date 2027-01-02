"""Tests for three-phase vapor-liquid-liquid equilibrium flash (pvttool.flash.vlle)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pvttool import (
    FlashOptions,
    ThermoModel,
    add_components,
    add_mixture,
    cpaeos,
    gamma_phi,
    lle_flash,
    mathias_copeman,
    pcsafteos,
    psrkeos,
    umrprueos,
    unifac_dortmund,
    vle_flash,
    vlle_flash,
    vtpreos,
)
from pvttool.flash._fluid import LIQUID, VAPOR, Fluid
from pvttool.flash.stability import corners, feed_potential, run_trial
from pvttool.flash.vlle import _extra_corners, _solve_rr3


def _eval_ln_f(fluid: Fluid, x: np.ndarray, phase: int) -> tuple[np.ndarray, float]:
    """Return ``ln f_i = ln x_i + ln phi_i`` (ignoring absent components) and ``Z``."""
    xa = x[fluid.active]
    xa = xa / xa.sum()
    ln_phi, Z, _ = fluid.ln_phi(xa, phase)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(xa) + ln_phi, Z


def _check_vll_identities(mix, thermo, res):
    """Assert material balance, equal fugacities, Gibbs decrease, and global stability."""
    fluid = Fluid(mix, thermo)
    opts = FlashOptions()

    assert res.converged is True
    assert res.state == "VLL"
    assert res.n_phases == 3
    assert res.vapor is not None and res.liquid1 is not None and res.liquid2 is not None
    assert 0.0 < res.beta_v < 1.0
    assert 0.0 < res.beta_l1 < 1.0
    assert 0.0 < res.beta_l2 < 1.0
    assert res.beta_v + res.beta_l1 + res.beta_l2 == pytest.approx(1.0, abs=1e-12)

    # Phase mole fractions normalized and non-negative
    for comp_x in (res.vapor, res.liquid1, res.liquid2):
        assert np.all(comp_x >= 0.0)
        assert float(comp_x.sum()) == pytest.approx(1.0, abs=1e-12)

    # Material balance
    z_re = res.beta_v * res.vapor + res.beta_l1 * res.liquid1 + res.beta_l2 * res.liquid2
    np.testing.assert_allclose(z_re, mix.mole_fraction, atol=1e-11)

    # Equal fugacities across all three phases
    ln_f_v, Zv = _eval_ln_f(fluid, res.vapor, VAPOR)
    ln_f_l1, Zl1 = _eval_ln_f(fluid, res.liquid1, LIQUID)
    ln_f_l2, Zl2 = _eval_ln_f(fluid, res.liquid2, LIQUID)
    np.testing.assert_allclose(ln_f_v, ln_f_l1, atol=1e-6)
    np.testing.assert_allclose(ln_f_v, ln_f_l2, atol=1e-6)

    # Strict Gibbs energy decrease vs 1-phase feed, 2-phase VLE, and 2-phase LLE
    d_feed, _, _ = feed_potential(fluid)
    g_feed = float(fluid.z @ d_feed)
    assert res.gibbs < g_feed - 1e-8

    yv, xv, Vv = vle_flash(mix, thermo)
    if 0.0 < Vv < 1.0:
        g_vle = float((1.0 - Vv) * (xv[fluid.active] @ _eval_ln_f(fluid, xv, LIQUID)[0])
                      + Vv * (yv[fluid.active] @ _eval_ln_f(fluid, yv, VAPOR)[0]))
        assert res.gibbs <= g_vle - 1e-7

    l2, l1, Bl = lle_flash(mix, thermo)
    if 0.0 < Bl < 1.0:
        g_lle = float((1.0 - Bl) * (l1[fluid.active] @ _eval_ln_f(fluid, l1, LIQUID)[0])
                      + Bl * (l2[fluid.active] @ _eval_ln_f(fluid, l2, LIQUID)[0]))
        assert res.gibbs <= g_lle - 1e-7

    # Canonical ordering of the two liquids (matches lle_flash)
    w_full = fluid.full(fluid.ln_k_wilson())
    assert float((res.liquid2 - res.liquid1) @ w_full) >= -1e-12

    # Global tangent-plane stability: TPD >= -1e-8 from all liquid and vapor starts
    refs = [
        (np.log(np.maximum(res.liquid1[fluid.active], 1e-300)), float(Zl1)),
        (np.log(np.maximum(res.liquid2[fluid.active], 1e-300)), float(Zl2)),
        (np.log(np.maximum(res.vapor[fluid.active], 1e-300)), float(Zv)),
    ]
    starts = corners(fluid) + _extra_corners(fluid) + [fluid.ln_z + fluid.ln_k_wilson()]
    for phase in (LIQUID, VAPOR):
        for u in starts:
            tr = run_trial(fluid, ln_f_l1, float(Zl1), u, phase, opts, refs=refs)
            # Converged phase fugacities satisfy |ln f_k - ln f_ref| < opts.accuracy (1e-7), so TPD
            # evaluated at an existing phase can dip slightly below 0 within that tolerance.
            assert tr.tpd >= -max(1e-8, opts.accuracy), f"unstable trial found (phase={phase}, tpd={tr.tpd})"


def test_solve_rr3_kkt_and_extreme_values():
    """_solve_rr3 satisfies mass balance, KKT optimality, and resists overflow/underflow."""
    # 3-phase interior case
    z = np.array([0.35, 0.35, 0.30])
    u = np.array([
        [2.5, -2.5, -1.0],
        [-2.5, 2.5, -0.5],
        [-3.0, -0.5, 2.5],
    ])
    beta, x = _solve_rr3(z, u)
    assert float(beta.sum()) == pytest.approx(1.0, abs=1e-13)
    assert np.all(beta >= 0.0)
    np.testing.assert_allclose(x @ beta, z, atol=1e-13)
    for k in range(3):
        if beta[k] > 0.0:
            assert float(x[:, k].sum()) == pytest.approx(1.0, abs=1e-12)
        else:
            assert float(x[:, k].sum()) <= 1.0 + 1e-11

    # 2-phase active face (phase 1 strictly absent)
    u2 = np.array([
        [3.0, -10.0, -1.0],
        [-1.0, -10.0, 3.0],
        [0.0, -10.0, 0.0],
    ])
    beta2, x2 = _solve_rr3(z, u2)
    assert beta2[1] == 0.0
    assert beta2[0] > 0.0 and beta2[2] > 0.0
    assert float(beta2.sum()) == pytest.approx(1.0, abs=1e-13)
    np.testing.assert_allclose(x2 @ beta2, z, atol=1e-13)
    assert float(x2[:, 1].sum()) <= 1.0 + 1e-11

    # 1-phase active vertex
    u1 = np.array([
        [5.0, -5.0, -5.0],
        [5.0, -5.0, -5.0],
        [5.0, -5.0, -5.0],
    ])
    beta1, x1 = _solve_rr3(z, u1)
    np.testing.assert_allclose(beta1, [1.0, 0.0, 0.0], atol=1e-13)
    np.testing.assert_allclose(x1[:, 0], z, atol=1e-13)

    # Extreme log-K values (+/- 500) must not overflow or produce NaN
    u_ext = np.array([
        [500.0, -500.0, 0.0],
        [-500.0, 500.0, 0.0],
        [-500.0, -500.0, 500.0],
    ])
    beta_e, x_e = _solve_rr3(z, u_ext)
    assert np.all(np.isfinite(beta_e)) and np.all(np.isfinite(x_e))
    np.testing.assert_allclose(beta_e, z, atol=1e-12)
    np.testing.assert_allclose(x_e, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("eos_fn", [cpaeos, psrkeos, pcsafteos, vtpreos, umrprueos])
def test_vlle_water_hexane_methane(eos_fn):
    """Water + n-Hexane + Methane at 340 K, 1.5 MPa forms VLL across 5 EOS models."""
    comps = add_components(["Water", "n-Hexane", "Methane"])
    mix = add_mixture(comps, T=340.0, p=1.5e6, mole_fraction=[0.35, 0.35, 0.30])
    thermo = ThermoModel(eos=eos_fn)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = vlle_flash(mix, thermo)
    _check_vll_identities(mix, thermo, res)


def test_vlle_gamma_phi_water_hexane_ethanol():
    """Water + n-Hexane + Ethanol with gamma_phi(unifac_dortmund) at 332 K, 1 atm."""
    comps = add_components(["Water", "n-Hexane", "Ethanol"])
    mix = add_mixture(comps, T=332.0, p=101325.0, mole_fraction=[0.47, 0.47, 0.06])
    thermo = ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = vlle_flash(mix, thermo)
    _check_vll_identities(mix, thermo, res)


def test_tie_triangle_invariance():
    """Any convex combination of converged VLL phases yields identical compositions and exact weights."""
    comps = add_components(["Water", "n-Hexane", "Methane"])
    thermo = ThermoModel(eos=psrkeos)
    base_mix = add_mixture(comps, T=340.0, p=1.5e6, mole_fraction=[0.35, 0.35, 0.30])
    base = vlle_flash(base_mix, thermo)
    assert base.state == "VLL" and base.converged

    weights_list = [
        (0.15, 0.70, 0.15),   # (beta_v, beta_l1, beta_l2)
        (0.60, 0.15, 0.25),
        (0.20, 0.20, 0.60),
    ]
    for wv, wl1, wl2 in weights_list:
        z_new = wv * base.vapor + wl1 * base.liquid1 + wl2 * base.liquid2
        mix_new = add_mixture(comps, T=340.0, p=1.5e6, mole_fraction=z_new)
        res = vlle_flash(mix_new, thermo)
        assert res.state == "VLL" and res.converged
        assert res.beta_v == pytest.approx(wv, abs=1e-6)
        assert res.beta_l1 == pytest.approx(wl1, abs=1e-6)
        assert res.beta_l2 == pytest.approx(wl2, abs=1e-6)
        np.testing.assert_allclose(res.vapor, base.vapor, atol=1e-6)
        np.testing.assert_allclose(res.liquid1, base.liquid1, atol=1e-6)
        np.testing.assert_allclose(res.liquid2, base.liquid2, atol=1e-6)


def test_all_five_phase_regimes():
    """Verify L, V, VL (matches vle_flash), LL (matches lle_flash), and VLL states."""
    # Water + n-Hexane + Ethanol with gamma_phi(unifac_dortmund) at 1 atm
    comps = add_components(["Water", "n-Hexane", "Ethanol"])
    th = ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund)

    # LL regime: matches lle_flash including phase ordering
    mix_ll = add_mixture(comps, T=328.0, p=101325.0, mole_fraction=[0.45, 0.45, 0.10])
    res_ll = vlle_flash(mix_ll, th)
    assert res_ll.state == "LL" and res_ll.n_phases == 2 and res_ll.converged
    assert res_ll.vapor is None and res_ll.beta_v == 0.0
    l2_ref, l1_ref, b_ref = lle_flash(mix_ll, th)
    assert res_ll.beta_l2 == pytest.approx(b_ref, abs=1e-6)
    np.testing.assert_allclose(res_ll.liquid2, l2_ref, atol=1e-6)
    np.testing.assert_allclose(res_ll.liquid1, l1_ref, atol=1e-6)

    # VLL regime
    mix_vll = add_mixture(comps, T=332.0, p=101325.0, mole_fraction=[0.45, 0.45, 0.10])
    res_vll = vlle_flash(mix_vll, th)
    assert res_vll.state == "VLL" and res_vll.n_phases == 3 and res_vll.converged

    # VL regime: matches vle_flash
    mix_vl = add_mixture(comps, T=334.0, p=101325.0, mole_fraction=[0.47, 0.47, 0.06])
    res_vl = vlle_flash(mix_vl, th)
    assert res_vl.state == "VL" and res_vl.n_phases == 2 and res_vl.converged
    assert res_vl.liquid2 is None and res_vl.beta_l2 == 0.0
    y_ref, x_ref, V_ref = vle_flash(mix_vl, th)
    assert res_vl.beta_v == pytest.approx(V_ref, abs=1e-6)
    np.testing.assert_allclose(res_vl.vapor, y_ref, atol=1e-6)
    np.testing.assert_allclose(res_vl.liquid1, x_ref, atol=1e-6)

    # Single-phase L and V regimes
    mix_l = add_mixture(comps, T=300.0, p=101325.0, mole_fraction=[0.99, 0.0, 0.01])
    res_l = vlle_flash(mix_l, th)
    assert res_l.state == "L" and res_l.n_phases == 1 and res_l.converged
    assert res_l.beta_l1 == 1.0 and res_l.vapor is None and res_l.liquid2 is None
    np.testing.assert_allclose(res_l.liquid1, mix_l.mole_fraction, atol=1e-12)

    mix_v = add_mixture(comps, T=390.0, p=101325.0, mole_fraction=[0.3, 0.3, 0.4])
    res_v = vlle_flash(mix_v, ThermoModel(eos=psrkeos))
    assert res_v.state == "V" and res_v.n_phases == 1 and res_v.converged
    assert res_v.beta_v == 1.0 and res_v.liquid1 is None and res_v.liquid2 is None
    np.testing.assert_allclose(res_v.vapor, mix_v.mole_fraction, atol=1e-12)


def test_single_component_and_zero_trace_component():
    """Single-component feeds return L/V; zero-mole-fraction trace components stay 0."""
    water = add_components(["Water"])
    th = ThermoModel(eos=psrkeos)
    res_l = vlle_flash(add_mixture(water, T=300.0, p=101325.0), th)
    assert res_l.state == "L" and res_l.n_phases == 1 and res_l.converged
    assert res_l.beta_l1 == 1.0 and np.allclose(res_l.liquid1, [1.0])

    res_v = vlle_flash(add_mixture(water, T=450.0, p=101325.0), th)
    assert res_v.state == "V" and res_v.n_phases == 1 and res_v.converged
    assert res_v.beta_v == 1.0 and np.allclose(res_v.vapor, [1.0])

    # 4th trace component with z = 0.0 leaves split unchanged and stays 0.0 in every phase
    comps3 = add_components(["Water", "n-Hexane", "Methane"])
    comps4 = add_components(["Water", "n-Hexane", "Methane", "Ethanol"])
    base = vlle_flash(add_mixture(comps3, T=340.0, p=1.5e6, mole_fraction=[0.35, 0.35, 0.30]), th)
    res4 = vlle_flash(add_mixture(comps4, T=340.0, p=1.5e6, mole_fraction=[0.35, 0.35, 0.30, 0.0]), th)
    assert res4.state == "VLL" and res4.converged
    assert res4.vapor[3] == 0.0 and res4.liquid1[3] == 0.0 and res4.liquid2[3] == 0.0
    assert res4.beta_v == pytest.approx(base.beta_v, abs=1e-10)
    assert res4.beta_l1 == pytest.approx(base.beta_l1, abs=1e-10)
    assert res4.beta_l2 == pytest.approx(base.beta_l2, abs=1e-10)
    np.testing.assert_allclose(res4.vapor[:3], base.vapor, atol=1e-10)
    np.testing.assert_allclose(res4.liquid1[:3], base.liquid1, atol=1e-10)
    np.testing.assert_allclose(res4.liquid2[:3], base.liquid2, atol=1e-10)


def test_lle_matches_butanol_water():
    """Confirm consistency with existing 1-Butanol + Water PSRK LLE test."""
    comps = add_components(["1-Butanol", "Water"])
    for comp, cas, groups in zip(comps, ("71-36-3", "7732-18-5"), ({1: 1, 2: 3, 14: 1}, {16: 1})):
        comp.mathias_copeman = mathias_copeman(cas)
        comp.unifac_groups = {"PSRK": groups}
    mix = add_mixture(comps, T=298.15, p=101325.0, mole_fraction=[0.2, 0.8])
    res = vlle_flash(mix, ThermoModel(eos=psrkeos))
    assert res.state == "LL" and res.n_phases == 2 and res.converged
    assert sorted([res.liquid1[0], res.liquid2[0]]) == pytest.approx([0.0230, 0.4463], abs=1e-4)


@pytest.mark.parametrize("names, eos, T, p, z", [
    (["Methane", "n-Butane", "n-Decane"], psrkeos, 290.5312434917843, 1736989.8426745497,
     [0.3827123, 0.61288256, 0.00440514]),
    (["Water", "n-Hexane", "Methane"], psrkeos, 324.9800067446478, 58737.20954315918,
     [0.41390382, 0.04187642, 0.54421975]),
    (["Water", "n-Hexane", "Methane"], umrprueos, 309.9649478406342, 132610.3721305999,
     [0.29276931, 0.02913824, 0.67809244]),
])
def test_an_existing_phase_is_not_taken_for_a_third(names, eos, T, p, z):
    """The two phases differ in ln f by up to ``accuracy``, which is more than the -1e-9 of TPD_MIN."""
    mix, thermo = add_mixture(add_components(names), T=T, p=p, mole_fraction=z), ThermoModel(eos=eos)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = vlle_flash(mix, thermo)
    assert res.state == "VL" and res.converged
    exact = vlle_flash(mix, thermo, FlashOptions(accuracy=1e-10))
    assert exact.converged and exact.beta_v == pytest.approx(res.beta_v, abs=1e-5)


@pytest.mark.parametrize("eos", [gamma_phi, psrkeos])
def test_a_third_liquid_is_reported(eos):
    comps = add_components(["Nitromethane", "n-Hexane", "Water"])
    thermo = ThermoModel(eos=eos, activity_model=unifac_dortmund) if eos is gamma_phi else ThermoModel(eos=eos)
    with pytest.warns(RuntimeWarning, match="unstable against a third liquid"):
        res = vlle_flash(add_mixture(comps, T=300.0, p=2e5, mole_fraction=[0.34, 0.33, 0.33]), thermo)
    assert res.state == "LL" and not res.converged
