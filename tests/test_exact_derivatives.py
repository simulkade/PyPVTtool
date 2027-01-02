"""Exact 2nd-order Taylor-jet and analytical temperature derivatives across EOS and activity models."""

import dataclasses
import warnings

import numpy as np
import pytest

from pvttool import (
    BIP,
    UNIFAC_VARIANTS,
    Component,
    ThermoModel,
    add_components,
    add_mixture,
    gamma_phi,
    nrtl,
    ppr78eos,
    pr78eos,
    preos,
    psrkeos,
    srkeos,
    umr_pru_model,
    umrprueos,
    unifac,
    unifac_dortmund,
    unifac_excess_enthalpy,
    unifac_fv,
    unifac_model,
    uniquac,
    vtpr_model,
    vtpreos,
    wilson,
)
from pvttool._constants import R
from pvttool._jet import Jet2, jet_exp, jet_log, jet_outer, jet_sqrt
from pvttool.eos import _cubic, gamma_phi as gamma_phi_mod, ppr78, psrk, vtpr


def _fd_d1_d2(fn, T, h=1e-4):
    fp = np.asarray(fn(T + h), dtype=float)
    f0 = np.asarray(fn(T), dtype=float)
    fm = np.asarray(fn(T - h), dtype=float)
    return (fp - fm) / (2.0 * h), (fp - 2.0 * f0 + fm) / (h * h)


def _cstep_d1_d2(fn, T, h=1e-30):
    """Exact 1st derivative via complex step; 2nd derivative via central FD of complex-step d1."""
    def d1_of(t):
        return np.imag(fn(t + 1j * h)) / h

    d1 = d1_of(T)
    step = 1e-4
    d2 = (d1_of(T + step) - d1_of(T - step)) / (2.0 * step)
    return d1, d2


def _d2_from_d1(d1_fn, T, h=1e-4):
    return (np.asarray(d1_fn(T + h), dtype=float) - np.asarray(d1_fn(T - h), dtype=float)) / (2.0 * h)


def test_dt_constants_retired():
    assert not hasattr(_cubic, "_DT")
    assert not hasattr(gamma_phi_mod, "_DT")


def test_jet2_scalar_and_array_operations():
    T = 2.3
    x = Jet2(T, 1.0, 0.0)
    # f(T) = exp(log(T^2 + 1) / sqrt(T)) * (3 - 1 / T)
    j = jet_exp(jet_log(x * x + 1.0) / jet_sqrt(x)) * (3.0 - 1.0 / x)

    def f(t):
        return np.exp(np.log(t * t + 1.0) / np.sqrt(t)) * (3.0 - 1.0 / t)

    d1_ref, d2_ref = _cstep_d1_d2(f, T)
    assert j.v == pytest.approx(f(T), rel=1e-14)
    assert j.d1 == pytest.approx(d1_ref, rel=1e-13)
    assert j.d2 == pytest.approx(d2_ref, rel=1e-6)

    # Array ops including matmul and outer with scalar-zero derivatives.
    a = np.array([1.0, 2.0])
    u = Jet2(np.array([T, T * T]), np.array([1.0, 2.0 * T]), np.array([0.0, 2.0]))
    w = Jet2(np.array([2.0, 3.0]), 0.0, 0.0)
    out = jet_outer(u, w)
    np.testing.assert_allclose(out.v, np.outer(u.v, w.v), rtol=1e-14)
    np.testing.assert_allclose(out.d1, np.outer(u.d1, w.v), rtol=1e-14)
    np.testing.assert_allclose(out.d2, np.outer(u.d2, w.v), rtol=1e-14)
    mm = a @ out
    np.testing.assert_allclose(mm.d1, a @ out.d1, rtol=1e-14)
    mm_const = out @ w
    np.testing.assert_allclose(mm_const.d2, out.d2 @ w.v, rtol=1e-14)
    assert mm_const.T.v.shape == mm_const.v.shape


def test_alpha_functions_exact_derivatives():
    Tc = np.array([514.0, 647.1])
    m = np.array([0.85, 0.55])
    sa = _cubic.soave_alpha(m, Tc)
    T = 360.0
    j = sa._dT(T)
    d1, d2 = _cstep_d1_d2(sa, T)
    np.testing.assert_allclose(j.v, sa(T), rtol=1e-14)
    np.testing.assert_allclose(j.d1, d1, rtol=1e-13)
    np.testing.assert_allclose(j.d2, d2, rtol=1e-6)

    # Mathias-Copeman with nonzero c2, c3 including right at Tc +/- 1e-4 K.
    C = np.array([[1.2, -0.4, 0.8], [0.9, 0.3, -0.5]])
    mc = psrk._mathias_copeman_alpha(Tc, C)
    for t in (350.0, Tc[0] - 1e-4, Tc[0] + 1e-4):
        jm = mc._dT(t)
        h = 1e-5 if abs(t - Tc[0]) < 1e-2 else 1e-4
        d1m, _ = _fd_d1_d2(mc, t, h=h)
        d2m = _d2_from_d1(lambda tt: mc._dT(tt).d1, t, h=h)
        np.testing.assert_allclose(jm.v, mc(t), rtol=1e-14)
        np.testing.assert_allclose(jm.d1, d1m, rtol=1e-7)
        np.testing.assert_allclose(jm.d2, d2m, rtol=1e-7)

    # VTPR Twu (1991) alpha + Soave fallback.
    comps = add_components(["Ethanol", "n-Decane"])
    assert comps[0].twu_pr is not None
    ta = vtpr._vtpr_alpha(comps, np.array([c.Tc for c in comps]), np.array([c.acentric_factor for c in comps]))
    jt = ta._dT(350.0)
    d1t, d2t = _cstep_d1_d2(ta, 350.0)
    np.testing.assert_allclose(jt.v, ta(350.0), rtol=1e-14)
    np.testing.assert_allclose(jt.d1, d1t, rtol=1e-13)
    np.testing.assert_allclose(jt.d2, d2t, rtol=1e-6)


def test_ppr78_kij_exact_derivatives_and_single_warning():
    pair = add_components(["Methane", "Carbon dioxide"])
    kij = ppr78._kij(pair)
    T = 320.0
    j = kij._dT(T)
    d1, _ = _fd_d1_d2(kij, T, h=1e-3)
    d2 = _d2_from_d1(lambda t: kij._dT(t).d1, T, h=1e-3)
    np.testing.assert_allclose(j.v, kij(T), rtol=1e-14)
    np.testing.assert_allclose(j.d1, d1, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(j.d2, d2, rtol=1e-8, atol=1e-12)

    # Single warning per ppr78eos evaluation when |kij| > 1.
    ext = add_components(["Methane", "Carbon dioxide", "n-Decane", "Water"])
    mix = add_mixture(ext, 350.0, 3e6, [0.5, 0.3, 0.15, 0.05])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ppr78eos(mix, ThermoModel(eos=ppr78eos, phase=1))
    kij_warns = [w for w in caught if "|kij| exceeds 1.0" in str(w.message)]
    assert len(kij_warns) == 1


def test_nrtl_wilson_uniquac_exact_dT():
    comps = add_components(["Ethanol", "Water", "Acetone"])
    x = np.array([0.25, 0.45, 0.30])
    T = 330.0
    bip = BIP(3)
    off = 1.0 - np.eye(3)
    bip.nrtl_cons = np.array([[0.0, 3200.0, 1500.0], [4100.0, 0.0, 2900.0], [-800.0, 2100.0, 0.0]])
    bip.nrtl_tdep = np.array([[0.0, 2.5, -1.2], [-3.1, 0.0, 1.8], [0.9, -2.0, 0.0]])
    bip.nrtl_tdep2 = 1e-3 * np.array([[0.0, 1.0, -2.0], [2.0, 0.0, 0.5], [-1.0, 1.5, 0.0]])
    bip.nrtl_tdepm1 = 1e5 * np.array([[0.0, -1.0, 2.0], [1.5, 0.0, -0.5], [0.8, 1.2, 0.0]])
    bip.nrtl_tdeplog = np.array([[0.0, 150.0, -90.0], [-120.0, 0.0, 60.0], [75.0, -110.0, 0.0]])
    bip.nrtl_alfa = 0.28 * off
    bip.wilson_cons = np.array([[1.0, 0.45, 0.72], [0.65, 1.0, 0.38], [0.81, 0.52, 1.0]])
    bip.wilson_tdep = 5e-4 * off
    bip.uniquac_cons = np.array([[0.0, 1800.0, -600.0], [2400.0, 0.0, 1200.0], [900.0, 1700.0, 0.0]])
    bip.uniquac_tdep = np.array([[0.0, -1.5, 0.7], [2.1, 0.0, -0.8], [-0.4, 1.1, 0.0]])

    for model in (nrtl, wilson, uniquac):
        g0, gam = model(T, x, comps, bip)
        j, gam_j = model._dT(T, x, comps, bip)
        d1, _ = _fd_d1_d2(lambda t, m=model: m(t, x, comps, bip)[0], T, h=1e-3)
        d2 = _d2_from_d1(lambda t, m=model: m._dT(t, x, comps, bip)[0].d1, T, h=1e-3)
        assert j.v == pytest.approx(g0, rel=1e-13)
        np.testing.assert_allclose(gam_j, gam, rtol=1e-13)
        assert j.d1 == pytest.approx(d1, rel=1e-8)
        assert j.d2 == pytest.approx(d2, rel=1e-8)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_all_unifac_variants_exact_dT(variant):
    comps = add_components(["Ethanol", "Water", "Benzene"])
    x = np.array([0.2, 0.6, 0.2])
    T = 325.0
    m = unifac_model(variant)
    j, gam = m._dT(T, x, comps, None)
    g0, gam0 = m(T, x, comps, None)
    assert j.v == pytest.approx(g0, rel=1e-13)
    np.testing.assert_allclose(gam, gam0, rtol=1e-13)

    groups = [c.unifac_groups[variant] for c in comps]
    h_ex = unifac_excess_enthalpy(T, x, groups, variant)[0]
    assert -R * T**2 * j.d1 == pytest.approx(h_ex, rel=1e-12)
    d2 = _d2_from_d1(lambda t: m._dT(t, x, comps, None)[0].d1, T, h=1e-3)
    assert j.d2 == pytest.approx(d2, rel=1e-8)


def test_unifac_fv_umr_vtpr_ge_exact_dT():
    comps = add_components(["n-Hexane", "n-Hexadecane"])
    x = np.array([0.35, 0.65])
    T = 310.0
    j, gam = unifac_fv._dT(T, x, comps, None)
    g0, gam0 = unifac_fv(T, x, comps, None)
    d1, _ = _fd_d1_d2(lambda t: unifac_fv(t, x, comps, None)[0], T, h=1e-3)
    d2 = _d2_from_d1(lambda t: unifac_fv._dT(t, x, comps, None)[0].d1, T, h=1e-3)
    assert j.v == pytest.approx(g0, rel=1e-13)
    np.testing.assert_allclose(gam, gam0, rtol=1e-13)
    assert j.d1 == pytest.approx(d1, rel=1e-7)
    assert j.d2 == pytest.approx(d2, rel=1e-8)

    # Also verify exact dT hooks attached to UMR-PRU and VTPR internal ge_models.
    ew = add_components(["Ethanol", "Water"])
    xe = np.array([0.4, 0.6])
    for name, fn in (("UMR-PRU", umr_pru_model), ("VTPR", vtpr_model)):
        eos = fn("Dortmund")
        th = ThermoModel(eos=eos, phase=1)
        m0 = add_mixture(ew, 340.0, 2e5, xe)
        p0 = eos(m0, th)[4]
        h = 1e-3
        hp = eos(add_mixture(ew, 340.0 + h, 2e5, xe), th)[4]["HR"]
        hm = eos(add_mixture(ew, 340.0 - h, 2e5, xe), th)[4]["HR"]
        assert p0["Cp_R"] == pytest.approx((hp - hm) / (2.0 * h), rel=1e-5), name


def _benzene_water():
    comps = add_components(["Benzene", "Water"])
    mix = add_mixture(comps, 400.0, 8e5, [0.35, 0.65])
    off = 1.0 - np.eye(2)
    mix.bip.eos_cons = 0.08 * off
    mix.bip.eos_tdep = 3e-4 * off
    mix.bip.nrtl_cons = np.array([[0.0, 4000.0], [7000.0, 0.0]])
    mix.bip.nrtl_tdep = np.array([[0.0, 3.0], [-6.0, 0.0]])
    mix.bip.nrtl_alfa = 0.25 * off
    return mix


_EOS_CASES = [
    ("PR-vdW", ThermoModel(eos=preos, mixing_rule=1)),
    ("PR78-HV", ThermoModel(eos=pr78eos, mixing_rule=2, activity_model=nrtl)),
    ("SRK-MHV1", ThermoModel(eos=srkeos, mixing_rule=3, activity_model=nrtl)),
    ("SRK-MHV2", ThermoModel(eos=srkeos, mixing_rule=4, activity_model=nrtl)),
    ("PR-WS", ThermoModel(eos=preos, mixing_rule=5, activity_model=nrtl)),
    ("SRK-WS", ThermoModel(eos=srkeos, mixing_rule=5, activity_model=nrtl)),
    ("PR-MHV1-UNIFAC", ThermoModel(eos=preos, mixing_rule=3, activity_model=unifac)),
    ("PR-MHV1-FV", ThermoModel(eos=preos, mixing_rule=3, activity_model=unifac_fv)),
    ("PSRK", ThermoModel(eos=psrkeos)),
    ("UMR-PRU", ThermoModel(eos=umrprueos)),
    ("VTPR", ThermoModel(eos=vtpreos)),
]


@pytest.mark.parametrize("phase", [1, 2], ids=["liquid", "vapour"])
@pytest.mark.parametrize("name, thermo", _EOS_CASES, ids=[c[0] for c in _EOS_CASES])
def test_cubic_eos_exact_residual_identities(name, thermo, phase):
    mix = _benzene_water()
    th = dataclasses.replace(thermo, phase=phase)
    T, P = mix.temperature, mix.pressure
    h = 1e-3

    def eval_at(t):
        m = dataclasses.replace(mix, temperature=t, pressure=P)
        m.mole_fraction, m.bip = mix.mole_fraction, mix.bip
        return th.eos(m, th)

    _, _, phi0, _, props = eval_at(T)
    _, _, phi1, _, p1 = eval_at(T + h)
    _, _, phi2, _, p2 = eval_at(T - h)
    g1 = float(mix.mole_fraction @ np.log(phi1))
    g2 = float(mix.mole_fraction @ np.log(phi2))
    hr_fd = -R * T**2 * (g1 - g2) / (2.0 * h)
    cp_fd = (p1["HR"] - p2["HR"]) / (2.0 * h)
    assert props["HR"] == pytest.approx(hr_fd, rel=1e-6), name
    assert props["Cp_R"] == pytest.approx(cp_fd, rel=1e-4, abs=1e-3), name


def test_gamma_phi_exact_excess_enthalpy_and_near_tc():
    comps = add_components(["Ethanol", "Water"])
    x = np.array([0.4, 0.6])
    T = 320.0
    th = ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund, phase=1)
    hr_mix = gamma_phi(add_mixture(comps, T, 1e5, x), th)[3]
    pure = [gamma_phi(add_mixture([c], T, 1e5, [1.0]), th)[3] for c in comps]
    groups = [c.unifac_groups["Dortmund"] for c in comps]
    assert hr_mix - float(x @ pure) == pytest.approx(unifac_excess_enthalpy(T, x, groups, "Dortmund")[0], rel=1e-12)

    for model in (nrtl, wilson, uniquac, unifac_fv):
        bip = BIP(2)
        if model is nrtl:
            bip = BIP.from_database(comps, "NRTL")
        elif model is uniquac:
            bip = BIP.from_database(comps, "UNIQUAC")
        elif model is wilson:
            bip.wilson_cons = np.array([[1.0, 0.4], [0.7, 1.0]])
            bip.wilson_tdep = np.array([[0.0, 5e-4], [-3e-4, 0.0]])
        th_m = ThermoModel(eos=gamma_phi, activity_model=model, phase=1)
        m0 = add_mixture(comps, T, 1e5, x, bip)
        p0 = gamma_phi(m0, th_m)[4]
        h = 1e-3
        pp = gamma_phi(add_mixture(comps, T + h, 1e5, x, bip), th_m)[4]
        pm = gamma_phi(add_mixture(comps, T - h, 1e5, x, bip), th_m)[4]
        assert p0["Cp_R"] == pytest.approx((pp["HR"] - pm["HR"]) / (2.0 * h), rel=1e-5)

    # Very close to Tc: exact derivative has no finite-difference straddling issue.
    ethanol = comps[0]
    t_near = ethanol.Tc - 1e-8
    p_near = gamma_phi(add_mixture([ethanol], t_near, 1e5), th)[4]
    assert np.isfinite(p_near["HR"]) and np.isfinite(p_near["Cp_R"])


def test_custom_callables_without_dT_use_fallback():
    comps = add_components(["Ethanol", "Water"])
    x = np.array([0.4, 0.6])
    T = 330.0

    def margules(t, z, _comps, _bip=None):
        A = 0.8 + 120.0 / t
        lng = np.array([A * z[1] ** 2, A * z[0] ** 2])
        return float(z @ lng), np.exp(lng)

    # Custom activity model with cubic MHV1 and with gamma_phi.
    mix = add_mixture(comps, T, 2e5, x)
    th_c = ThermoModel(eos=preos, mixing_rule=3, activity_model=margules, phase=1)
    p_c = preos(mix, th_c)[4]
    h = 1e-3
    hp = preos(add_mixture(comps, T + h, 2e5, x), th_c)[4]["HR"]
    hm = preos(add_mixture(comps, T - h, 2e5, x), th_c)[4]["HR"]
    assert p_c["Cp_R"] == pytest.approx((hp - hm) / (2.0 * h), rel=1e-4)

    th_g = ThermoModel(eos=gamma_phi, activity_model=margules, phase=1)
    p_g = gamma_phi(mix, th_g)[4]
    assert np.isfinite(p_g["HR"]) and np.isfinite(p_g["Cp_R"])

    # Custom alpha function without _dT.
    Tc = np.array([c.Tc for c in comps])
    custom_alpha = lambda t: (Tc / t) ** 0.5  # noqa: E731
    res = _cubic.evaluate(mix, ThermoModel(eos=preos, phase=1), _cubic.PR, custom_alpha)
    assert np.isfinite(res[3]) and np.isfinite(res[4]["Cp_R"])

    # Subclass overriding vapor_pressure.
    class CustomComp(Component):
        def vapor_pressure(self, t: float) -> float:
            return super().vapor_pressure(t)

    eth_sub = CustomComp(**dataclasses.asdict(comps[0]))
    p_sub = gamma_phi(add_mixture([eth_sub], 320.0, 1e5), th_g)[4]
    p_std = gamma_phi(add_mixture([comps[0]], 320.0, 1e5), th_g)[4]
    assert p_sub["HR"] == pytest.approx(p_std["HR"], rel=1e-6)
    assert p_sub["Cp_R"] == pytest.approx(p_std["Cp_R"], rel=1e-4)
