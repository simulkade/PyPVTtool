"""Tests for the simplified Cubic Plus Association (sCPA) equation of state."""

import dataclasses
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pytest

import pvttool
from pvttool import (
    BIP,
    CPA_SCHEMES,
    Component,
    CPAParameters,
    FlashOptions,
    Mixture,
    ThermoModel,
    add_components,
    add_mixture,
    bubble_temperature,
    cpa_model,
    cpa_monomer_fraction,
    cpa_parameters,
    cpaeos,
    eos_vapor_pressure,
    lle_flash,
    phase_envelope,
    phase_properties,
    srkeos,
    stability_lle_test,
    vle_flash,
)
from pvttool._constants import R
from pvttool.eos import cpa as cpa_mod
from pvttool.eos._association import has_donor
from pvttool.eos._roots import DensityRootError
from pvttool.flash._fluid import Fluid

_CPA_DATA = json.loads((Path(pvttool.__file__).parent / "data" / "cpa.json").read_text())["constants"]
_TIGHT_VP = {
    "Water", "Methanol", "Ethanol", "1-Propanol", "2-Propanol",
    "1-Butanol", "1-Pentanol", "1-Hexanol", "Ethylene glycol",
    "Acetic acid", "Propionic acid", "Carbon dioxide",
}


# ---------------------------------------------------------------------------
# Validation and parameter table
# ---------------------------------------------------------------------------

def test_cpa_parameters_validation():
    p = CPAParameters(a0=0.12277, b=1.4515e-5, c1=0.67359, epsilon=16655.0, beta=0.0692, scheme="4C")
    assert p.scheme in CPA_SCHEMES
    with pytest.raises(ValueError, match="a0"):
        CPAParameters(a0=0.0, b=1e-5, c1=0.5)
    with pytest.raises(ValueError, match="b"):
        CPAParameters(a0=0.1, b=-1e-5, c1=0.5)
    with pytest.raises(ValueError, match="c1"):
        CPAParameters(a0=0.1, b=1e-5, c1=math.nan)
    with pytest.raises(ValueError, match="epsilon"):
        CPAParameters(a0=0.1, b=1e-5, c1=0.5, epsilon=-1.0)
    with pytest.raises(ValueError, match="beta"):
        CPAParameters(a0=0.1, b=1e-5, c1=0.5, beta=-1e-3)
    with pytest.raises(ValueError, match="scheme"):
        CPAParameters(a0=0.1, b=1e-5, c1=0.5, scheme="9Z")
    with pytest.raises(ValueError, match="Tc"):
        CPAParameters(a0=0.1, b=1e-5, c1=0.5, Tc=0.0)


def test_cpa_model_and_state_validation():
    with pytest.raises(ValueError, match="combining_rule"):
        cpa_model(combining_rule="BAD")
    mix = add_mixture(add_components(["Water"]), T=300.0, p=1e5)
    th = ThermoModel(eos=cpaeos)
    with pytest.raises(ValueError, match="temperature"):
        cpaeos(dataclasses.replace(mix, temperature=-10.0), th)
    with pytest.raises(ValueError, match="pressure"):
        cpaeos(dataclasses.replace(mix, pressure=0.0), th)


def test_cpa_parameters_lookup_and_builtin_table():
    assert len(_CPA_DATA) == 14
    assert cpa_parameters("000-00-0") is None
    for cas, row in _CPA_DATA.items():
        c = Component.from_database(cas)
        assert c.cpa == cpa_parameters(cas)
        assert c.cpa is not None
        assert c.cpa.scheme == row["scheme"]
    # from_smiles override clears cpa when critical constants change
    w = Component.from_smiles("O", Tc=648.0)
    assert w.cpa is None


# ---------------------------------------------------------------------------
# Exact SRK reduction for non-associating systems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("phase", [1, 2], ids=["liquid", "vapor"])
def test_exact_srk_reduction_pure_and_mixture(phase):
    # Pure alkane
    pure = add_mixture(add_components(["n-Hexane"]), T=350.0, p=5e5)
    th_srk = ThermoModel(eos=srkeos, phase=phase)
    th_cpa = ThermoModel(eos=cpaeos, phase=phase)
    r_srk = srkeos(pure, th_srk)
    r_cpa = cpaeos(pure, th_cpa)
    assert r_cpa[0] == pytest.approx(r_srk[0], rel=1e-12)
    assert r_cpa[1] == pytest.approx(r_srk[1], rel=1e-12)
    np.testing.assert_allclose(r_cpa[2], r_srk[2], rtol=1e-12)
    assert r_cpa[3] == pytest.approx(r_srk[3], rel=1e-12)
    for k in r_srk[4]:
        assert r_cpa[4][k] == pytest.approx(r_srk[4][k], rel=1e-12)

    # Multicomponent hydrocarbon mixture with kij(T)
    comps = add_components(["Methane", "Propane", "n-Decane"])
    bip = BIP(3)
    bip.eos_cons = np.array([[0.0, 0.02, 0.05], [0.02, 0.0, 0.01], [0.05, 0.01, 0.0]])
    bip.eos_tdep = np.array([[0.0, -1e-4, 2e-4], [-1e-4, 0.0, 5e-5], [2e-4, 5e-5, 0.0]])
    mix = add_mixture(comps, T=300.0, p=4e6, mole_fraction=[0.5, 0.3, 0.2], bip=bip)
    r_srk = srkeos(mix, th_srk)
    r_cpa = cpaeos(mix, th_cpa)
    assert r_cpa[0] == pytest.approx(r_srk[0], rel=1e-12)
    assert r_cpa[1] == pytest.approx(r_srk[1], rel=1e-12)
    np.testing.assert_allclose(r_cpa[2], r_srk[2], rtol=1e-12)
    for k in r_srk[4]:
        assert r_cpa[4][k] == pytest.approx(r_srk[4][k], rel=1e-12)
    np.testing.assert_allclose(cpa_monomer_fraction(mix, th_cpa), np.ones(3), rtol=1e-15)


# ---------------------------------------------------------------------------
# Built-in 14 pure-component vapor pressures and water liquid volume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cas", sorted(_CPA_DATA))
def test_builtin_vapor_pressures(cas):
    c = Component.from_database(cas)
    T = max(0.65 * c.Tc, c.psat_T_range[0] + 10.0)
    if T > 0.85 * c.Tc:
        T = 0.75 * c.Tc
    p_ref = c.vapor_pressure(T)
    p_cpa = eos_vapor_pressure(c, T, ThermoModel(eos=cpaeos))
    rel_err = abs(p_cpa / p_ref - 1.0)
    # The database correlations of 1-octanol and 1-decanol are 3-4 % above the other published ones here;
    # test_higher_alcohol_vapor_pressures checks those two against a Wagner equation.
    limit = 0.03 if c.name in _TIGHT_VP else 0.08
    assert rel_err < limit, f"{c.name}: p_cpa={p_cpa:.4g}, p_ref={p_ref:.4g} ({rel_err:.2%})"


# Values as printed in the sources: a0 [Pa m^6/mol^2], b [m^3/mol], c1, epsilon [J/mol], beta, Tc [K].
_PUBLISHED_SETS = {
    # Folas, PhD thesis, DTU (2006), Table 1.4
    "2-Propanol": (1.0602, 6.410e-5, 0.9468, 21001.0, 9.1e-3, 508.30),
    "1-Octanol": (4.1582, 1.4845e-4, 1.1486, 26759.0, 0.14e-3, 652.50),
    # Oliveira et al., Fluid Phase Equilib. 267 (2008) 83, Table 2
    "1-Hexanol": (2.8386, 1.1313e-4, 0.96959, 22759.0, 1.6727e-3, 610.7),
    "1-Decanol": (5.3432, 1.8274e-4, 1.2921, 27226.0, 8.3873e-5, 689.6),
}


@pytest.mark.parametrize("name", sorted(_PUBLISHED_SETS))
def test_alcohol_parameters_match_the_published_tables(name):
    p = Component.from_database(name).cpa
    assert (p.a0, p.b, p.c1, p.epsilon, p.beta, p.Tc) == pytest.approx(_PUBLISHED_SETS[name], rel=1e-12)
    assert p.scheme == "2B"


@pytest.mark.parametrize("name", ["2-Propanol", "1-Hexanol"])
def test_alcohol_vapor_pressures_over_temperature(name):
    c = Component.from_database(name)
    for T in np.linspace(0.55, 0.85, 7) * c.Tc:
        assert eos_vapor_pressure(c, T, ThermoModel(eos=cpaeos)) == pytest.approx(c.vapor_pressure(T), rel=0.03)


# Vapor pressures [Pa] from the Wagner equations in Poling et al., The Properties of Gases and Liquids, 5th ed.
@pytest.mark.parametrize("name, p_ref, tol", [
    ("1-Octanol", {360: 1223.0, 400: 9464.0, 440: 43250.0, 480: 138000.0, 520: 343300.0, 560: 720100.0}, 0.025),
    ("1-Decanol", {380: 892.0, 420: 6518.0, 460: 28860.0, 500: 91050.0, 540: 227600.0, 580: 483800.0}, 0.045),
])
def test_higher_alcohol_vapor_pressures(name, p_ref, tol):
    c = Component.from_database(name)
    for T, p in p_ref.items():
        assert eos_vapor_pressure(c, T, ThermoModel(eos=cpaeos)) == pytest.approx(p, rel=tol), T


@pytest.mark.parametrize("name, v_exp", [
    ("2-Propanol", 76.9e-6), ("1-Hexanol", 125.6e-6), ("1-Octanol", 158.5e-6), ("1-Decanol", 191.5e-6),
])
def test_alcohol_liquid_molar_volumes_298K(name, v_exp):
    mix = add_mixture([Component.from_database(name)], T=298.15, p=101325.0)
    z_liq = cpaeos(mix, ThermoModel(eos=cpaeos, phase=1))[0]
    assert z_liq * R * 298.15 / 101325.0 == pytest.approx(v_exp, rel=0.035)


@pytest.mark.parametrize("rule, kij, x_water, tol", [
    ("CR1", -0.059, 0.275, 0.03),         # the thesis reports a deviation of 0.9 % from experiment
    ("ECR", -0.082, 0.275 * 0.346, 0.05),  # and of 65.4 % with this rule
])
def test_octanol_water_lle_reproduces_folas(rule, kij, x_water, tol):
    """Water in the 1-octanol phase with the k12 values of Folas (2006), Table 2.5."""
    bip = BIP(2)
    bip.eos_cons = np.array([[0.0, kij], [kij, 0.0]])
    mix = add_mixture(add_components(["1-Octanol", "Water"]), T=298.15, p=101325.0,
                      mole_fraction=[0.3, 0.7], bip=bip)
    x_a, x_b = lle_flash(mix, ThermoModel(eos=cpa_model(combining_rule=rule)))[:2]
    octanol_rich = x_a if x_a[0] > x_b[0] else x_b
    assert octanol_rich[1] == pytest.approx(x_water, rel=tol)


def test_water_liquid_molar_volume_298K():
    w = Component.from_database("Water")
    mix = add_mixture([w], T=298.15, p=101325.0)
    z_liq = cpaeos(mix, ThermoModel(eos=cpaeos, phase=1))[0]
    v_liq = z_liq * R * 298.15 / 101325.0
    assert v_liq == pytest.approx(18.07e-6, rel=0.02)


# ---------------------------------------------------------------------------
# Exact derivatives & thermodynamic consistency
# ---------------------------------------------------------------------------

def _consistency_cases():
    w = Component.from_database("Water")
    eth = Component.from_database("Ethanol")
    aa = Component.from_database("Acetic acid")
    eg = Component.from_database("Ethylene glycol")
    hex_ = Component.from_database("n-Hexane")
    co2 = Component.from_database("Carbon dioxide")
    co2_solv = dataclasses.replace(
        co2,
        cpa=CPAParameters(a0=co2.cpa.a0, b=co2.cpa.b, c1=co2.cpa.c1, scheme="2N"),
    )
    nh3_3b = Component.from_critical(
        "Ammonia-3B", Tc=405.65, Pc=11.3e6, acentric_factor=0.253, MW=0.01703,
        cpa=CPAParameters(a0=0.35, b=2.4e-5, c1=0.52, epsilon=14000.0, beta=0.04, scheme="3B"),
    )

    def with_kij(comps, z, T, P, k0=0.0, k1=0.0):
        bip = BIP(len(comps))
        if len(comps) == 2:
            bip.eos_cons[0, 1] = bip.eos_cons[1, 0] = k0
            bip.eos_tdep[0, 1] = bip.eos_tdep[1, 0] = k1
        return add_mixture(comps, T=T, p=P, mole_fraction=z, bip=bip)

    return {
        "pure_4C_water": (add_mixture([w], T=380.0, p=1.2e5), cpaeos),
        "pure_2B_ethanol": (add_mixture([eth], T=350.0, p=1.0e5), cpaeos),
        "pure_1A_acetic": (add_mixture([aa], T=390.0, p=1.0e5), cpaeos),
        "pure_3B_custom": (add_mixture([nh3_3b], T=300.0, p=1.0e6), cpaeos),
        "water_ethanol_CR1": (with_kij([w, eth], [0.6, 0.4], 360.0, 1.5e5), cpaeos),
        "water_acetic_CR1": (with_kij([w, aa], [0.55, 0.45], 385.0, 1.0e5), cpaeos),
        "water_eg_ECR": (
            with_kij([w, eg], [0.7, 0.3], 400.0, 1.5e5),
            cpa_model(combining_rule="ECR"),
        ),
        "water_hexane_kijT": (with_kij([w, hex_], [0.5, 0.5], 370.0, 2.0e5, 0.05, 1e-4), cpaeos),
        "ethanol_hexane_kijT": (with_kij([eth, hex_], [0.4, 0.6], 340.0, 1.0e5, 0.02, -5e-5), cpaeos),
        "water_co2_solvating": (
            with_kij([w, co2_solv], [0.9, 0.1], 320.0, 5.0e5, 0.08, 0.0),
            cpa_model(cross_assoc={("Water", "Carbon dioxide"): (14200.0, 0.01)}),
        ),
    }


@pytest.mark.parametrize("phase", [1, 2], ids=["liquid", "vapor"])
@pytest.mark.parametrize("name", list(_consistency_cases()))
def test_thermodynamic_consistency_and_exact_derivatives(name, phase):
    mix, eos_fn = _consistency_cases()[name]
    th = ThermoModel(eos=eos_fn, phase=phase)
    T, P = mix.temperature, mix.pressure
    x = mix.mole_fraction
    zl, zv, phi, HR, props = eos_fn(mix, th)
    Z = zl if phase == 1 else zv
    v = Z * R * T / P
    g = float(x @ np.log(phi))

    # GR and SR algebraic identities
    assert props["HR"] == HR
    assert props["GR"] == pytest.approx(R * T * g, rel=1e-11, abs=1e-9)
    assert props["SR"] == pytest.approx((props["HR"] - props["GR"]) / T, rel=1e-11, abs=1e-9)

    # Temperature finite differences at constant P
    h = 1e-3
    def at_TP(t, p):
        m = dataclasses.replace(mix, temperature=t, pressure=p)
        m.mole_fraction, m.bip = mix.mole_fraction, mix.bip
        z1, z2, ph, _, pr = eos_fn(m, th)
        zp = z1 if phase == 1 else z2
        return float(x @ np.log(ph)), zp * R * t / p, pr

    g_p, v_p, pr_p = at_TP(T + h, P)
    g_m, v_m, pr_m = at_TP(T - h, P)
    HR_fd = -R * T**2 * (g_p - g_m) / (2.0 * h)
    Cp_fd = (pr_p["HR"] - pr_m["HR"]) / (2.0 * h)
    hp = max(1e-3 * P, 1e-1)
    _, v_pp, _ = at_TP(T, P + hp)
    _, v_pm, _ = at_TP(T, P - hp)
    dVdP_fd = (v_pp - v_pm) / (2.0 * hp)
    dVdT_fd = (v_p - v_m) / (2.0 * h)
    Cv_fd = Cp_fd + R + T * dVdT_fd**2 / dVdP_fd

    assert props["HR"] == pytest.approx(HR_fd, rel=1e-6, abs=1e-2)
    assert props["Cp_R"] == pytest.approx(Cp_fd, rel=1e-5, abs=1e-2)
    assert props["Cv_R"] == pytest.approx(Cv_fd, rel=1e-5, abs=1e-2)

    # Direct P(T, v) finite differences for dP_dv and dP_dT
    def P_of_Tv(t, vol):
        a0, bi, c1, Tc, eps, beta, schemes = cpa_mod._component_params(mix.components)
        alpha = cpa_mod.soave_alpha(c1, Tc)
        ai = a0 * alpha(t)
        k = mix.bip.eos_cons + mix.bip.eos_tdep * t
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - 0.5 * (k + k.T))
        a_ = float(x @ aij @ x)
        b_ = float(x @ bi)
        _, _, w, D0, _, _ = cpa_mod._build_association(
            t, x, mix.components, bi, eps, beta, schemes, eos_fn.combining_rule, eos_fn.cross_assoc, False,
        )
        active = w > 0.0
        if not (len(w) and np.any(active) and np.any(D0[np.ix_(active, active)] > 0.0)):
            return R * t / (vol - b_) - a_ / (vol * (vol + b_))
        w_a = w[active]
        D0_a = D0[np.ix_(active, active)]
        return cpa_mod._pressure_and_dPdv(vol, t, a_, b_, w_a, D0_a, np.outer(w_a, w_a))[0]

    hv = 1e-6 * v
    ht = 1e-4 * T
    dPdv_fd = (P_of_Tv(T, v + hv) - P_of_Tv(T, v - hv)) / (2.0 * hv)
    dPdT_fd = (P_of_Tv(T + ht, v) - P_of_Tv(T - ht, v)) / (2.0 * ht)
    assert props["dP_dv"] == pytest.approx(dPdv_fd, rel=1e-7, abs=1e-5)
    assert props["dP_dT"] == pytest.approx(dPdT_fd, rel=1e-7, abs=1e-4)

    # Gibbs-Duhem for mixtures
    if len(mix.components) > 1:
        dx = 1e-6
        def ln_phi_at(z0):
            z = np.array([z0, 1.0 - z0])
            m = dataclasses.replace(mix, mole_fraction=z)
            m.bip = mix.bip
            return np.log(eos_fn(m, th)[2])

        dlnp = (ln_phi_at(x[0] + dx) - ln_phi_at(x[0] - dx)) / (2.0 * dx)
        assert float(x @ dlnp) == pytest.approx(0.0, abs=1e-6)


def test_phase_properties_six_identities():
    comps = add_components(["Water", "Ethanol"])
    mix = add_mixture(comps, T=340.0, p=2e5, mole_fraction=[0.6, 0.4])
    th = ThermoModel(eos=cpaeos)
    for phase in (1, 2):
        pp = phase_properties(mix, th, phase=phase)
        hT, hP = 1e-3, 100.0
        pp_Tp = phase_properties(dataclasses.replace(mix, temperature=340.0 + hT), th, phase=phase)
        pp_Tm = phase_properties(dataclasses.replace(mix, temperature=340.0 - hT), th, phase=phase)
        pp_Pp = phase_properties(dataclasses.replace(mix, pressure=2e5 + hP), th, phase=phase)
        pp_Pm = phase_properties(dataclasses.replace(mix, pressure=2e5 - hP), th, phase=phase)

        assert pp.Cp == pytest.approx((pp_Tp.H - pp_Tm.H) / (2 * hT), rel=1e-6)
        assert pp.S == pytest.approx(-(pp_Tp.G - pp_Tm.G) / (2 * hT), rel=1e-6)
        assert pp.molar_volume == pytest.approx((pp_Pp.G - pp_Pm.G) / (2 * hP), rel=1e-6)
        alpha_fd = (pp_Tp.molar_volume - pp_Tm.molar_volume) / (2 * hT) / pp.molar_volume
        kappa_fd = -(pp_Pp.molar_volume - pp_Pm.molar_volume) / (2 * hP) / pp.molar_volume
        assert pp.thermal_expansion == pytest.approx(alpha_fd, rel=1e-6)
        assert pp.compressibility == pytest.approx(kappa_fd, rel=1e-6)
        dH_dP = (pp_Pp.H - pp_Pm.H) / (2 * hP)
        assert pp.joule_thomson == pytest.approx(-dH_dP / pp.Cp, rel=1e-6)


# ---------------------------------------------------------------------------
# Physical hydrogen-bonding behavior, infinite dilution, flashes, edge cases
# ---------------------------------------------------------------------------

def test_acetic_acid_vapor_dimerization():
    aa = Component.from_database("Acetic acid")
    th_cpa = ThermoModel(eos=cpaeos, phase=2)
    th_srk = ThermoModel(eos=srkeos, phase=2)

    m_low = add_mixture([aa], T=391.0, p=101325.0)
    z_cpa = cpaeos(m_low, th_cpa)[1]
    z_srk = srkeos(m_low, th_srk)[1]
    x_mono_low = cpa_monomer_fraction(m_low, th_cpa)[0]
    assert z_cpa < 0.78
    assert x_mono_low < 0.65
    assert z_srk > 0.96

    m_high = add_mixture([aa], T=600.0, p=101325.0)
    z_high = cpaeos(m_high, th_cpa)[1]
    x_mono_high = cpa_monomer_fraction(m_high, th_cpa)[0]
    assert z_high > 0.97
    assert x_mono_high > 0.95


def test_water_hydrogen_bonding_liquid_vs_vapor():
    w = Component.from_database("Water")
    m_liq = add_mixture([w], T=298.15, p=101325.0)
    m_vap = add_mixture([w], T=500.0, p=101325.0)
    assert cpa_monomer_fraction(m_liq, phase=1)[0] < 0.05
    assert cpa_monomer_fraction(m_vap, phase=2)[0] > 0.95


@pytest.mark.parametrize("pair", [
    ("Ethanol", "Water"),
    ("Acetic acid", "Water"),
    ("n-Hexane", "Water"),
    ("Water", "n-Hexane"),
])
def test_infinite_dilution_limit(pair):
    comps = add_components(list(pair))
    th = ThermoModel(eos=cpaeos, phase=1)
    m_zero = add_mixture(comps, T=320.0, p=1e5, mole_fraction=[0.0, 1.0])
    m_tiny = add_mixture(comps, T=320.0, p=1e5, mole_fraction=[1e-9, 1.0 - 1e-9])
    phi_zero = cpaeos(m_zero, th)[2][0]
    phi_tiny = cpaeos(m_tiny, th)[2][0]
    assert phi_zero == pytest.approx(phi_tiny, rel=1e-6)


@pytest.mark.parametrize("pair, T", [
    (("Water", "n-Hexane"), 300.0),
    (("Water", "1-Butanol"), 298.15),
])
def test_lle_flash_converges(pair, T):
    comps = add_components(list(pair))
    mix = add_mixture(comps, T=T, p=101325.0, mole_fraction=[0.5, 0.5])
    th = ThermoModel(eos=cpaeos)
    flag, _, _, res = stability_lle_test(mix, th)
    assert res["overall"] == "unstable" and 2 in flag
    x1, x2, beta = lle_flash(mix, th, FlashOptions(accuracy=1e-8))
    assert 0.0 < beta < 1.0
    m1 = add_mixture(comps, T=T, p=101325.0, mole_fraction=x1)
    m2 = add_mixture(comps, T=T, p=101325.0, mole_fraction=x2)
    phi1 = cpaeos(m1, dataclasses.replace(th, phase=1))[2]
    phi2 = cpaeos(m2, dataclasses.replace(th, phase=1))[2]
    err = np.max(np.abs(np.log(x1 * phi1 / (x2 * phi2))))
    assert err < 1e-6


def test_vle_bubble_and_phase_envelope():
    th = ThermoModel(eos=cpaeos)
    opts = FlashOptions(accuracy=1e-8)

    # Ethanol + Water VLE flash and bubble temperature
    ew = add_components(["Ethanol", "Water"])
    m_ew = add_mixture(ew, T=355.0, p=101325.0, mole_fraction=[0.4, 0.6])
    y, x, V = vle_flash(m_ew, th, opts)
    assert 0.0 < V < 1.0
    phi_v = cpaeos(add_mixture(ew, T=355.0, p=101325.0, mole_fraction=y), dataclasses.replace(th, phase=2))[2]
    phi_l = cpaeos(add_mixture(ew, T=355.0, p=101325.0, mole_fraction=x), dataclasses.replace(th, phase=1))[2]
    assert np.max(np.abs(np.log(y * phi_v / (x * phi_l)))) < 1e-6
    T_bub, _, ok = bubble_temperature(m_ew, th, opts)
    assert ok and 345.0 < T_bub < 370.0

    # Acetic acid + Water VLE flash (two-phase window ~367.2..375.6 K at 1 atm)
    aw = add_components(["Acetic acid", "Water"])
    m_aw = add_mixture(aw, T=371.0, p=101325.0, mole_fraction=[0.5, 0.5])
    y2, x2, V2 = vle_flash(m_aw, th, opts)
    assert 0.0 < V2 < 1.0
    assert np.all(np.isfinite(y2)) and np.all(np.isfinite(x2))

    # Methanol + Propane phase envelope
    mp = add_components(["Methanol", "Propane"])
    m_mp = add_mixture(mp, T=300.0, p=1e5, mole_fraction=[0.3, 0.7])
    env = phase_envelope(m_mp, th)
    assert len(env.temperature) > 10
    assert np.all(np.isfinite(env.temperature)) and np.all(np.isfinite(env.pressure))


def test_root_solver_edge_cases_and_switches():
    w = Component.from_database("Water")
    th = ThermoModel(eos=cpaeos)

    # Very low pressure
    zl, zv, phi, HR, props = cpaeos(add_mixture([w], T=300.0, p=10.0), th)
    assert zl < zv and np.all(np.isfinite(phi)) and math.isfinite(HR)

    # Very high pressure (single root)
    zl, zv, phi, _, _ = cpaeos(add_mixture([w], T=300.0, p=1e8), th)
    assert zl == pytest.approx(zv, rel=1e-12) and np.all(np.isfinite(phi))

    # Supercritical (single root)
    zl, zv, phi, _, _ = cpaeos(add_mixture([w], T=1.5 * w.Tc, p=1e7), th)
    assert zl == pytest.approx(zv, rel=1e-12) and np.all(np.isfinite(phi))

    # Near-critical
    zl, zv, phi, _, props = cpaeos(add_mixture([w], T=0.98 * w.Tc, p=2e7), th)
    assert zl <= zv and np.all(np.isfinite(phi)) and all(math.isfinite(v) for v in props.values())

    # Switches
    mix = add_mixture(add_components(["Water", "Ethanol"]), T=350.0, p=1e5, mole_fraction=[0.5, 0.5])
    base = cpaeos(mix, th)
    no_res = cpaeos(mix, dataclasses.replace(th, residual_switch=0))
    assert no_res[:2] == base[:2] and np.array_equal(no_res[2], base[2])
    assert math.isnan(no_res[3]) and all(math.isnan(v) for v in no_res[4].values())
    no_fug = cpaeos(mix, dataclasses.replace(th, fugacity_switch=0))
    assert no_fug[3] == base[3] and no_fug[4] == base[4] and not no_fug[2].any()

    # Asymmetric kij acts by its symmetric part
    bip_asym, bip_sym = BIP(2), BIP(2)
    bip_asym.eos_cons[0, 1] = 0.2
    bip_sym.eos_cons[0, 1] = bip_sym.eos_cons[1, 0] = 0.1
    m_asym = add_mixture(add_components(["Water", "n-Hexane"]), T=350.0, p=1e5, bip=bip_asym)
    m_sym = add_mixture(add_components(["Water", "n-Hexane"]), T=350.0, p=1e5, bip=bip_sym)
    np.testing.assert_allclose(cpaeos(m_asym, th)[2], cpaeos(m_sym, th)[2], rtol=1e-12)
    assert cpaeos(m_asym, th)[3] == pytest.approx(cpaeos(m_sym, th)[3], rel=1e-12)


def test_a_hydrogen_bonding_compound_without_parameters_warns():
    th = ThermoModel(eos=cpaeos, phase=1)
    with pytest.warns(RuntimeWarning, match="'Phenol'.*Component.cpa"):
        cpaeos(add_mixture(add_components(["Phenol", "Water"]), T=350.0, p=1e5), th)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cpaeos(add_mixture(add_components(["Acetone", "Water", "n-Hexane"]), T=350.0, p=1e5), th)


@pytest.mark.parametrize("smiles, expected", [
    ("O", True), ("N", True), ("OCC", True), ("CC(=O)O", True), ("CNC", True), ("c1cc[nH]c1", True), ("OO", True),
    ("ON=O", True), ("[2H]O[2H]", True), ("C1COCCN1", True), ("CC%10CCCCN%10", True), ("C[NH+](C)C", True),
    ("COC", False), ("CC(=O)C", False), ("CN(C)C", False), ("N#N", False), ("O=O", False), ("C1COCCN1C", False),
    ("O=[N+]([O-])c1ccccc1", False), ("n1ccccc1", False), ("C1=NCCO1", False), ("CCCl", False), ("", False),
])
def test_has_donor(smiles, expected):
    assert has_donor(smiles) is expected


def test_has_donor_agrees_with_rdkit_on_the_database():
    Chem = pytest.importorskip("rdkit.Chem")
    from pvttool.classes.component import _identifiers

    pattern = Chem.MolFromSmarts("[#7,#8;!H0]")
    smiles = [v["smiles"] for v in _identifiers().values() if v.get("smiles")]
    assert len(smiles) > 400
    assert [s for s in smiles if Chem.MolFromSmiles(s).HasSubstructMatch(pattern) != has_donor(s)] == []


def test_only_an_absent_component_bonds():
    site = dict(a0=1.2, b=7e-5, c1=0.8, epsilon=18000.0, beta=0.02)
    donor, acceptor = add_components(["Chloroform", "Acetone"])
    donor.cpa, acceptor.cpa = CPAParameters(scheme="1P", **site), CPAParameters(scheme="1N", **site)
    phi = [cpaeos(add_mixture([donor, acceptor], T=330.0, p=1e5, mole_fraction=[x, 1.0 - x]),
                  ThermoModel(eos=cpaeos, phase=1))[2][0] for x in (0.0, 1e-9)]
    assert phi[0] == pytest.approx(phi[1], rel=1e-7)


def test_scheme_3b_is_an_alcohol():
    assert dict(CPA_SCHEMES["3B"]) == {"P": 1, "N": 2}


def test_a_flash_survives_a_state_without_a_density_root():
    def eos(mixture, thermo):
        if mixture.mole_fraction[0] > 0.9:
            raise DensityRootError("no root")
        return cpaeos(mixture, thermo)

    mix = add_mixture(add_components(["Ethanol", "Water"]), T=355.0, p=1.01325e5, mole_fraction=[0.3, 0.7])
    expected = vle_flash(mix, ThermoModel(eos=cpaeos))
    got = vle_flash(mix, ThermoModel(eos=eos))
    assert got[2] == pytest.approx(expected[2], abs=1e-7)

    fluid = Fluid(mix, ThermoModel(eos=eos))
    assert np.all(np.isnan(fluid.ln_phi(np.array([0.95, 0.05]), 1)[0]))
