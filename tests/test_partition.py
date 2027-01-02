"""Partition coefficients, Henry's law, transfer enthalpies, screening, and unit conversions."""
import math

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    Mixture,
    PartitionResult,
    ThermoModel,
    air_liquid_partition,
    air_water_partition,
    cpaeos,
    eos_vapor_pressure,
    gamma_infinite_many,
    gamma_phi,
    henrys_constant,
    liquid_liquid_partition,
    nrtl,
    octanol_water_partition,
    partition_coefficient,
    pcsafteos,
    pr78eos,
    psrkeos,
    unifac,
    unifac_dortmund,
    unifac_fv,
    uniquac,
    vtpreos,
    wilson,
)
from pvttool.activity import (
    air_liquid_transfer_enthalpy,
    excess_enthalpy_infinite_many,
    mass_conc_to_molar,
    mass_conc_to_mole_fraction,
    molar_to_mass_conc,
    molar_to_mole_fraction,
    mole_fraction_to_mass_conc,
    mole_fraction_to_molar,
    partition_many,
    solubility_many,
    solution_enthalpy,
    transfer_enthalpy,
)
from pvttool._constants import R

T = 298.15
V_W, V_O = 1.807e-5, 1.20e-4                   # water and wet octanol [m3/mol]
WATER, OCTANOL = {16: 1}, {1: 1, 2: 7, 14: 1}
BENZENE, HEXANE, NAPHTHALENE = {9: 6}, {1: 2, 2: 4}, {9: 8, 10: 2}
WET = [[1.0, 0.0], [0.27, 0.73]]


def test_the_triangle_closes_exactly():
    """K_ow = K_oa K_aw."""
    g, _ = gamma_infinite_many(T, [BENZENE, HEXANE, NAPHTHALENE], [WATER, OCTANOL], WET)
    p = np.array([12.7e3, 20.2e3, 37.0])
    k_ow = partition_coefficient(g[:, 1], V_O, g[:, 0], V_W)
    k_aw = air_water_partition(T, g[:, 0], V_W, p)
    k_oa = 1 / air_water_partition(T, g[:, 1], V_O, p)
    np.testing.assert_allclose(k_oa * k_aw, k_ow, rtol=1e-14)


def test_equal_fugacities():
    """The definition: c_a and c_b in the ratio K have one fugacity, x gamma p."""
    c_w, g_w, g_o, p = 1e-3, 2400.0, 3.0, 12.7e3
    c_o = c_w * partition_coefficient(g_o, V_O, g_w, V_W)
    c_air = c_w * air_water_partition(T, g_w, V_W, p)
    f = c_w * V_W * g_w * p
    assert c_o * V_O * g_o * p == pytest.approx(f, rel=1e-14)
    assert c_air * R * T == pytest.approx(f, rel=1e-14)


def test_benzene_against_measurements():
    """log K_ow 2.13, Henry's constant 557 Pa m3/mol."""
    g, _ = gamma_infinite_many(T, [BENZENE], [WATER, OCTANOL], WET, "UNIFAC 2.0")
    assert np.log10(partition_coefficient(g[0, 1], V_O, g[0, 0], V_W)) == pytest.approx(2.13,
                                                                                       abs=0.3)
    assert R * T * air_water_partition(T, g[0, 0], V_W, 12.69e3) == pytest.approx(557, rel=0.2)


def test_temperature_dependence_is_the_transfer_enthalpy():
    def ln_k(t):
        g, _ = gamma_infinite_many(t, [BENZENE], [WATER, OCTANOL], WET, "Dortmund")
        return np.log(partition_coefficient(g[0, 1], V_O, g[0, 0], V_W))

    d = 0.05
    slope = (ln_k(T + d) - ln_k(T - d)) / (1 / (T + d) - 1 / (T - d))
    h_w, h_o = excess_enthalpy_infinite_many(T, [BENZENE], [WATER, OCTANOL], WET, "Dortmund")[0][0]
    assert slope == pytest.approx(-(h_o - h_w) / R, rel=1e-5)


def test_lists_are_accepted():
    np.testing.assert_allclose(partition_coefficient([2.0, 4.0], 1e-4, [200.0, 400.0], 2e-5), 20.0)
    assert air_water_partition([280.0, 300.0], [1e3, 1e3], V_W, [1e3, 2e3]).shape == (2,)


# --- Henry's constant and air-liquid partition ----------------------------------------------

@pytest.mark.parametrize("model", [
    "UNIFAC 2.0",
    "Dortmund 2.0",
    ThermoModel(eos=gamma_phi, activity_model=unifac),
    ThermoModel(eos=psrkeos),
    ThermoModel(eos=vtpreos),
    ThermoModel(eos=cpaeos),
    ThermoModel(eos=pcsafteos),
])
def test_henrys_constant_and_air_liquid_partition_benzene(model):
    benz, wat = Component.from_database_array(["Benzene", "Water"])
    h_c = henrys_constant(benz, wat, T=T, model=model, basis="concentration")
    h_x = henrys_constant(benz, wat, T=T, model=model, basis="mole_fraction")
    k_aw = air_liquid_partition(benz, wat, T=T, model=model)
    assert h_c > 0 and h_x > 0 and k_aw == pytest.approx(h_c / (R * T), rel=1e-12)
    assert 50.0 < h_c < 5000.0


def test_henrys_constant_supercritical_gases_eos():
    wat = Component.from_database("Water")
    for gas_name in ("Carbon dioxide", "Methane"):
        gas = Component.from_database(gas_name)
        for eos in (psrkeos, pcsafteos):
            h_x = henrys_constant(gas, wat, T=T, model=ThermoModel(eos=eos), basis="mole_fraction")
            h_c = henrys_constant(gas, wat, T=T, model=ThermoModel(eos=eos), basis="concentration")
            assert math.isfinite(h_x) and h_x > 1e6
            assert math.isfinite(h_c) and h_c > 10.0


def test_henrys_constant_errors():
    benz, wat = Component.from_database_array(["Benzene", "Water"])
    with pytest.raises(ValueError, match="unknown basis"):
        henrys_constant(benz, wat, T=T, basis="bad")
    co2 = Component.from_database("Carbon dioxide")
    with pytest.raises(ValueError, match="critical temperature"):
        henrys_constant(co2, wat, T=320.0, model="UNIFAC")


# --- Liquid-liquid and octanol-water partitioning -------------------------------------------

@pytest.mark.parametrize("model", ["UNIFAC 2.0", "Dortmund 2.0"])
def test_octanol_water_partition_triangle_and_benzene(model):
    benz = Component.from_database("Benzene")
    res = octanol_water_partition(benz, T=T, model=model, compute_enthalpy=True)
    assert isinstance(res, PartitionResult)
    assert res.log10_K == pytest.approx(2.13, abs=0.45)
    assert res.log10_K == pytest.approx(math.log10(res.K), rel=1e-12)
    assert res.x_a[0] > 0.6 and res.x_b[0] < 0.01
    assert res.dH_transfer is not None and math.isfinite(res.dH_transfer)

    octl, wat = Component.from_database_array(["1-Octanol", "Water"])
    k_aw = air_liquid_partition(benz, [octl, wat], res.x_b, T=T, model=model, v_liquid=res.v_b)
    k_oa = 1.0 / air_liquid_partition(benz, [octl, wat], res.x_a, T=T, model=model, v_liquid=res.v_a)
    assert k_oa * k_aw == pytest.approx(res.K, rel=1e-12)

    dry = octanol_water_partition(benz, T=T, model=model, wet=False)
    np.testing.assert_allclose(dry.x_a, [1.0, 0.0])
    np.testing.assert_allclose(dry.x_b, [0.0, 1.0])


@pytest.mark.parametrize("eos", [psrkeos, vtpreos, cpaeos, pcsafteos])
def test_octanol_water_partition_eos_and_triangle(eos):
    benz, octl, wat = Component.from_database_array(["Benzene", "1-Octanol", "Water"])
    th = ThermoModel(eos=eos)
    res = octanol_water_partition(benz, T=T, model=th)
    assert 0.5 < res.log10_K < 4.5
    assert res.x_a[0] > 0.5 and res.x_b[0] < 0.01
    k_aw = air_liquid_partition(benz, [octl, wat], res.x_b, T=T, model=th, v_liquid=res.v_b)
    k_oa = 1.0 / air_liquid_partition(benz, [octl, wat], res.x_a, T=T, model=th, v_liquid=res.v_a)
    assert k_oa * k_aw == pytest.approx(res.K, rel=1e-12)


# --- Exact transfer and solution enthalpies -------------------------------------------------

def _fd_slope_invT(fn, t, h=0.05):
    return (math.log(fn(t + h)) - math.log(fn(t - h))) / (1.0 / (t + h) - 1.0 / (t - h))


def _nrtl_bip_3():
    bip = BIP(3)
    bip.nrtl_cons = np.array([[0.0, 1200.0, 4500.0], [900.0, 0.0, 2100.0], [6000.0, 3200.0, 0.0]])
    bip.nrtl_tdep = np.array([[0.0, 1.5, -2.0], [0.8, 0.0, -1.2], [-3.0, 0.5, 0.0]])
    bip.nrtl_alfa = np.array([[0.0, 0.3, 0.2], [0.3, 0.0, 0.3], [0.2, 0.3, 0.0]])
    return bip


def _uniquac_bip_3():
    bip = BIP(3)
    bip.uniquac_cons = np.array([[0.0, 500.0, 1800.0], [-200.0, 0.0, 800.0], [2200.0, 600.0, 0.0]])
    bip.uniquac_tdep = np.array([[0.0, 0.4, -0.5], [0.3, 0.0, -0.2], [-0.4, 0.1, 0.0]])
    return bip


def _wilson_bip_3():
    bip = BIP(3)
    bip.wilson_cons = np.array([[1.0, 0.4, 0.15], [0.7, 1.0, 0.5], [0.2, 0.8, 1.0]])
    bip.wilson_tdep = np.array([[0.0, 5e-4, 2e-4], [3e-4, 0.0, 4e-4], [1e-4, 6e-4, 0.0]])
    return bip


@pytest.mark.parametrize("model, bip_fn", [
    ("UNIFAC", None),
    ("Dortmund", None),
    (nrtl, _nrtl_bip_3),
    (uniquac, _uniquac_bip_3),
    (wilson, _wilson_bip_3),
    (ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund), None),
    (ThermoModel(eos=psrkeos), None),
    (ThermoModel(eos=vtpreos), None),
    (ThermoModel(eos=cpaeos), None),
    (ThermoModel(eos=pcsafteos), None),
])
def test_transfer_enthalpy_matches_vant_hoff(model, bip_fn):
    benz, octl, wat = Component.from_database_array(["Benzene", "1-Octanol", "Water"])
    bip = bip_fn() if bip_fn is not None else None
    xa, xb = np.array([0.73, 0.27]), np.array([0.0, 1.0])
    dh_ow = transfer_enthalpy(benz, octl, wat, xa, xb, T=T, model=model, bip=bip)
    dh_aw = air_liquid_transfer_enthalpy(benz, [octl, wat], xb, T=T, model=model, bip=bip)
    dh_oa = -air_liquid_transfer_enthalpy(benz, [octl, wat], xa, T=T, model=model, bip=bip)
    # Enthalpy triangle closure
    assert dh_ow == pytest.approx(dh_aw + dh_oa, rel=1e-9, abs=1e-6)

    # Check K_ow at fixed volumes against van 't Hoff slope
    slope_ow = _fd_slope_invT(
        lambda t: liquid_liquid_partition(benz, octl, wat, t, model, x_a=xa, x_b=xb, v_a=V_O, v_b=V_W, bip=bip).K,
        T,
    )
    assert slope_ow == pytest.approx(-dh_ow / R, rel=1e-5)

    # Check H_x (mole-fraction Henry's constant) against dH_aw
    slope_aw = _fd_slope_invT(
        lambda t: henrys_constant(benz, [octl, wat], xb, t, model, bip=bip, basis="mole_fraction"),
        T,
    )
    assert slope_aw == pytest.approx(-dh_aw / R, rel=1e-5)


def test_transfer_enthalpy_unifac_fv_and_solution_enthalpy():
    hex_c, hd_c, oct_c = Component.from_database_array(["n-Hexane", "n-Hexadecane", "n-Octane"])
    xa, xb = np.array([0.8, 0.2]), np.array([0.1, 0.9])
    dh = transfer_enthalpy(hex_c, hd_c, oct_c, xa, xb, T=T, model=unifac_fv)
    slope = _fd_slope_invT(
        lambda t: liquid_liquid_partition(hex_c, hd_c, oct_c, t, unifac_fv, x_a=xa, x_b=xb, v_a=1e-4, v_b=1e-4).K,
        T,
    )
    assert slope == pytest.approx(-dh / R, rel=1e-5)

    # Solution enthalpy (liquid & solid) for Naphthalene in Benzene
    naph, benz = Component.from_database_array(["Naphthalene", "Benzene"])
    h_liq = solution_enthalpy(naph, benz, T=T, model="Dortmund", solid=False)
    h_sol = solution_enthalpy(naph, benz, T=T, model="Dortmund", solid=True, dCp=0.0)
    h_sol_ent = solution_enthalpy(naph, benz, T=T, model="Dortmund", solid=True, dCp="entropy")
    assert h_sol == pytest.approx(h_liq + naph.dH_fus, rel=1e-12)
    assert h_sol_ent == pytest.approx(h_liq + naph.dH_fus * (T / naph.Tm), rel=1e-12)

    # EOS solution enthalpy vs van 't Hoff of gamma_inf = phi_inf / phi_pure
    wat = Component.from_database("Water")
    h_eos = solution_enthalpy(benz, wat, T=T, model=ThermoModel(eos=psrkeos))
    slope_g = _fd_slope_invT(lambda t: gamma_infinite_many(t, [benz], [wat], None, ThermoModel(eos=psrkeos))[0][0, 0], T)
    assert slope_g == pytest.approx(h_eos / R, rel=1e-5)


# --- Batch screening ------------------------------------------------------------------------

def test_batch_screening_gamma_solubility_and_partition():
    benz, hex_c, naph, octl, wat, ch4 = Component.from_database_array(
        ["Benzene", "n-Hexane", "Naphthalene", "1-Octanol", "Water", "Methane"]
    )
    # gamma_infinite_many with Components, UNIFAC, callable, and EOS
    g_u, err_u = gamma_infinite_many(T, [benz, None, naph], [wat, octl], WET, "UNIFAC 2.0")
    assert g_u.shape == (3, 2) and err_u[0] is None and err_u[1] == "no groups" and err_u[2] is None
    assert np.isnan(g_u[1]).all()

    g_p, err_p = gamma_infinite_many(T, [benz, ch4], [wat], None, ThermoModel(eos=psrkeos))
    assert err_p[0] is None and g_p[0, 0] > 100.0
    assert err_p[1] is not None and np.isnan(g_p[1, 0])  # Methane is supercritical at 298.15 K

    # solubility_many (single and mixed solvent)
    s_res, s_err = solubility_many(T, [benz, hex_c, None], wat, model="UNIFAC 2.0")
    assert s_err[0] is None and s_err[1] is None and s_err[2] == "no solute"
    assert s_res[0].state == "lle" and s_res[1].state == "lle"

    ms_res, ms_err = solubility_many(T, [naph, None], [wat, octl], x_solvent=[0.9, 0.1], model="UNIFAC 2.0")
    assert ms_err[0] is None and ms_res[0].state == "slle" and ms_err[1] == "no solute"

    # partition_many
    p_res, p_err = partition_many([benz, hex_c, None], octl, wat, T=T, model="UNIFAC 2.0", compute_enthalpy=True)
    assert p_err[0] is None and p_err[1] is None and p_err[2] == "no solute"
    assert isinstance(p_res[0], PartitionResult) and p_res[0].dH_transfer is not None
    assert p_res[1].log10_K > p_res[0].log10_K

    pe_res, pe_err = partition_many([benz, naph], octl, wat, T=T, model=ThermoModel(eos=psrkeos))
    assert pe_err[0] is None and pe_res[0].K > 1.0


# --- Concentration conversion helpers -------------------------------------------------------

def test_concentration_conversions_roundtrip_and_benzene():
    benz = Component.from_database("Benzene")
    v_w = 1.807e-5
    x = np.array([1e-6, 4.09e-4, 1e-3])

    c_dil = mole_fraction_to_molar(x, v_w)
    np.testing.assert_allclose(molar_to_mole_fraction(c_dil, v_w), x, rtol=1e-14)

    c_mix = mole_fraction_to_molar(x, v_w, v_solute=8.94e-5)
    np.testing.assert_allclose(molar_to_mole_fraction(c_mix, v_w, v_solute=8.94e-5), x, rtol=1e-14)

    mg_l = molar_to_mass_conc(c_dil, benz)
    np.testing.assert_allclose(mass_conc_to_molar(mg_l, benz.MW), c_dil, rtol=1e-14)

    np.testing.assert_allclose(
        mass_conc_to_mole_fraction(mole_fraction_to_mass_conc(x, v_w, benz), v_w, benz), x, rtol=1e-14
    )
    # Benzene solubility in water ~1770 mg/L (x ~ 4.09e-4)
    assert float(mole_fraction_to_mass_conc(4.09e-4, v_w, benz)) == pytest.approx(1770.0, rel=0.02)


# --- Liquids that are no liquids, and phases that are only partly given ---------------------

PSRK = ThermoModel(eos=psrkeos)


@pytest.mark.parametrize("name, gamma, dH", [
    ("Carbon dioxide", 41.76, -8.69e3), ("Ethane", 130.2, 2.25e3), ("n-Butane", 1026.0, 9.67e3),
])
def test_volatile_solute_refers_to_its_liquid(name, gamma, dH):
    """At 1 atm these have no stable liquid; the vapour root gave gamma_inf of CO2 as 1841."""
    c, wat = Component.from_database_array([name, "Water"])
    p_sat = eos_vapor_pressure(c, T, PSRK)
    assert p_sat > 101325.0
    g, err = gamma_infinite_many(T, [c], [wat], None, PSRK)
    assert err == [None] and g[0, 0] == pytest.approx(gamma, rel=2e-3)
    h = solution_enthalpy(c, wat, T=T, model=PSRK)
    assert h == pytest.approx(dH, rel=3e-3)
    # the definition: the fugacity at infinite dilution over that of the saturated liquid
    f_pure = PSRK.eos(Mixture([c], T, p_sat), PSRK).fugacity[0] * p_sat
    assert g[0, 0] == pytest.approx(henrys_constant(c, wat, T=T, model=PSRK, basis="mole_fraction") / f_pure,
                                    rel=1e-8)
    # the pressure makes no step where the liquid becomes stable
    below, above = (gamma_infinite_many(T, [c], [wat], None, PSRK, P=f * p_sat)[0][0, 0]
                    for f in (1 - 1e-6, 1 + 1e-6))
    assert below == pytest.approx(above, rel=1e-5)


def test_solvent_without_a_liquid_is_an_error():
    co2, wat, octl = Component.from_database_array(["Carbon dioxide", "Water", "1-Octanol"])
    with pytest.raises(ValueError, match="no liquid of Water"):
        henrys_constant(co2, wat, T=600.0, model=PSRK)
    assert henrys_constant(co2, wat, T=600.0, model=PSRK, P=2e7) > 0.0
    with pytest.raises(ValueError, match="no liquid"):
        liquid_liquid_partition(co2, octl, wat, 600.0, PSRK, x_a=[1.0, 0.0], x_b=[0.0, 1.0])
    naph = Component.from_database("Naphthalene")
    g, err = gamma_infinite_many(600.0, [naph], [wat], None, PSRK)
    assert np.isnan(g[0, 0]) and "no liquid of Water" in err[0]


@pytest.mark.parametrize("model", ["UNIFAC", PSRK])
def test_one_given_phase_has_its_own_volume(model):
    benz = Component.from_database("Benzene")
    wet = octanol_water_partition(benz, T=T, model=model)
    dry = octanol_water_partition(benz, T=T, model=model, wet=False)
    half = octanol_water_partition(benz, T=T, model=model, x_octanol=[2.0, 0.0])
    np.testing.assert_array_equal(half.x_a, [1.0, 0.0])
    np.testing.assert_allclose(half.x_b, wet.x_b)
    assert half.v_a == pytest.approx(dry.v_a) and half.v_b == pytest.approx(wet.v_b)
    assert half.v_a > 1.2 * wet.v_a
    both = octanol_water_partition(benz, T=T, model=model, x_octanol=[1.0, 0.0], x_water=wet.x_b)
    assert half.K == pytest.approx(both.K, rel=1e-12)


@pytest.mark.parametrize("bad", [[1.5, -0.5], [1.0], [0.0, 0.0], [math.nan, 1.0]])
def test_bad_phase_compositions_raise(bad):
    benz, octl, wat = Component.from_database_array(["Benzene", "1-Octanol", "Water"])
    for kwargs in ({"x_octanol": bad}, {"x_water": bad}, {"x_octanol": bad, "x_water": [0.0, 1.0]}):
        with pytest.raises(ValueError, match="x_solvent must"):
            octanol_water_partition(benz, T=T, **kwargs)
    with pytest.raises(ValueError, match="x_solvent must"):
        transfer_enthalpy(benz, octl, wat, bad, [0.0, 1.0], T=T)


def _kij(solvents):
    bip = BIP(3)
    bip.eos_cons[1, 2] = bip.eos_cons[2, 1] = solvents
    return bip


def test_partition_many_with_a_bip_per_solute():
    """The solvents' equilibrium takes the solvents' part of the list."""
    benz, tol, buta, wat = Component.from_database_array(["Benzene", "Toluene", "1-Butanol", "Water"])
    bip = BIP(3)
    bip.nrtl_cons[1:, 1:] = [[0.0, 2000.0], [11000.0, 0.0]]
    bip.nrtl_alfa[1:, 1:] = [[0.0, 0.4], [0.4, 0.0]]
    one = liquid_liquid_partition(benz, buta, wat, T, nrtl, bip=bip)
    res, err = partition_many([benz, None, benz], buta, wat, T=T, model=nrtl, bip=[bip, None, bip])
    assert err == [None, "no solute", None]
    assert res[0].K == pytest.approx(one.K, rel=1e-12) and res[2].K == res[0].K

    hexa, pr = Component.from_database("n-Hexane"), ThermoModel(eos=pr78eos)
    one = liquid_liquid_partition(benz, hexa, wat, T, pr, bip=_kij(-0.05))
    res, err = partition_many([benz, tol], hexa, wat, T=T, model=pr, bip=[_kij(-0.05)] * 2)
    assert err == [None, None] and res[0].K == pytest.approx(one.K, rel=1e-12)
    for other in (_kij(0.1), None):
        with pytest.raises(ValueError, match="give bip_solvents"):
            partition_many([benz, tol], hexa, wat, T=T, model=pr, bip=[_kij(-0.05), other])
    with pytest.raises(ValueError, match="must match len"):
        partition_many([benz, tol], hexa, wat, T=T, model=pr, bip=[_kij(-0.05)])


def test_solubility_many_needs_melting_data():
    """Without them the solute may be a solid, and is not taken for a liquid."""
    naph, nameless, wat = Component.from_database_array(["Naphthalene", "Naphthalene", "Water"])
    nameless.Tm = math.nan
    res, err = solubility_many(T, [naph, nameless], wat)
    assert err[0] is None and res[0].state == "sle"
    assert res[1] is None and "provide ln_f" in err[1]
    res, err = solubility_many(T, [naph, nameless], wat, ln_f=[None, 0.0])
    assert err == [None, None] and res[1].x1 > 3.0 * res[0].x1
    # above Tm the solute is a liquid, and dH_fus is not needed
    benz = Component.from_database("Benzene")
    benz.dH_fus = math.nan
    res, err = solubility_many(T, [benz], wat)
    assert err == [None] and res[0].state == "lle"


def test_gamma_phi_transfer_enthalpy_needs_no_vapour_pressure():
    benz, octl, wat = Component.from_database_array(["Benzene", "1-Octanol", "Water"])
    gp = ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund)
    args = (octl, wat, [0.73, 0.27], [0.0, 1.0], T)
    ref = transfer_enthalpy(benz, *args, unifac_dortmund)
    assert transfer_enthalpy(benz, *args, gp) == pytest.approx(ref, rel=1e-12)
    benz.psat_coefs = [math.nan] * 5
    assert transfer_enthalpy(benz, *args, gp) == pytest.approx(ref, rel=1e-12)
