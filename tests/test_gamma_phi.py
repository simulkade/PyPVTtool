"""The gamma-phi model, and the interaction parameters from the database."""

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    Mixture,
    ThermoModel,
    binary_solubility,
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    gamma_phi,
    lle_flash,
    nrtl,
    stability_lle_test,
    unifac,
    unifac_dortmund,
    uniquac,
    vle_flash,
)
from pvttool._constants import R
from pvttool.activity import unifac_excess_enthalpy


def model(activity):
    return ThermoModel(eos=gamma_phi, activity_model=activity)


def test_bubble_and_dew_pressure_are_raoults_law_with_activity_coefficients():
    c = Component.from_database_array(["Ethanol", "Water", "Acetone"])
    x, T = np.array([0.3, 0.5, 0.2]), 330.0
    bub = bubble_pressure(Mixture(c, T, 1e5, x), model(unifac))
    partial = x * unifac(T, x, c)[1] * [k.vapor_pressure(T) for k in c]
    assert bub.converged and bub.P == pytest.approx(partial.sum(), rel=1e-7)
    assert bub.incipient == pytest.approx(partial / partial.sum(), rel=1e-6)
    dew = dew_pressure(Mixture(c, T, 1e5, bub.incipient), model(unifac))
    assert dew.converged and dew.P == pytest.approx(bub.P, rel=1e-6)
    assert dew.incipient == pytest.approx(x, abs=1e-6)


@pytest.mark.parametrize("name, activity", [("NRTL", nrtl), ("UNIQUAC", uniquac), (None, unifac_dortmund)])
@pytest.mark.parametrize("pair, x, T", [       # minimum-boiling azeotropes at 1 atm
    (("Ethanol", "Water"), 0.894, 351.3),
    (("Ethanol", "Benzene"), 0.448, 341.3),
    (("Methanol", "Benzene"), 0.61, 331.1),
    (("Ethanol", "Ethyl acetate"), 0.46, 345.0),
])
def test_azeotropes(name, activity, pair, x, T):
    c = Component.from_database_array(list(pair))
    bip = BIP.from_database(c, name) if name else None
    grid = np.linspace(x - 0.06, x + 0.06, 13)
    points = [bubble_temperature(Mixture(c, 340.0, 101325.0, [z, 1 - z], bip), model(activity)) for z in grid]
    d = [r.incipient[0] - z for r, z in zip(points, grid)]
    found = np.interp(0.0, d[::-1], grid[::-1])
    assert grid[0] < found < grid[-1]
    assert np.interp(found, grid, [r.T for r in points]) == pytest.approx(T, abs=1.0)


def test_enthalpy_of_the_liquid():
    c = Component.from_database_array(["Ethanol", "Water"])
    T, x = 320.0, np.array([0.4, 0.6])

    def hr(components, z):
        return gamma_phi(Mixture(components, T, 1e5, z), model(unifac_dortmund)).HR

    pure = [hr([k], [1.0]) for k in c]
    for k, h in zip(c, pure):      # Clausius-Clapeyron
        slope = np.log(k.vapor_pressure(T + 0.01) / k.vapor_pressure(T - 0.01)) / 0.02
        assert -h == pytest.approx(R * T**2 * slope, rel=1e-4)
    excess = hr(c, x) - x @ pure
    groups = [k.groups["Dortmund"] for k in c]
    assert excess == pytest.approx(unifac_excess_enthalpy(T, x, groups, "Dortmund")[0], rel=1e-3)


def test_liquid_liquid_flash_agrees_with_binary_solubility():
    c = Component.from_database_array(["1-Butanol", "Water"])
    groups = [k.groups["UNIFAC"] for k in c]
    s = binary_solubility(298.15, *groups)
    mix = Mixture(c, 298.15, 1e5, [0.2, 0.8])
    assert stability_lle_test(mix, model(unifac))[3]["overall"] == "unstable"
    res = lle_flash(mix, model(unifac))
    assert res.split and res.converged and 0 < res.beta < 1
    assert sorted([res.x1[0], res.x2[0]]) == pytest.approx([s.x1, s.x1_rich], rel=1e-5)


def test_flash_balances():
    c = Component.from_database_array(["Methanol", "Water", "Acetone"])
    z = np.array([0.3, 0.4, 0.3])
    res = vle_flash(Mixture(c, 340.0, 101325.0, z), model(unifac))
    assert res.converged and res.state == "VL" and 0 < res.beta_v < 1
    assert res.beta_v * res.y + (1 - res.beta_v) * res.x == pytest.approx(z, abs=1e-12)
    f = res.x * unifac(340.0, res.x, c)[1] * [k.vapor_pressure(340.0) for k in c]
    assert res.y * 101325.0 == pytest.approx(f, rel=1e-6)


def test_a_single_component_boils_at_its_vapour_pressure():
    water = Component.from_database_array(["Water"])
    bub = bubble_pressure(Mixture(water, 350.0, 1e5), model(unifac))
    assert bub.converged and bub.P == pytest.approx(water[0].vapor_pressure(350.0), rel=1e-8)
    bt = bubble_temperature(Mixture(water, 300.0, 101325.0), model(unifac))
    assert bt.converged and bt.T == pytest.approx(373.15, abs=0.1)


def test_a_component_without_vapour_pressure_is_an_error():
    c = Component.from_database_array(["Ethane", "Water"])
    with pytest.raises(ValueError, match="Ethane is above its critical temperature"):
        vle_flash(Mixture(c, 310.0, 1e5), model(unifac))
    unknown = Component.from_critical("X", 600.0, 4e6, 0.3)
    with pytest.raises(ValueError, match="X has no vapour pressure"):
        gamma_phi(Mixture([unknown], 310.0, 1e5), model(unifac))


def test_parameters_do_not_depend_on_the_order_of_the_components():
    names = ["Ethanol", "Water", "Acetone"]
    x = np.array([0.2, 0.5, 0.3])
    for name, activity in (("NRTL", nrtl), ("UNIQUAC", uniquac)):
        c = Component.from_database_array(names)
        gamma = activity(340.0, x, c, BIP.from_database(c, name))[1]
        back = activity(340.0, x[::-1], c[::-1], BIP.from_database(c[::-1], name))[1]
        assert back[::-1] == pytest.approx(gamma, rel=1e-12)


def test_kij_from_the_database():
    c = Component.from_database_array(["Carbon dioxide", "n-Butane", "Methane"])
    k = BIP.from_database(c, "PR").eos_cons
    assert k[0, 1] == k[1, 0] == 0.1352
    assert np.all(np.diag(k) == 0)


def test_a_missing_pair():
    c = Component.from_database_array(["Ethanol", "Water", "n-Eicosane"])
    with pytest.raises(ValueError, match="Ethanol/n-Eicosane, Water/n-Eicosane"):
        BIP.from_database(c, "NRTL")
    bip = BIP.from_database(c, "NRTL", missing="zero")
    assert bip.nrtl_cons[0, 1] != 0 and not bip.nrtl_cons[2].any()
    with pytest.raises(KeyError, match="Wilson"):
        BIP.from_database(c, "Wilson")


def test_uniquac_sizes_are_bondis():
    """r and q that the published parameters go with (Prausnitz et al., The Properties of Gases and Liquids)."""
    for name, r, q in (("Ethanol", 2.1055, 1.972), ("Water", 0.92, 1.4), ("Methanol", 1.4311, 1.432),
                       ("Ethylene glycol", 2.4088, 2.248), ("Benzene", 3.1878, 2.4)):
        c = Component.from_database(name)
        assert (c.uniquac_r, c.uniquac_q) == pytest.approx((r, q), abs=1e-4)


def test_uniquac_without_sizes_is_an_error():
    c = [Component.from_critical("a", 500.0, 4e6, 0.3), Component.from_critical("b", 600.0, 4e6, 0.3)]
    with pytest.raises(ValueError, match="UNIQUAC needs r and q"):
        uniquac(300.0, np.array([0.5, 0.5]), c, BIP(2))


def test_near_critical_residual_properties_do_not_crash():
    ethanol = Component.from_database("Ethanol")
    th = ThermoModel(eos=gamma_phi, activity_model=unifac, phase="liquid", compute_residuals=True)
    res_1 = gamma_phi(Mixture([ethanol], ethanol.Tc - 1.0, 1e5), th)
    res_01 = gamma_phi(Mixture([ethanol], ethanol.Tc - 0.1, 1e5), th)
    res_tiny = gamma_phi(Mixture([ethanol], ethanol.Tc - 1e-4, 1e5), th)
    for res in (res_1, res_01, res_tiny):
        assert np.isfinite(res.HR) and np.isfinite(res.Cp_R)
    assert res_01.HR == pytest.approx(res_1.HR, rel=0.05)


def test_bad_diisopropyl_ether_water_nrtl_row_removed():
    c = Component.from_database_array(["Diisopropyl ether", "Water"])
    with pytest.raises(ValueError, match="Diisopropyl Ether/Water"):
        BIP.from_database(c, "NRTL")
    bip = BIP.from_database(c, "UNIQUAC")
    assert np.any(bip.uniquac_cons != 0.0)
