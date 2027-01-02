"""Saturated liquid volumes (pvttool.volume)."""
import math

import numpy as np
import pytest

from pvttool import (
    Component,
    Mixture,
    ThermoModel,
    gamma_phi,
    liquid_molar_volume,
    saturated_liquid_volume,
    unifac_fv,
)
from pvttool.volume import costald_liquid_volume, group_liquid_volume

# Liquid molar volume at 298.15 K [cm3/mol] and at 0.8 Tc, from Perry's Handbook, 8th edition
# (DIPPR equation 105), and the largest error to expect from the critical volume
LIQUIDS = {
    "Benzene": (89.48, 112.58, 0.03),
    "Toluene": (106.65, 136.67, 0.02),
    "n-Hexane": (131.36, 158.64, 0.02),
    "n-Octane": (162.56, 206.87, 0.02),
    "Cyclohexane": (108.86, 135.70, 0.02),
    "Tetrachloromethane": (97.14, 121.40, 0.02),
    "Trichloromethane": (80.50, 99.61, 0.06),
    "Chlorobenzene": (102.29, 132.97, 0.02),
    "Acetone": (73.84, 90.11, 0.02),
    "Methanol": (40.58, 48.38, 0.06),
    "Ethanol": (58.62, 69.26, 0.08),
    "1-Octanol": (157.67, 209.59, 0.06),
}


def _volume(c, T, *ref):
    return 1e6 * float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, *(ref or (c.Vc,))))


@pytest.mark.parametrize("name", list(LIQUIDS))
def test_volume_from_the_critical_volume(name):
    c = Component.from_database(name)
    v298, v08, tol = LIQUIDS[name]
    assert _volume(c, 298.15) == pytest.approx(v298, rel=tol)
    assert _volume(c, 0.8 * c.Tc) == pytest.approx(v08, rel=tol)


@pytest.mark.parametrize("name", list(LIQUIDS))
def test_a_known_volume_is_reproduced_and_carried_to_another_temperature(name):
    c = Component.from_database(name)
    v298, v08, _ = LIQUIDS[name]
    assert _volume(c, 298.15, v298 * 1e-6, 298.15) == pytest.approx(v298, rel=1e-12)
    assert _volume(c, 0.8 * c.Tc, v298 * 1e-6, 298.15) == pytest.approx(v08, rel=0.06)


def test_arrays_and_the_critical_point():
    T = np.array([0.0, -5.0, 300.0, 500.0, 562.0, 600.0])
    v = saturated_liquid_volume(562.0, 0.21, T, 2.56e-4)
    assert np.all(np.isnan(v[[0, 1, 5]]))
    assert np.all(np.diff(v[2:5]) > 0) and v[4] == pytest.approx(2.56e-4)
    assert saturated_liquid_volume([500.0, 600.0], [0.2, 0.3], [[300.0], [350.0], [400.0]],
                                   [3e-4, 4e-4]).shape == (3, 2)


def test_costald_api_handbook_propane():
    """API Handbook propane example: rho = 530.30 kg/m3 at 272.03889 K."""
    v = float(costald_liquid_volume(369.83333, 0.1532, 272.03889, 0.20008161e-3))
    rho = 0.044097 / v
    assert rho == pytest.approx(530.301, rel=1e-4)


@pytest.mark.parametrize("name, v_exp_cm3", [
    ("n-Hexadecane", 293.96),
    ("n-Octadecane", 327.90),
    ("n-Eicosane", 363.13),
])
def test_costald_heavy_alkanes(name, v_exp_cm3):
    c = Component.from_database(name)
    T = max(298.15, c.Tm + 5.0)
    v_co = 1e6 * float(costald_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc))
    v_yg = 1e6 * float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc))
    assert v_co == pytest.approx(
        1e6 * float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc, method="costald")),
        rel=1e-14,
    )
    assert abs(v_co - v_exp_cm3) <= abs(v_yg - v_exp_cm3) + 5.0
    assert v_co == pytest.approx(v_exp_cm3, rel=0.12)


def test_costald_tref_and_boundaries():
    c = Component.from_database("Benzene")
    v_ref = 89.40e-6
    assert float(costald_liquid_volume(c.Tc, c.acentric_factor, 298.15, v_ref, T_ref=298.15)) == pytest.approx(
        v_ref, rel=1e-12
    )
    T = np.array([-5.0, 0.0, 300.0, c.Tc, c.Tc + 10.0])
    v = costald_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc)
    assert np.all(np.isnan(v[[0, 1, 4]]))
    assert v[2] > 0 and v[3] == pytest.approx(c.Vc, rel=1e-12)
    with pytest.raises(ValueError, match="unknown method"):
        saturated_liquid_volume(c.Tc, c.acentric_factor, 298.15, c.Vc, method="invalid")


@pytest.mark.parametrize("name, v_exp_cm3, tol", [
    ("Water", 18.07, 0.01),
    ("Ethanol", 58.67, 0.20),
    ("1-Octanol", 157.66, 0.15),
    ("Benzene", 89.40, 0.10),
    ("n-Hexadecane", 293.96, 0.05),
    ("Chlorobenzene", 102.19, 0.05),
])
def test_group_liquid_volume_db_components(name, v_exp_cm3, tol):
    c = Component.from_database(name)
    v_comp = group_liquid_volume(c, 298.15)
    v_dict = group_liquid_volume(c.groups["UNIFAC"], 298.15, variant="UNIFAC")
    assert v_comp == pytest.approx(v_dict, rel=1e-12)
    assert 1e6 * v_comp == pytest.approx(v_exp_cm3, rel=tol)
    assert group_liquid_volume(c, 320.0) > v_comp
    assert np.isnan(group_liquid_volume(c, -1.0))


def test_liquid_molar_volume_fallbacks():
    c = Component.from_database("Benzene")
    assert liquid_molar_volume(c, 298.15) == pytest.approx(
        float(costald_liquid_volume(c.Tc, c.acentric_factor, 298.15, c.Vc)), rel=1e-14
    )
    assert liquid_molar_volume(c, 298.15, method="group") == pytest.approx(
        group_liquid_volume(c, 298.15), rel=1e-14
    )
    assert liquid_molar_volume(c.groups["UNIFAC"], 298.15) == pytest.approx(
        group_liquid_volume(c, 298.15), rel=1e-14
    )
    c_no_vc = Component.from_database("Benzene")
    c_no_vc.Vc = math.nan
    assert liquid_molar_volume(c_no_vc, 298.15) == pytest.approx(
        group_liquid_volume(c_no_vc, 298.15), rel=1e-14
    )
    with pytest.raises(ValueError, match="unknown method"):
        liquid_molar_volume(c, 298.15, method="bogus")


def test_vc_free_component_in_gamma_phi_and_unifac_fv():
    """gamma_phi + unifac_fv work on Vc-free components and preserve exact HR/Cp_R."""
    hex_c, hd_c = Component.from_database_array(["n-Hexane", "n-Hexadecane"])
    hex_c.Vc = math.nan
    hd_c.Vc = math.nan
    T, P, x = 310.0, 1e5, np.array([0.4, 0.6])
    th = ThermoModel(eos=gamma_phi, activity_model=unifac_fv, phase="liquid", compute_fugacity=True, compute_residuals=True)
    mix = Mixture([hex_c, hd_c], T, P, x)
    res = gamma_phi(mix, th)
    assert res.z_liq > 0.0 and math.isfinite(res.HR) and math.isfinite(res.Cp_R)

    # Verify HR = -R T^2 d(GR / RT)/dT and Cp_R = dHR/dT by central differences
    h = 1e-4 * T
    def eval_at(t):
        return gamma_phi(Mixture([hex_c, hd_c], t, P, x), th)

    gp, gm = eval_at(T + h), eval_at(T - h)
    from pvttool._constants import R
    hr_fd = -R * T * T * (gp.GR / (R * (T + h)) - gm.GR / (R * (T - h))) / (2.0 * h)
    cp_fd = (gp.HR - gm.HR) / (2.0 * h)
    assert res.HR == pytest.approx(hr_fd, rel=1e-6)
    assert res.Cp_R == pytest.approx(cp_fd, rel=1e-6)
