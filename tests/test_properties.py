"""Total properties of a phase."""

import numpy as np
import pytest

from pvttool import (BIP, Component, ThermoModel, add_components, add_mixture, eos_vapor_pressure, gamma_phi,
                     phase_properties, ppr78eos, pr78eos, preos, psrkeos, srkeos, unifac, vaporization_enthalpy,
                     volume_shift)
from pvttool._constants import R

Z = [0.5, 0.3, 0.2]


@pytest.fixture(scope="module")
def comps():
    return add_components(["Methane", "Carbon dioxide", "n-Hexane"])


@pytest.mark.parametrize("eos", [preos, pr78eos, srkeos, psrkeos, ppr78eos])
@pytest.mark.parametrize("phase, T, P", [(1, 250.0, 2e7), (2, 400.0, 3e6)])
@pytest.mark.parametrize("shifted", [False, True])
def test_properties_are_consistent(comps, eos, phase, T, P, shifted):
    bip = BIP(3)
    bip.eos_cons[0, 1] = bip.eos_cons[1, 0] = 0.1
    bip.eos_tdep[0, 2] = bip.eos_tdep[2, 0] = 1e-4
    th = ThermoModel(eos=eos)
    shift = volume_shift(comps, th) if shifted else None

    def at(t, p):
        return phase_properties(add_mixture(comps, t, p, Z, bip), th, phase, volume_shift=shift)

    q, dT, dP = at(T, P), 0.05, 1e-4 * P
    hot, cold, high, low = at(T + dT, P), at(T - dT, P), at(T, P + dP), at(T, P - dP)
    dv_dT = (hot.molar_volume - cold.molar_volume) / (2 * dT)
    dv_dP = (high.molar_volume - low.molar_volume) / (2 * dP)
    assert q.Cp == pytest.approx((hot.H - cold.H) / (2 * dT), rel=1e-4)
    assert q.Cp / T == pytest.approx((hot.S - cold.S) / (2 * dT), rel=1e-4)
    assert q.molar_volume == pytest.approx((high.G - low.G) / (2 * dP), rel=1e-5)
    assert q.thermal_expansion == pytest.approx(dv_dT / q.molar_volume, rel=1e-4)
    assert q.compressibility == pytest.approx(-dv_dP / q.molar_volume, rel=1e-4)
    assert q.joule_thomson == pytest.approx(-(high.H - low.H) / (2 * dP) / q.Cp, rel=1e-3, abs=1e-11)
    assert q.Cp - q.Cv == pytest.approx(-T * dv_dT**2 / dv_dP, rel=1e-3)
    dv_dP_S = dv_dP + T / q.Cp * dv_dT**2
    assert q.speed_of_sound == pytest.approx(np.sqrt(-q.molar_volume**2 / dv_dP_S / q.molar_mass), rel=1e-3)
    assert q.G == pytest.approx(q.H - T * q.S) and q.U == pytest.approx(q.H - P * q.molar_volume)


@pytest.mark.parametrize("name, T, P, density, cp, cv, w, jt", [     # CoolProp 8.2 (reference equations)
    ("Methane", 400.0, 5e6, 24.60, 42.90, 32.61, 513.1, 2.009e-6),
    ("Carbon dioxide", 400.0, 5e6, 72.80, 48.26, 34.69, 294.6, 5.083e-6),
])
def test_gases_against_reference_equations(name, T, P, density, cp, cv, w, jt):
    q = phase_properties(add_mixture(add_components([name]), T, P), ThermoModel(), 2)
    assert q.density == pytest.approx(density, rel=0.02)
    assert q.Cp == pytest.approx(cp, rel=0.03)
    assert q.Cv == pytest.approx(cv, rel=0.03)
    assert q.speed_of_sound == pytest.approx(w, rel=0.02)
    assert q.joule_thomson == pytest.approx(jt, rel=0.16)       # Peng-Robinson's own error for methane is 15 %


def test_ideal_gas_limit_and_reference_state(comps):
    q = phase_properties(add_mixture(comps, 298.15, 1.0, Z), ThermoModel(), 2)
    assert q.H == pytest.approx(0.0, abs=0.1)
    assert q.S == pytest.approx(-R * np.log(1e-5) - R * np.dot(Z, np.log(Z)), rel=1e-6)
    assert q.Cp - q.Cv == pytest.approx(R, rel=1e-4)
    assert q.Cp == pytest.approx(np.dot(Z, [c.cp_ig(298.15) for c in comps]), rel=1e-4)
    f = phase_properties(add_mixture(comps, 298.15, 1.0, Z), ThermoModel(), 2, formation=True)
    assert f.H - q.H == pytest.approx(np.dot(Z, [c.dhf_ig for c in comps]))
    assert f.S - q.S == pytest.approx(np.dot(Z, [c.ds_ig for c in comps]))


def test_enthalpy_and_gibbs_energy_of_vaporisation():
    c, T = Component.from_database("Propane"), 300.0
    P = eos_vapor_pressure(c, T, ThermoModel())
    liquid, vapour = (phase_properties(add_mixture([c], T, P), ThermoModel(), k) for k in (1, 2))
    expected = vaporization_enthalpy(c.Tc, c.Pc, c.acentric_factor, T)[1]
    assert vapour.H - liquid.H == pytest.approx(float(expected), rel=1e-5)
    assert vapour.G == pytest.approx(liquid.G, abs=1e-4)


def test_volume_shift_improves_liquid_densities():
    """Measured densities [kg/m3] of saturated liquids at 298.15 K."""
    for name, rho in (("n-Octane", 698.6), ("n-Hexane", 654.8), ("Toluene", 862.2), ("Cyclohexane", 773.9),
                      ("Water", 997.0)):
        c = [Component.from_database(name)]
        for eos in (preos, srkeos):
            th = ThermoModel(eos=eos)
            plain, shifted = (phase_properties(add_mixture(c, 298.15, 1e5), th, 1, volume_shift=s).density
                              for s in (None, volume_shift(c, th)))
            assert shifted == pytest.approx(rho, rel=0.04), name
            assert abs(shifted - rho) < max(abs(plain - rho), 0.01 * rho), name


def test_gamma_phi_and_missing_data():
    c = add_components(["Ethanol", "Water"])
    th = ThermoModel(eos=gamma_phi, activity_model=unifac)
    q = phase_properties(add_mixture(c, 320.0, 1e5, [0.3, 0.7]), th, 1)
    assert q.density == pytest.approx(900.0, rel=0.1)
    # a liquid's heat capacity, from the ideal gas and the vapour pressures
    assert q.Cp == pytest.approx(0.3 * c[0].cp_liq(320.0) + 0.7 * c[1].cp_liq(320.0), rel=0.1)
    assert np.isfinite([q.H, q.S]).all() and np.isnan([q.Cv, q.speed_of_sound]).all()
    vapour = phase_properties(add_mixture(c, 370.0, 5e4, [0.3, 0.7]), th, 2)
    assert vapour.Cp - vapour.Cv == pytest.approx(R) and vapour.joule_thomson == pytest.approx(0.0, abs=1e-15)

    bare = phase_properties(add_mixture([Component.from_critical("X", 500.0, 4e6, 0.2)], 400.0, 1e5), ThermoModel(), 2)
    assert np.isfinite(bare.molar_volume) and np.isnan([bare.H, bare.Cp, bare.density]).all()


def test_volume_shift_rejects_missing_vc_and_gamma_phi():
    bare = [Component.from_critical("X", 500.0, 4e6, 0.2)]
    with pytest.raises(ValueError, match="positive finite critical volume Vc"):
        volume_shift(bare, ThermoModel())
    c = add_components(["Ethanol", "Water"])
    with pytest.raises(ValueError, match="gamma_phi"):
        volume_shift(c, ThermoModel(eos=gamma_phi, activity_model=unifac))
