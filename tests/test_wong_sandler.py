"""Tests for the Wong-Sandler mixing rule (mixing_rule = "ws")."""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    Mixture,
    ThermoModel,
    bubble_pressure,
    fugacity_coefficient_infinite_dilution,
    nrtl,
    phase_properties,
    preos,
    srkeos,
    unifac,
)
from pvttool._constants import R
from pvttool.eos._cubic import PR, soave_alpha
from pvttool.mixing_rules import mix_parameters


def _binary(T=350.0, P=1e5, x=(0.4, 0.6), kij=0.1, kij_t=0.0):
    comps = Component.from_database_array(["Ethanol", "Water"])
    bip = BIP.from_database(comps, "NRTL")
    off = np.array([[0.0, 1.0], [1.0, 0.0]])
    bip.eos_cons = kij * off
    bip.eos_tdep = kij_t * off
    mix = Mixture(comps, T, P, x, bip)
    th = ThermoModel(eos=preos, activity_model=nrtl, mixing_rule="ws")
    return mix, th


def test_pure_component_limit_matches_standard_pr():
    comps = Component.from_database_array(["Ethanol", "Water"])
    bip = BIP.from_database(comps, "NRTL")
    for idx, x in enumerate(([1.0, 0.0], [0.0, 1.0])):
        mix = Mixture(comps, 350.0, 5e5, x, bip)
        ws = preos(mix, ThermoModel(eos=preos, activity_model=nrtl, mixing_rule="ws", phase="liquid"))
        pr = preos(mix, ThermoModel(eos=preos, mixing_rule="vdw", phase="liquid"))
        assert (ws.z_liq, ws.z_vap) == pytest.approx((pr.z_liq, pr.z_vap), rel=1e-12)
        assert ws.fugacity[idx] == pytest.approx(pr.fugacity[idx], rel=1e-12)
        assert ws.HR == pytest.approx(pr.HR, rel=1e-7)

    # Single component directly (including near alpha_i = 1, where 1 - D can approach 0).
    eth = comps[0]
    m1 = Mixture([eth], eth.Tc * 0.99, 5e5, [1.0])
    ws1 = preos(m1, ThermoModel(eos=preos, activity_model=nrtl, mixing_rule="ws", phase="vapor"))
    pr1 = preos(m1, ThermoModel(eos=preos, mixing_rule="vdw", phase="vapor"))
    np.testing.assert_allclose(ws1.fugacity, pr1.fugacity, rtol=1e-12)


@pytest.mark.parametrize("solute, solvent", [("Ethanol", "Water"), ("Acetone", "Water"), ("Methanol", "Benzene")])
def test_absent_component_has_its_infinite_dilution_limit(solute, solvent):
    """x = 0 is the limit x -> 0, also for the component that is absent (mixing_rules took the
    solvent's pure-component values for it)."""
    comps = Component.from_database_array([solute, solvent])
    bip = BIP.from_database(comps, "NRTL")
    th = ThermoModel(eos=preos, activity_model=nrtl, mixing_rule="ws", phase="liquid")
    at_0, near_0 = (preos(Mixture(comps, 350.0, 1e5, [x, 1.0 - x], bip), th) for x in (0.0, 1e-9))
    np.testing.assert_allclose(at_0.fugacity, near_0.fugacity, rtol=1e-6)
    assert at_0.HR == pytest.approx(near_0.HR, rel=1e-6)      # residual enthalpy: mix_parameters_dT


def test_infinite_dilution_fugacity_coefficient():
    comps = Component.from_database_array(["Acetone", "Water"])
    th = ThermoModel(eos=preos, activity_model=unifac, mixing_rule="ws")
    phi = fugacity_coefficient_infinite_dilution(comps[0], comps[1:], [1.0], 350.0, 1e5, th)
    near_0 = preos(Mixture(comps, 350.0, 1e5, [1e-9, 1.0 - 1e-9]), dataclasses.replace(th, phase="liquid"))
    assert phi == pytest.approx(near_0.fugacity[0], rel=1e-6)


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
def test_ln_phi_is_derivative_of_n_gr_over_rt(phase):
    mix, th = _binary(T=370.0, P=8e5, x=(0.35, 0.65), kij=0.15)
    th = dataclasses.replace(th, phase=phase)
    ln_phi = np.log(preos(mix, th).fugacity)

    h = 1e-6
    n0 = np.array([0.35, 0.65])
    fd = np.zeros(2)
    for i in range(2):
        np_ = n0.copy()
        nm = n0.copy()
        np_[i] += h
        nm[i] -= h
        mp = Mixture(mix.components, mix.temperature, mix.pressure, np_ / np_.sum(), mix.bip)
        mm = Mixture(mix.components, mix.temperature, mix.pressure, nm / nm.sum(), mix.bip)
        gp = float(np_.sum()) * float(mp.mole_fraction @ np.log(preos(mp, th).fugacity))
        gm = float(nm.sum()) * float(mm.mole_fraction @ np.log(preos(mm, th).fugacity))
        fd[i] = (gp - gm) / (2.0 * h)
    np.testing.assert_allclose(ln_phi, fd, rtol=1e-6, atol=1e-6)


def test_gibbs_duhem_for_wong_sandler():
    mix, th = _binary(T=350.0, P=2e5, x=(0.45, 0.55), kij=0.1)
    dx = 1e-6
    m1 = Mixture(mix.components, mix.temperature, mix.pressure, [0.45 + dx, 0.55 - dx], mix.bip)
    m2 = Mixture(mix.components, mix.temperature, mix.pressure, [0.45 - dx, 0.55 + dx], mix.bip)
    dlnphi = (np.log(preos(m1, th).fugacity) - np.log(preos(m2, th).fugacity)) / (2.0 * dx)
    assert abs(float(mix.mole_fraction @ dlnphi)) < 1e-6


def test_second_virial_coefficient_is_quadratic():
    T = 350.0
    comps = Component.from_database_array(["Ethanol", "Water"])
    bip = BIP.from_database(comps, "NRTL")
    bip.eos_cons = np.array([[0.0, 0.25], [0.25, 0.0]])
    Tc = np.array([c.Tc for c in comps])
    Pc = np.array([c.Pc for c in comps])
    omega = np.array([c.acentric_factor for c in comps])
    m = 0.37464 + (1.54226 - 0.26992 * omega) * omega
    bi = PR.omega_b * R * Tc / Pc
    ac = PR.omega_a * (R * Tc) ** 2 / Pc
    ai = ac * soave_alpha(m, Tc)(T)
    beta = bi - ai / (R * T)
    Bij = 0.5 * (beta[:, None] + beta[None, :]) * (1.0 - bip.eos_cons)

    th = ThermoModel(eos=preos, activity_model=nrtl, mixing_rule="ws")
    for x0 in (0.1, 0.35, 0.5, 0.8):
        x = np.array([x0, 1.0 - x0])
        mix = Mixture(comps, T, 1e5, x, bip)
        a, b, _, _ = mix_parameters(mix, th, ai, bi, PR.s1, (0.0, 0.0))
        B_ws = b - a / (R * T)
        B_quad = float(x @ Bij @ x)
        assert B_ws == pytest.approx(B_quad, rel=1e-12)


def test_wong_sandler_bubble_pressure_and_phase_properties():
    mix, th = _binary(T=351.45, P=1e5, x=(0.5, 0.5), kij=0.05)
    bub = bubble_pressure(mix, th)
    assert bub.converged and 5e4 < bub.P < 1.5e5 and 0.4 < bub.incipient[0] < 0.9

    mix_p = Mixture(mix.components, 351.45, bub.P, (0.5, 0.5), mix.bip)
    th_kijt = dataclasses.replace(th)
    mix_p.bip.eos_tdep = np.array([[0.0, 5e-4], [5e-4, 0.0]])
    props = phase_properties(mix_p, th_kijt, phase="vapor")
    h = 0.05
    p1 = phase_properties(Mixture(mix.components, 351.45 + h, bub.P, (0.5, 0.5), mix_p.bip), th_kijt, phase="vapor")
    p2 = phase_properties(Mixture(mix.components, 351.45 - h, bub.P, (0.5, 0.5), mix_p.bip), th_kijt, phase="vapor")
    assert props.Cp == pytest.approx((p1.H - p2.H) / (2.0 * h), rel=1e-5)
    assert props.S == pytest.approx(-(p1.G - p2.G) / (2.0 * h), rel=1e-5)


def test_unknown_mixing_rule_raises_value_error():
    mix, _ = _binary()
    with pytest.raises(ValueError, match="Unknown mixing_rule"):
        ThermoModel(eos=srkeos, mixing_rule=99)
