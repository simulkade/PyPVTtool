"""Residual properties against finite differences of the fugacity coefficients and of Z.

``G_R / RT = sum x ln phi`` needs no temperature derivative, so it checks every one that does:

* ``HR = -R T^2 d(G_R/RT)/dT``, ``SR = (HR - GR) / T``, ``Cp_R = d HR / dT`` at constant P;
* ``Cp - Cv = -T (dV/dT)_P^2 / (dV/dP)_T``.
"""

import dataclasses

import numpy as np
import pytest

from pvttool import (
    ThermoModel, add_components, add_mixture, cpaeos, nrtl, pcsafteos, pr78eos, preos, psrkeos,
    srkeos, umrprueos, unifac, vtpreos,
)
from pvttool._constants import R

EOS = {"PR": preos, "PR78": pr78eos, "SRK": srkeos}
T, P = 400.0, 8e5
X = np.array([0.35, 0.65])


def _mixture(kij=0.0, kij_t=0.0):
    comps = add_components(["Benzene", "Water"])
    for c, g in zip(comps, ({9: 6}, {16: 1})):
        c.unifac_groups = {"UNIFAC": g, "PSRK": g, "VTPR": g}
    mix = add_mixture(comps, T=T, p=P)
    mix.mole_fraction = X
    off = np.array([[0.0, 1.0], [1.0, 0.0]])
    mix.bip.eos_cons, mix.bip.eos_tdep = kij * off, kij_t * off
    mix.bip.nrtl_cons = np.array([[0.0, 4000.0], [7000.0, 0.0]])
    mix.bip.nrtl_tdep = np.array([[0.0, 3.0], [-6.0, 0.0]])
    mix.bip.nrtl_alfa = 0.25 * off
    return mix


CASES = {f"{e}-{name}": (ThermoModel(eos=f, mixing_rule=rule, activity_model=ge), kij)
         for e, f in EOS.items()
         for name, rule, ge, kij in (
             ("vdW", 1, nrtl, (0.0, 0.0)), ("vdW kij", 1, nrtl, (0.2, 0.0)),
             ("vdW kij(T)", 1, nrtl, (-0.3, 1e-3)), ("HV", 2, nrtl, (0.0, 0.0)),
             ("MHV1", 3, nrtl, (0.0, 0.0)), ("MHV2", 4, nrtl, (0.0, 0.0)),
             ("MHV1 UNIFAC", 3, unifac, (0.0, 0.0)),
             ("WS kij", 5, nrtl, (0.2, 0.0)),
             ("WS kij(T)", 5, nrtl, (-0.1, 5e-4)))}
CASES["PSRK"] = (ThermoModel(eos=psrkeos), (0.0, 0.0))
CASES["UMR-PRU"] = (ThermoModel(eos=umrprueos), (0.0, 0.0))
CASES["VTPR"] = (ThermoModel(eos=vtpreos), (0.0, 0.0))
CASES["CPA"] = (ThermoModel(eos=cpaeos), (0.0, 0.0))
CASES["PC-SAFT"] = (ThermoModel(eos=pcsafteos), (0.0, 0.0))


def _state(thermo, mix, t=T, p=P):
    """(G_R/RT from ln phi, molar volume, props)"""
    m = dataclasses.replace(mix, temperature=t, pressure=p)
    m.mole_fraction, m.bip = mix.mole_fraction, mix.bip
    zl, zv, phi, _, props = thermo.eos(m, thermo)
    return m.mole_fraction @ np.log(phi), (zl if thermo.phase == 1 else zv) * R * t / p, props


@pytest.mark.parametrize("phase", [1, 2], ids=["liquid", "vapour"])
@pytest.mark.parametrize("case", CASES)
def test_residual_properties_match_finite_differences(case, phase):
    thermo, kij = CASES[case]
    thermo = dataclasses.replace(thermo, phase=phase)
    mix = _mixture(*kij)
    g, _, props = _state(thermo, mix)
    h, hp = 0.02, 20.0
    (g1, v1, p1), (g2, v2, p2) = (_state(thermo, mix, t=T + d) for d in (h, -h))
    HR = -R * T**2 * (g1 - g2) / (2 * h)
    Cp = (p1["HR"] - p2["HR"]) / (2 * h)
    dVdP = (_state(thermo, mix, p=P + hp)[1] - _state(thermo, mix, p=P - hp)[1]) / (2 * hp)
    Cv = Cp + R + T * ((v1 - v2) / (2 * h))**2 / dVdP
    assert props["GR"] == pytest.approx(R * T * g, rel=1e-9)
    assert props["HR"] == pytest.approx(HR, rel=1e-6)
    assert props["SR"] == pytest.approx((HR - R * T * g) / T, rel=1e-6)
    assert props["Cp_R"] == pytest.approx(Cp, abs=2e-3)
    assert props["Cv_R"] == pytest.approx(Cv, abs=2e-3)


def test_liquid_propane_heat_capacity():
    """The audit's case: the exact value is 36.12 J/(mol K); the wrong sign of Cv_R gave 7.50."""
    mix = add_mixture(add_components(["Propane"]), T=250.0, p=1e6)
    props = preos(mix, ThermoModel(phase=1))[4]
    assert props["Cp_R"] == pytest.approx(36.12, abs=0.02)
    assert props["Cv_R"] == pytest.approx(14.31, abs=0.02)


@pytest.mark.parametrize("eos", EOS)
def test_an_asymmetric_kij_acts_by_its_symmetric_part(eos):
    th = ThermoModel(eos=EOS[eos])
    one, half = _mixture(), _mixture(kij=0.1)
    one.bip.eos_cons = np.array([[0.0, 0.2], [0.0, 0.0]])
    a, b = EOS[eos](one, th), EOS[eos](half, th)
    assert a[2] == pytest.approx(b[2], rel=1e-12)
    assert a[3] == pytest.approx(b[3], rel=1e-9)


@pytest.mark.parametrize("case", ["PR-vdW kij(T)", "SRK-MHV2", "PSRK"])
def test_switches(case):
    """Switching a part off leaves the rest as it was."""
    thermo, kij = CASES[case]
    mix = _mixture(*kij)
    zl, zv, phi, HR, props = thermo.eos(mix, thermo)
    off = thermo.eos(mix, dataclasses.replace(thermo, residual_switch=0))
    assert off[:2] == (zl, zv) and np.array_equal(off[2], phi)
    assert np.isnan(off[3]) and off[4].keys() == props.keys()
    assert all(np.isnan(v) for v in off[4].values())
    off = thermo.eos(mix, dataclasses.replace(thermo, fugacity_switch=0))
    assert off[3] == HR and off[4] == props and not off[2].any()


def test_flashes_skip_the_residual_properties():
    """The iterations need only fugacity coefficients."""
    from pvttool import (
        bubble_pressure, eos_vapor_pressure, stability_lle_test, stability_test, vle_flash,
        vlle_flash,
    )

    seen = []

    def spy(mixture, thermo):
        seen.append(thermo.residual_switch)
        return preos(mixture, thermo)

    mix, th = _mixture(kij=0.2), ThermoModel(eos=spy)
    for f in (vle_flash, vlle_flash, bubble_pressure, stability_test, stability_lle_test):
        f(mix, th)
    eos_vapor_pressure(mix.components[0], 350.0, th)
    assert seen and set(seen) == {0}
