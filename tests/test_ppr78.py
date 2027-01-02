"""E-PPR78: predicted kij."""

import numpy as np
import pytest

from pvttool import (
    BIP,
    Component,
    Mixture,
    ThermoModel,
    bubble_pressure,
    phase_envelope,
    ppr78eos,
    pr78eos,
    vle_flash,
)
from pvttool._constants import R
from pvttool.classes.component import _identifiers
from pvttool.eos import ppr78_kij

TH = ThermoModel(eos=ppr78eos)


@pytest.mark.slow
def test_kij_against_thermo():
    table = pytest.importorskip("thermo.group_contribution.ppr78")
    cas = [k for k, r in _identifiers().items() if "E-PPR78" in r["groups"]]
    rng, done = np.random.default_rng(0), 0
    for _ in range(300):
        a, b = (Component.from_database(c) for c in rng.choice(cas, 2, replace=False))
        T = rng.uniform(200.0, 600.0)
        try:
            k = ppr78_kij([a, b], T)
        except ValueError:
            continue
        done += 1
        expected = table.PPR78_kij(T, a.groups["E-PPR78"], b.groups["E-PPR78"], a.Tc, a.Pc,
                                   a.acentric_factor, b.Tc, b.Pc, b.acentric_factor, version="extended")
        assert k[0, 1] == pytest.approx(expected, rel=1e-5, abs=1e-9)
        assert k[1, 0] == pytest.approx(k[0, 1], rel=1e-10)
    assert done > 150


def test_it_is_pr78_with_the_predicted_kij():
    c = Component.from_database_array(["Methane", "Carbon dioxide", "n-Decane"])
    z, T = [0.5, 0.3, 0.2], 340.0
    bip = BIP(3)
    bip.eos_cons = ppr78_kij(c, T)
    a = ppr78eos(Mixture(c, T, 5e6, z), TH)
    b = pr78eos(Mixture(c, T, 5e6, z, bip), ThermoModel(eos=pr78eos))
    assert a.fugacity == pytest.approx(b.fugacity, rel=1e-12)
    assert abs(a.HR - b.HR) > 1.0          # the enthalpy has the temperature derivative of kij


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
def test_enthalpy_is_the_derivative_of_the_fugacities(phase):
    c = Component.from_database_array(["Methane", "Carbon dioxide", "n-Decane", "Water"])
    z, T, h = np.array([0.5, 0.3, 0.15, 0.05]), 350.0, 0.05
    th = ThermoModel(eos=ppr78eos, phase=phase)

    def g(t):
        return z @ np.log(ppr78eos(Mixture(c, t, 3e6, z), th).fugacity)

    with pytest.warns(RuntimeWarning, match=r"\|kij\| exceeds 1\.0"):
        HR = ppr78eos(Mixture(c, T, 3e6, z), th).HR
        g_hi = g(T + h)
        g_lo = g(T - h)
    assert HR == pytest.approx(-R * T**2 * (g_hi - g_lo) / (2 * h), rel=1e-5)


def test_predicted_kij_are_near_the_fitted_ones():
    """Against ChemSep's fits of the DECHEMA series, without hydrogen and helium."""
    from pvttool.classes.bip import _database

    groups = {k for k, r in _identifiers().items() if "E-PPR78" in r["groups"]} - {"1333-74-0", "7440-59-7"}
    d = []
    for key, k in _database()["PR"].items():
        if set(key.split()) <= groups:
            try:
                d.append(k - ppr78_kij(Component.from_database_array(key.split()), 300.0)[0, 1])
            except ValueError:
                pass
    assert len(d) > 100
    assert np.median(np.abs(d)) < 0.015


@pytest.mark.slow
def test_flash_and_envelope():
    gas = Component.from_database_array(["Methane", "Ethane", "Propane", "Nitrogen", "Carbon dioxide"])
    mix = Mixture(gas, 200.0, 3e6, [0.85, 0.06, 0.04, 0.02, 0.03])
    vle = vle_flash(mix, TH)
    assert 0 < vle.beta_v < 1 and vle.y[0] > vle.x[0]
    e = phase_envelope(mix, TH)
    assert e.complete and e.critical_point is not None


def test_missing_groups_and_parameters():
    with pytest.raises(ValueError, match="'Ethanol' has no groups"):
        ppr78_kij(Component.from_database_array(["Ethanol", "Methane"]), 300.0)
    with pytest.raises(ValueError, match="no interaction parameters for"):      # zeros in thermo
        ppr78_kij(Component.from_database_array(["Ethylene", "Acetylene"]), 300.0)


def test_a_single_component_needs_no_groups():
    c = Component.from_database_array(["Ethanol"])
    a = bubble_pressure(Mixture(c, 350.0, 1e5), TH).P
    assert a == pytest.approx(bubble_pressure(Mixture(c, 350.0, 1e5), ThermoModel(eos=pr78eos)).P, rel=1e-9)


def test_extreme_kij_warns():
    pair = Component.from_database_array(["2-Methylpropane", "2-Butyne"])
    with pytest.warns(RuntimeWarning, match=r"\|kij\| exceeds 1\.0"):
        k = ppr78_kij(pair, 400.0)
    assert abs(k[0, 1]) > 1.0


@pytest.mark.parametrize("T", [0.0, -50.0, np.nan, np.inf])
def test_non_positive_temperature_raises(T):
    pair = Component.from_database_array(["Methane", "Ethane"])
    with pytest.raises(ValueError, match="temperature must be positive"):
        ppr78_kij(pair, T)


def test_zero_A_nonzero_B_guard(monkeypatch):
    from pvttool.eos import ppr78

    monkeypatch.setattr(ppr78, "_table", lambda: (frozenset({"CH4", "CO2"}), {("CH4", "CO2"): (0.0, 12.0), ("CO2", "CH4"): (0.0, 12.0)}))
    pair = Component.from_database_array(["Methane", "Carbon dioxide"])
    with pytest.raises(ValueError, match="A=0, B=12.0"):
        ppr78._groups(pair)
