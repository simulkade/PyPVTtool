"""Pure-component saturation for the whole database, from Tr = 0.3 to next to the critical point."""

import json
from pathlib import Path

import numpy as np
import pytest

import pvttool
from pvttool import Component, ThermoModel, eos_vapor_pressure, pr78eos, preos, saturation_pressure, srkeos
from pvttool.eos.pure import _roots, boiling_temperature

MODELS = {"PR": preos, "PR78": pr78eos, "SRK": srkeos}


@pytest.fixture(scope="module")
def database():
    db = json.loads((Path(pvttool.__file__).parent / "data" / "puredata.json").read_text())
    return [Component.from_database(n) for n in db["component_name"]]


def _constants(comps):
    return (np.array([getattr(c, k) for c in comps]) for k in ("Tc", "Pc", "acentric_factor"))


@pytest.mark.slow
@pytest.mark.parametrize("eos", MODELS)
@pytest.mark.parametrize("Tr", [0.3, 0.4, 0.5, 0.7, 0.9, 0.99, 0.995, 0.999, 0.9999])
def test_every_component_converges(database, eos, Tr):
    Tc, Pc, w = _constants(database)
    p = saturation_pressure(Tc, Pc, w, Tr * Tc, eos)
    failed = [c.name for c, v in zip(database, p) if not np.isfinite(v)]
    assert not failed
    assert np.all((p > 0) & (p < Pc))


@pytest.mark.slow
@pytest.mark.parametrize("eos", MODELS)
@pytest.mark.parametrize("Tr", [0.3, 0.999, 0.9999])
def test_the_scalar_route_agrees(database, eos, Tr):
    """Every eighth component, and the ones that failed near Tc."""
    some = database[::8] + [c for c in database if c.name in ("Helium-4", "Hydrogen", "Water")]
    Tc, Pc, w = _constants(some)
    p = saturation_pressure(Tc, Pc, w, Tr * Tc, eos)
    th = ThermoModel(eos=MODELS[eos])
    ref = [eos_vapor_pressure(c, Tr * c.Tc, th) for c in some]
    np.testing.assert_allclose(p, ref, rtol=1e-7)


def test_a_temperature_that_is_not_positive():
    p = saturation_pressure([500.0] * 3, [4e6] * 3, [0.2] * 3, [0.0, -10.0, 350.0])
    assert np.isnan(p[:2]).all() and np.isfinite(p[2])
    c = Component.from_critical("x", 500.0, 4e6, 0.2)
    for T in (0.0, -10.0):
        with pytest.raises(ValueError, match="positive"):
            eos_vapor_pressure(c, T)


def test_the_critical_point_of_each_cubic():
    """At Tc and Pc the cubic has one triple root, Zc = (1 + B - u B) / 3."""
    from pvttool._constants import R
    from pvttool.eos._cubic import PR, SRK

    for c in (PR, SRK):
        A, B = c.omega_a, c.omega_b
        Zc = (1.0 + B - c.u * B) / 3.0
        coef = [1.0, -(1.0 + B - c.u * B), A + c.w * B**2 - c.u * B - c.u * B**2,
                -(A * B + c.w * B**2 + c.w * B**3)]
        assert np.polyval(coef, Zc) == pytest.approx(0.0, abs=1e-15)
        assert np.polyval(np.polyder(coef), Zc) == pytest.approx(0.0, abs=1e-15)
    assert R == pytest.approx(1.380649e-23 * 6.02214076e23, rel=1e-15)
