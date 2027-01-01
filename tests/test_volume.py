"""Saturated liquid volumes (pvttool.volume)."""
import numpy as np
import pytest

from pvttool import Component, saturated_liquid_volume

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
