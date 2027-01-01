"""Partition coefficients (pvttool.activity.partition)."""
import numpy as np
import pytest

from pvttool import (
    air_water_partition,
    excess_enthalpy_infinite_many,
    gamma_infinite_many,
    partition_coefficient,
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
