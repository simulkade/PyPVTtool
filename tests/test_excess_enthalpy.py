"""Excess enthalpies from UNIFAC's temperature derivative."""
import numpy as np
import pytest

from pvttool._constants import R
from pvttool.activity.unifac import (
    UNIFAC_VARIANTS,
    UnknownSubgroup,
    excess_enthalpy_infinite,
    excess_enthalpy_infinite_many,
    extend_parameters,
    gamma_infinite,
    unifac_excess_enthalpy,
    unifac_gammas,
)

# Subgroups of original UNIFAC and of Dortmund, which number these alike
ETHANOL, WATER, HEXANE, ACETONE = {1: 1, 2: 1, 14: 1}, {16: 1}, {1: 2, 2: 4}, {1: 1, 18: 1}


def _groups(variant):
    """Three components the variant can describe, by its own subgroup numbers."""
    from pvttool.activity.unifac import unifac_parameters
    p = unifac_parameters(variant)
    n = {k: p.subgroup_by_name(k).number for k in ("CH3", "CH2", "H2O", "CH3CO")}
    return [{n["CH3"]: 2, n["CH2"]: 4}, {n["H2O"]: 1}, {n["CH3"]: 1, n["CH3CO"]: 1}]


def _by_difference(T, x, groups, variant, h=0.01):
    """-R T^2 dln(gamma)/dT by a fourth-order central difference."""
    ln_g = lambda t: np.log(unifac_gammas(t, x, groups, variant)[1])  # noqa: E731
    d = (8 * (ln_g(T + h) - ln_g(T - h)) - (ln_g(T + 2 * h) - ln_g(T - 2 * h))) / (12 * h)
    return -R * T * T * d


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
@pytest.mark.parametrize("T", [280.0, 298.15, 400.0])
@pytest.mark.parametrize("x", [[0.2, 0.3, 0.5], [0.0, 1.0, 0.0], [0.0, 0.4, 0.6], [1e-9, 1.0, 0.0]])
def test_partial_excess_enthalpies_are_the_derivative_of_ln_gamma(variant, T, x):
    groups = _groups(variant)
    h, h_i = unifac_excess_enthalpy(T, x, groups, variant)
    np.testing.assert_allclose(h_i, _by_difference(T, x, groups, variant), rtol=1e-6, atol=1e-3)
    assert h == pytest.approx(np.dot(x, h_i), abs=1e-9)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_excess_enthalpy_is_the_derivative_of_the_excess_gibbs_energy(variant):
    """Gibbs-Helmholtz: hE = -R T^2 d(gE/RT)/dT."""
    groups, x, T, h = _groups(variant), [0.3, 0.3, 0.4], 320.0, 0.05
    d = (unifac_gammas(T + h, x, groups, variant)[0]
         - unifac_gammas(T - h, x, groups, variant)[0]) / (2 * h)
    assert unifac_excess_enthalpy(T, x, groups, variant)[0] == pytest.approx(-R * T * T * d,
                                                                            rel=1e-6)


@pytest.mark.parametrize("variant", ["UNIFAC", "Dortmund 2.0"])
def test_partial_excess_enthalpies_satisfy_gibbs_duhem(variant):
    groups, x, d = _groups(variant), np.array([0.2, 0.3, 0.5]), 1e-5
    step = d * np.array([1.0, -0.4, -0.6])
    up = unifac_excess_enthalpy(310.0, x + step, groups, variant)[1]
    down = unifac_excess_enthalpy(310.0, x - step, groups, variant)[1]
    assert x @ (up - down) / (2 * d) == pytest.approx(0.0, abs=1e-2)
    assert np.max(np.abs(up - down)) / (2 * d) > 100.0          # the terms are not small


def test_a_pure_component_and_identical_components_have_none():
    assert unifac_excess_enthalpy(300.0, [1.0], [ETHANOL])[0] == pytest.approx(0.0, abs=1e-9)
    h, h_i = unifac_excess_enthalpy(300.0, [0.3, 0.7], [ETHANOL, ETHANOL])
    np.testing.assert_allclose([h, *h_i], 0.0, atol=1e-9)


def test_dortmund_has_the_sign_of_measured_enthalpies_of_mixing():
    """Hexane/acetone mixes endothermically; dilute ethanol dissolves in water exothermically
    (measured: about -10 kJ/mol, so Dortmund gives the sign but not the size).  A table whose
    interactions do not depend on temperature has the wrong sign there."""
    hexane, water, acetone = _groups("Dortmund")
    assert unifac_excess_enthalpy(298.15, [0.5, 0.5], [hexane, acetone],
                                  "Dortmund")[0] == pytest.approx(1610, abs=5)
    assert excess_enthalpy_infinite(298.15, ETHANOL, [water],
                                    variant="Dortmund") == pytest.approx(-3718, abs=5)
    assert excess_enthalpy_infinite(298.15, ETHANOL, [water], variant="UNIFAC") > 0


def test_infinite_dilution_one_and_many_agree():
    comp = [[1.0, 0.0], [0.3, 0.7], [0.6, 1.4]]
    h, errors = excess_enthalpy_infinite_many(
        298.15, [HEXANE, None, {9999: 1}, ACETONE], [WATER, ETHANOL], comp, "Dortmund 2.0")
    assert h.shape == (4, 3)
    assert errors[0] is None and errors[1] == "no groups" and "UnknownSubgroup" in errors[2]
    assert np.all(np.isnan(h[1:3])) and np.all(np.isfinite(h[[0, 3]]))
    np.testing.assert_allclose(h[:, 1], h[:, 2])                 # compositions are normalised
    for i, solute in ((0, HEXANE), (3, ACETONE)):
        for j, xs in enumerate(comp):
            one = excess_enthalpy_infinite(298.15, solute, [WATER, ETHANOL], xs, "Dortmund 2.0")
            assert h[i, j] == pytest.approx(one, rel=1e-12)


def test_transfer_enthalpy_is_the_temperature_dependence_of_the_partition_coefficient():
    """d ln(gamma_w/gamma_o)/d(1/T) = -(h_o - h_w)/R, with the molar volumes constant."""
    T, d, xo = 298.15, 0.05, [0.3, 0.7]
    ln_k = lambda t: np.log(gamma_infinite(t, HEXANE, [WATER], variant="Dortmund")  # noqa: E731
                            / gamma_infinite(t, HEXANE, [WATER, ETHANOL], xo, "Dortmund"))
    slope = (ln_k(T + d) - ln_k(T - d)) / (1 / (T + d) - 1 / (T - d))
    h_w, h_o = excess_enthalpy_infinite_many(T, [HEXANE], [WATER, ETHANOL], [[1, 0], xo],
                                             "Dortmund")[0][0]
    assert -R * slope == pytest.approx(h_o - h_w, rel=1e-5)


def test_errors_and_extended_tables_are_those_of_the_activity_coefficients():
    with pytest.raises(UnknownSubgroup):
        unifac_excess_enthalpy(300.0, [0.5, 0.5], [{9999: 1}, WATER])
    with pytest.raises(ValueError, match="x_solvent"):
        excess_enthalpy_infinite(300.0, HEXANE, [WATER, ETHANOL])
    with pytest.raises(ValueError, match="x_solvent"):
        excess_enthalpy_infinite_many(300.0, [HEXANE], [WATER, ETHANOL], [1.0])
    a = unifac_excess_enthalpy(300.0, [0.5, 0.5], [HEXANE, WATER])[0]
    assert a == unifac_excess_enthalpy(300.0, [0.5, 0.5], [HEXANE, WATER],
                                       extend_parameters("UNIFAC"))[0]
