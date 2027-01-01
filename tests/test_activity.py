"""NRTL, Wilson and UNIQUAC: thermodynamic identities for any number of components."""

import numpy as np
import pytest

from pvttool._constants import R
from pvttool import BIP, nrtl, uniquac, wilson

T = 330.0
MODELS = (nrtl, wilson, uniquac)


def _bip(n, seed=0):
    """Random parameters; the diagonals are left at BIP's default, zero."""
    rng = np.random.default_rng(seed)
    b = BIP(n)
    off = ~np.eye(n, dtype=bool)
    b.nrtl_cons[off] = rng.uniform(-2000.0, 4000.0, off.sum())
    b.nrtl_tdep[off] = rng.uniform(-2.0, 2.0, off.sum())
    b.nrtl_alfa[off] = 0.3
    b.wilson_cons[off] = rng.uniform(0.2, 1.5, off.sum())
    b.wilson_tdep[off] = rng.uniform(0.0, 1e-3, off.sum())
    b.uniquac_cons[off] = rng.uniform(-800.0, 2000.0, off.sum())
    b.uniquac_r = rng.uniform(1.0, 5.0, n)
    b.uniquac_q = rng.uniform(1.0, 4.0, n)
    return b


def _sub(b, keep):
    """The parameters of the components ``keep``."""
    out = BIP(len(keep))
    for name, v in vars(b).items():
        if name != "n":
            setattr(out, name, v[np.ix_(keep, keep)] if v.ndim == 2 else v[keep])
    return out


def _run(model, x, b):
    return model(T, np.asarray(x, dtype=float), [None] * len(x), b)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_ln_gamma_is_the_derivative_of_the_excess_gibbs_energy(model, n):
    b = _bip(n)
    x = np.random.default_rng(n).dirichlet(np.ones(n))
    g, gamma = _run(model, x, b)
    assert g == pytest.approx(x @ np.log(gamma), abs=1e-12)

    def n_g(moles):
        return moles.sum() * _run(model, moles / moles.sum(), b)[0]

    h = 1e-5
    for i, e in enumerate(np.eye(n)):
        slope = (n_g(x + h * e) - n_g(x - h * e)) / (2 * h)
        assert np.log(gamma[i]) == pytest.approx(slope, abs=1e-7)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("absent", [0, 1, 2])
def test_an_absent_component_changes_nothing_for_the_others(model, absent):
    b = _bip(3)
    keep = [i for i in range(3) if i != absent]
    x = np.zeros(3)
    x[keep] = 0.3, 0.7
    g3, gamma3 = _run(model, x, b)
    g2, gamma2 = _run(model, x[keep], _sub(b, keep))
    assert g3 == pytest.approx(g2, abs=1e-12)
    assert gamma3[keep] == pytest.approx(gamma2, rel=1e-12)
    # infinite dilution: finite, and the limit of a small mole fraction
    near = x * (1.0 - 1e-9)
    near[absent] = 1e-9
    assert gamma3[absent] == pytest.approx(_run(model, near, b)[1][absent], rel=1e-6)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("n", [2, 3])
def test_a_pure_component_has_unit_activity_coefficient(model, n):
    b = _bip(n)
    for i, x in enumerate(np.eye(n)):
        g, gamma = _run(model, x, b)
        assert g == pytest.approx(0.0, abs=1e-12)
        assert gamma[i] == pytest.approx(1.0, rel=1e-12)
        assert np.all(np.isfinite(gamma))


def test_binary_nrtl_and_wilson_formulas():
    """The binary textbook forms (Renon & Prausnitz 1968; Wilson 1964)."""
    b = _bip(2)
    x1, x2 = x = np.array([0.35, 0.65])
    tau = (b.nrtl_cons + b.nrtl_tdep * T) / (R * T)
    G = np.exp(-0.3 * tau)
    ln1 = x2**2 * (tau[1, 0] * (G[1, 0] / (x1 + x2 * G[1, 0]))**2
                   + tau[0, 1] * G[0, 1] / (x2 + x1 * G[0, 1])**2)
    assert np.log(nrtl(T, x, [None] * 2, b)[1][0]) == pytest.approx(ln1, rel=1e-5)
    L = b.wilson_cons + b.wilson_tdep * T
    ln1 = -np.log(x1 + L[0, 1] * x2) + x2 * (L[0, 1] / (x1 + L[0, 1] * x2)
                                            - L[1, 0] / (L[1, 0] * x1 + x2))
    assert np.log(wilson(T, x, [None] * 2, b)[1][0]) == pytest.approx(ln1, rel=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_the_parameters_are_not_modified(model):
    b = _bip(3)
    before = {k: np.copy(v) for k, v in vars(b).items()}
    _run(model, [0.2, 0.3, 0.5], b)
    for k, v in vars(b).items():
        assert np.array_equal(v, before[k]), k


def test_wilson_accepts_list_composition():
    b = _bip(2)
    g_list, gamma_list = wilson(T, [0.5, 0.5], [None, None], b)
    g_arr, gamma_arr = wilson(T, np.array([0.5, 0.5]), [None, None], b)
    assert g_list == pytest.approx(g_arr)
    np.testing.assert_allclose(gamma_list, gamma_arr)
