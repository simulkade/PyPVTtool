"""Non-Random Two-Liquid (NRTL) activity coefficient model."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2, jet_exp


def nrtl(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[float, np.ndarray]:
    """Non-Random Two-Liquid activity coefficient model.

    Parameters
    ----------
    T : float
        Temperature [K].
    x : np.ndarray, shape (n,)
        Mole fractions.
    components : list[Component]
        Pure-component objects (not used by NRTL; included for API uniformity).
    bip : BIP
        Binary interaction parameters.  Relevant fields:
        ``nrtl_cons``, ``nrtl_tdep``, ``nrtl_tdep2``, ``nrtl_tdepm1``,
        ``nrtl_tdeplog``, ``nrtl_alfa``.

    Returns
    -------
    g_ert : float
        Excess Gibbs energy divided by RT [dimensionless].
    gamma : np.ndarray, shape (n,)
        Activity coefficients.
    """
    x = np.asarray(x, dtype=float)
    A = (bip.nrtl_cons
         + bip.nrtl_tdep * T
         + bip.nrtl_tdep2 * T**2
         + bip.nrtl_tdepm1 / T
         + bip.nrtl_tdeplog * np.log(T))
    np.fill_diagonal(A, 0.0)
    tau = A / (R * T)
    G = np.exp(-bip.nrtl_alfa * tau)     # G_ii = 1

    # ln gamma_i = C_i/S_i + sum_j x_j G_ij/S_j (tau_ij - C_j/S_j)
    # with S_j = sum_k x_k G_kj and C_j = sum_k x_k tau_kj G_kj
    S = x @ G
    ratio = (x @ (tau * G)) / S
    ln_gamma = ratio + (tau * G) @ (x / S) - G @ (x * ratio / S)
    return float(x @ ratio), np.exp(ln_gamma)


def _nrtl_ln_gamma_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    T = float(T)
    A0 = np.array(
        bip.nrtl_cons
        + bip.nrtl_tdep * T
        + bip.nrtl_tdep2 * T**2
        + bip.nrtl_tdepm1 / T
        + bip.nrtl_tdeplog * np.log(T),
        dtype=float,
        copy=True,
    )
    A1 = np.array(
        bip.nrtl_tdep + 2.0 * bip.nrtl_tdep2 * T - bip.nrtl_tdepm1 / T**2 + bip.nrtl_tdeplog / T,
        dtype=float,
        copy=True,
    )
    A2 = np.array(
        2.0 * bip.nrtl_tdep2 + 2.0 * bip.nrtl_tdepm1 / T**3 - bip.nrtl_tdeplog / T**2,
        dtype=float,
        copy=True,
    )
    np.fill_diagonal(A0, 0.0)
    np.fill_diagonal(A1, 0.0)
    np.fill_diagonal(A2, 0.0)
    tau = Jet2(A0, A1, A2) / (R * Jet2(T, 1.0, 0.0))
    G = jet_exp(-bip.nrtl_alfa * tau)
    S = x @ G
    tG = tau * G
    ratio = (x @ tG) / S
    ln_gamma = ratio + tG @ (x / S) - G @ (x * ratio / S)
    return ln_gamma.v, ln_gamma.d1, ln_gamma.d2


def _nrtl_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[Jet2, np.ndarray]:
    x = np.asarray(x, dtype=float)
    ln0, ln1, ln2 = _nrtl_ln_gamma_dT(T, x, components, bip)
    return Jet2(float(x @ ln0), float(x @ ln1), float(x @ ln2)), np.exp(ln0)


nrtl._dT = _nrtl_dT
nrtl._ln_gamma_dT = _nrtl_ln_gamma_dT
