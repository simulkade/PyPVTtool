"""Non-Random Two-Liquid (NRTL) activity coefficient model."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R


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
