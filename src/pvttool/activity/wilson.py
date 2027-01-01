"""Wilson activity coefficient model."""

from __future__ import annotations

import numpy as np


def wilson(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[float, np.ndarray]:
    """Wilson activity coefficient model.

    ``Lambda_ij = wilson_cons[i, j] + wilson_tdep[i, j] * T`` is the dimensionless
    Wilson parameter itself, not an energy; ``Lambda_ii`` is always 1.  An ideal
    mixture has every ``Lambda_ij = 1``, so the off-diagonal entries must be set:
    the zeros a new :class:`~pvttool.BIP` holds do not describe a real mixture.

    Parameters
    ----------
    T : float
        Temperature [K].
    x : np.ndarray, shape (n,)
        Mole fractions.
    components : list[Component]
        Pure-component objects (not used; included for API uniformity).
    bip : BIP
        Binary interaction parameters.  Uses ``wilson_cons`` and
        ``wilson_tdep``.

    Returns
    -------
    g_ert : float
        Excess Gibbs energy divided by RT [dimensionless].
    gamma : np.ndarray, shape (n,)
        Activity coefficients.
    """
    x = np.asarray(x, dtype=float)
    L = bip.wilson_cons + bip.wilson_tdep * T
    np.fill_diagonal(L, 1.0)

    # ln gamma_i = 1 - ln S_i - sum_k x_k Lambda_ki / S_k, S_i = sum_j Lambda_ij x_j
    S = L @ x
    ln_gamma = 1.0 - np.log(S) - (x / S) @ L
    return float(-x @ np.log(S)), np.exp(ln_gamma)
