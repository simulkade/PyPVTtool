"""Wilson activity coefficient model."""

from __future__ import annotations

import numpy as np

from pvttool._jet import Jet2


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


def _wilson_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[Jet2, np.ndarray]:
    x = np.asarray(x, dtype=float)
    T = float(T)
    L0 = np.array(bip.wilson_cons + bip.wilson_tdep * T, dtype=float, copy=True)
    L1 = np.array(bip.wilson_tdep, dtype=float, copy=True)
    np.fill_diagonal(L0, 1.0)
    np.fill_diagonal(L1, 0.0)
    S0 = L0 @ x
    S1 = L1 @ x
    r = S1 / S0
    g_jet = Jet2(float(-x @ np.log(S0)), float(-x @ r), float(x @ (r * r)))
    ln_gamma = 1.0 - np.log(S0) - (x / S0) @ L0
    return g_jet, np.exp(ln_gamma)


wilson._dT = _wilson_dT
