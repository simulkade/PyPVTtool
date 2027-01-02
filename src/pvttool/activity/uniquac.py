"""Universal Quasi-Chemical (UNIQUAC) activity coefficient model."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2

_z = 10  # coordination number


def uniquac(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[float, np.ndarray]:
    """UNIQUAC activity coefficient model.

    Parameters
    ----------
    T : float
        Temperature [K].
    x : np.ndarray, shape (n,)
        Mole fractions.
    components : list[Component]
        Pure-component objects (uses ``uniquacR`` and ``uniquacQ`` attributes).
    bip : BIP
        Binary interaction parameters.  Uses ``uniquac_cons``, ``uniquac_tdep``,
        ``uniquac_r`` and ``uniquac_q``.

    Returns
    -------
    g_ert : float
        Excess Gibbs energy divided by RT [dimensionless].
    gamma : np.ndarray, shape (n,)
        Activity coefficients.
    """
    x = np.asarray(x, dtype=float)
    r = bip.uniquac_r if np.any(bip.uniquac_r != 0) else np.array([c.uniquacR for c in components])
    q = bip.uniquac_q if np.any(bip.uniquac_q != 0) else np.array([c.uniquacQ for c in components])

    if not (np.all(r > 0) and np.all(q > 0)):
        raise ValueError("UNIQUAC needs r and q of every component: set bip.uniquac_r and bip.uniquac_q, "
                         "or Component.uniquacR and uniquacQ")

    A = bip.uniquac_cons + bip.uniquac_tdep * T
    np.fill_diagonal(A, 0.0)
    tau = np.exp(-A / (R * T))           # tau_ii = 1

    # Volume and area fractions over mole fraction, which stay finite at x_i = 0
    V = r / (x @ r)
    F = q / (x @ q)
    theta = x * F
    S = theta @ tau                      # S_i = sum_j theta_j tau_ji

    ln_comb = 1.0 - V + np.log(V) - _z / 2.0 * q * (1.0 - V / F + np.log(V / F))
    ln_res = q * (1.0 - np.log(S) - tau @ (theta / S))
    ln_gamma = ln_comb + ln_res
    return float(x @ ln_gamma), np.exp(ln_gamma)


def _uniquac_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[Jet2, np.ndarray]:
    x = np.asarray(x, dtype=float)
    T = float(T)
    r = bip.uniquac_r if np.any(bip.uniquac_r != 0) else np.array([c.uniquacR for c in components])
    q = bip.uniquac_q if np.any(bip.uniquac_q != 0) else np.array([c.uniquacQ for c in components])

    if not (np.all(r > 0) and np.all(q > 0)):
        raise ValueError("UNIQUAC needs r and q of every component: set bip.uniquac_r and bip.uniquac_q, "
                         "or Component.uniquacR and uniquacQ")

    cons = np.array(bip.uniquac_cons, dtype=float, copy=True)
    tdep = np.array(bip.uniquac_tdep, dtype=float, copy=True)
    np.fill_diagonal(cons, 0.0)
    np.fill_diagonal(tdep, 0.0)
    u1 = cons / (R * T**2)
    u2 = -2.0 * cons / (R * T**3)
    tau0 = np.exp(-(cons / T + tdep) / R)
    tau1 = tau0 * u1
    tau2 = tau0 * (u2 + u1 * u1)

    V = r / (x @ r)
    F = q / (x @ q)
    theta = x * F
    S0 = theta @ tau0
    S1 = theta @ tau1
    S2 = theta @ tau2
    lnS1 = S1 / S0
    lnS2 = S2 / S0 - lnS1 * lnS1

    ln_comb = 1.0 - V + np.log(V) - _z / 2.0 * q * (1.0 - V / F + np.log(V / F))
    ln_res = q * (1.0 - np.log(S0) - tau0 @ (theta / S0))
    ln_gamma = ln_comb + ln_res
    # The residual gE/RT simplifies identically to -sum_i x_i q_i ln S_i.
    g_jet = Jet2(float(x @ ln_gamma), float(-(x * q) @ lnS1), float(-(x * q) @ lnS2))
    return g_jet, np.exp(ln_gamma)


uniquac._dT = _uniquac_dT
