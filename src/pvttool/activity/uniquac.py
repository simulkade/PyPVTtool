"""Universal Quasi-Chemical (UNIQUAC) activity coefficient model."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2, jet_log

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
        Pure-component objects (uses ``uniquac_r`` and ``uniquac_q`` attributes).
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
    r = bip.uniquac_r if np.any(bip.uniquac_r != 0) else np.array([c.uniquac_r for c in components])
    q = bip.uniquac_q if np.any(bip.uniquac_q != 0) else np.array([c.uniquac_q for c in components])

    if not (np.all(r > 0) and np.all(q > 0)):
        raise ValueError("UNIQUAC needs r and q of every component: set bip.uniquac_r and bip.uniquac_q, "
                         "or Component.uniquac_r and uniquac_q")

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


def _uniquac_ln_gamma_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    T = float(T)
    r = bip.uniquac_r if np.any(bip.uniquac_r != 0) else np.array([c.uniquac_r for c in components])
    q = bip.uniquac_q if np.any(bip.uniquac_q != 0) else np.array([c.uniquac_q for c in components])

    if not (np.all(r > 0) and np.all(q > 0)):
        raise ValueError("UNIQUAC needs r and q of every component: set bip.uniquac_r and bip.uniquac_q, "
                         "or Component.uniquac_r and uniquac_q")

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

    tau = Jet2(tau0, tau1, tau2)
    S = Jet2(S0, S1, S2)
    ln_comb = 1.0 - V + np.log(V) - _z / 2.0 * q * (1.0 - V / F + np.log(V / F))
    ln_res = q * (1.0 - jet_log(S) - tau @ (theta / S))
    return ln_comb + ln_res.v, ln_res.d1, ln_res.d2


def _uniquac_dT(
    T: float,
    x: np.ndarray,
    components: list,
    bip,
) -> tuple[Jet2, np.ndarray]:
    x = np.asarray(x, dtype=float)
    ln0, ln1, ln2 = _uniquac_ln_gamma_dT(T, x, components, bip)
    return Jet2(float(x @ ln0), float(x @ ln1), float(x @ ln2)), np.exp(ln0)


uniquac._dT = _uniquac_dT
uniquac._ln_gamma_dT = _uniquac_ln_gamma_dT
