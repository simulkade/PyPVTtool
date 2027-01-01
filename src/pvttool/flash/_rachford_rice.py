"""Rachford-Rice equation solver and helpers."""

from __future__ import annotations

import numpy as np


def xy_calc(
    composition: np.ndarray,
    vapor_frac: float,
    ki: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute liquid and vapor compositions from feed and K-values.

    Parameters
    ----------
    composition : np.ndarray, shape (n,)
        Overall mole fractions.
    vapor_frac : float
        Vapor mole fraction.
    ki : np.ndarray, shape (n,)
        K-values.

    Returns
    -------
    liquid_x : np.ndarray, shape (n,)
        Liquid mole fractions.
    vapor_y : np.ndarray, shape (n,)
        Vapor mole fractions.
    """
    liquid_x = composition / (1.0 + vapor_frac * (ki - 1.0))
    vapor_y = ki * liquid_x
    return liquid_x, vapor_y


def rachford_rice_nr(
    composition: np.ndarray,
    ki: np.ndarray,
    vapor_frac_est: float = 0.5,
) -> tuple[float, bool]:
    """Solve the Rachford-Rice equation, ``sum z_i (K_i - 1) / (1 + V (K_i - 1)) = 0``.

    Newton's method, kept by bisection inside ``1 / (1 - K_max) < V < 1 / (1 - K_min)``: the
    interval in which both phases have positive mole fractions, and in which the equation falls
    monotonically and has one root.  It contains [0, 1].

    Parameters
    ----------
    composition : np.ndarray, shape (n,)
        Overall mole fractions, all positive.
    ki : np.ndarray, shape (n,)
        K-values.
    vapor_frac_est : float, optional
        Initial vapor fraction guess (default 0.5).

    Returns
    -------
    vf : float
        Vapor fraction; NaN if the K-values are not on both sides of 1, as there is no root then.
    converged : bool
        True if the root was found.
    """
    km1 = ki - 1.0
    if not (km1.max() > 0.0 > km1.min()):
        return float("nan"), False
    low, high = -1.0 / km1.max(), -1.0 / km1.min()
    vf = vapor_frac_est if low < vapor_frac_est < high else 0.5 * (low + high)
    for _ in range(200):
        t = km1 / (1.0 + vf * km1)
        f = float(composition @ t)
        if f > 0.0:
            low = vf
        else:
            high = vf
        new = vf + f / float(composition @ t**2)
        if abs(new - vf) <= 1e-15 * (1.0 + abs(vf)):
            return float(vf), True
        if not low < new < high:
            new = 0.5 * (low + high)
        vf = new
    return float(vf), high - low < 1e-10 * (1.0 + abs(vf))
