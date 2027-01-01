"""Mixing rules for cubic equations of state."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel


def mixing_rule(
    mixture: Mixture,
    thermo: ThermoModel,
    ai: np.ndarray,
    bi: np.ndarray,
    s1: float,
    Q: np.ndarray,
) -> tuple[float, float]:
    """Compute mixture EOS parameters a and b using the specified mixing rule.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (provides temperature, mole_fraction, bip, components).
    thermo : ThermoModel
        Thermodynamic model (provides mixing_rule number and activity_model).
    ai : np.ndarray, shape (n,)
        Pure-component a(T) parameters [Pa*m^6/mol^2].
    bi : np.ndarray, shape (n,)
        Pure-component b parameters [m^3/mol].
    s1 : float
        Huron-Vidal constant (0.623225 for PR, ln(2) for SRK).
    Q : np.ndarray, shape (2,)
        MHV constants [q1, q2]; zeros for vdW and Huron-Vidal.

    Returns
    -------
    a : float
        Mixture a parameter.
    b : float
        Mixture b parameter.

    Raises
    ------
    NotImplementedError
        If mixing_rule == 5 (Wong-Sandler, not implemented).
    """
    return mix_parameters(mixture, thermo, ai, bi, s1, Q)[:2]


def mix_parameters(mixture, thermo, ai, bi, s1, Q, kij=None) -> tuple[float, float, np.ndarray]:
    """``a`` and ``b`` as :func:`mixing_rule` gives them, and each component's partial molar
    ``alpha = a / (b R T)``, the derivative of ``n alpha`` with respect to ``n_i``, from which the
    fugacity coefficients follow.  ``kij`` replaces that of the mixture's ``bip``."""
    T = mixture.temperature
    x = np.asarray(mixture.mole_fraction, dtype=float)
    bip = mixture.bip
    rule = thermo.mixing_rule
    b = float(x @ bi)

    if rule == 1:
        if kij is None:
            kij = bip.eos_cons + bip.eos_tdep * T
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - 0.5 * (kij + kij.T))
        a = float(x @ aij @ x)
        return a, b, (2.0 * (aij @ x) - a * bi / b) / (b * R * T)

    if rule not in (2, 3, 4):
        raise NotImplementedError("Wong-Sandler mixing rule (rule 5) is not yet implemented.")

    g, gamma = thermo.activity_model(T, x, mixture.components, bip)
    ln_gamma = np.log(gamma)
    alphai = ai / (bi * R * T)

    if rule == 2:
        alpha = float(x @ alphai) - g / s1
        return alpha * b * R * T, b, alphai - ln_gamma / s1

    # MHV1 and MHV2: q1 alpha + q2 alpha^2 = sum x_i (q1 alpha_i + q2 alpha_i^2) + g + sum x_i ln(b / b_i)
    q1, q2 = float(Q[0]), float(Q[1])
    ln_b = np.log(b / bi)
    rhs = float(x @ (q1 * alphai + q2 * alphai**2 + ln_b) + g)
    if rule == 3:
        alpha = rhs / q1
    else:
        alpha = (-q1 - np.sqrt(max(q1**2 + 4.0 * q2 * rhs, 0.0))) / (2.0 * q2)
    alpha_bar = ((q1 * alphai + q2 * (alpha**2 + alphai**2) + ln_gamma + ln_b + bi / b - 1.0)
                 / (q1 + 2.0 * q2 * alpha))
    return float(alpha) * b * R * T, b, alpha_bar
