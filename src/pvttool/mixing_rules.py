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
        MHV/UMR/VTPR constants [q1, q2]; zeros for vdW, Huron-Vidal and Wong-Sandler.

    Returns
    -------
    a : float
        Mixture a parameter.
    b : float
        Mixture b parameter.

    Raises
    ------
    ValueError
        If ``mixing_rule`` is not in ``1..7`` or Wong-Sandler is singular.
    """
    return mix_parameters(mixture, thermo, ai, bi, s1, Q)[:2]


def mix_parameters(mixture, thermo, ai, bi, s1, Q, kij=None) -> tuple[float, float, np.ndarray, np.ndarray]:
    """``a`` and ``b`` as :func:`mixing_rule` gives them, each component's partial molar
    ``alpha = a / (b R T)`` (the derivative of ``n alpha`` with respect to ``n_i``), and each
    component's partial molar covolume ``b_bar`` (the derivative of ``n b`` with respect to ``n_i``),
    from which the fugacity coefficients follow.  ``kij`` replaces that of the mixture's ``bip``."""
    T = mixture.temperature
    x = np.asarray(mixture.mole_fraction, dtype=float)
    bip = mixture.bip
    rule = thermo.mixing_rule

    if rule == 1:
        b = float(x @ bi)
        if kij is None:
            kij = bip.eos_cons + bip.eos_tdep * T
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - 0.5 * (kij + kij.T))
        a = float(x @ aij @ x)
        return a, b, (2.0 * (aij @ x) - a * bi / b) / (b * R * T), bi

    if rule not in (2, 3, 4, 5, 6, 7):
        raise ValueError(f"Unknown mixing_rule {rule!r}; expected 1..7")

    if rule == 5:
        # Wong-Sandler mixing rule (Wong and Sandler 1992).
        alphai = ai / (bi * R * T)
        if len(x) == 1 or np.count_nonzero(x > 0) == 1:
            return float(x @ ai), float(x @ bi), alphai, bi
        k = (bip.eos_cons + bip.eos_tdep * T) if kij is None else np.asarray(kij, dtype=float)
        k_sym = 0.5 * (k + k.T)
        k_sym = k_sym - np.diag(np.diag(k_sym))
        beta = bi - ai / (R * T)
        Bij = 0.5 * (beta[:, None] + beta[None, :]) * (1.0 - k_sym)
        Qm = float(x @ Bij @ x)
        g, gamma = thermo.activity_model(T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        D = float(x @ alphai) - g / s1
        denom = 1.0 - D
        if abs(denom) < 1e-14:
            raise ValueError("Wong-Sandler mixing rule is singular (1 - D == 0)")
        b = Qm / denom
        a = b * D * R * T
        alpha_bar = alphai - ln_gamma / s1
        b_bar = (2.0 * (Bij @ x) - b * (1.0 - alpha_bar)) / denom
        return float(a), float(b), alpha_bar, b_bar

    if rule == 6:
        # Universal Mixing Rule (UMR, Voutsas et al. 2004).
        root_b = np.sqrt(bi)
        bij = 0.25 * (root_b[:, None] + root_b[None, :]) ** 2
        b = float(x @ bij @ x)
        b_bar = 2.0 * (bij @ x) - b
        g, gamma = thermo.activity_model(T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        alphai = ai / (bi * R * T)
        q1 = float(Q[0])
        alpha = float(x @ alphai) + g / q1
        alpha_bar = alphai + ln_gamma / q1
        return float(alpha * b * R * T), float(b), alpha_bar, b_bar

    if rule == 7:
        # VTPR mixing rule (Ahlers and Gmehling 2001).
        b34 = bi ** 0.75
        bij = (0.5 * (b34[:, None] + b34[None, :])) ** (4.0 / 3.0)
        b = float(x @ bij @ x)
        b_bar = 2.0 * (bij @ x) - b
        g, gamma = thermo.activity_model(T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        alphai = ai / (bi * R * T)
        q1 = float(Q[0])
        alpha = float(x @ alphai) + g / q1
        alpha_bar = alphai + ln_gamma / q1
        return float(alpha * b * R * T), float(b), alpha_bar, b_bar

    b = float(x @ bi)
    g, gamma = thermo.activity_model(T, x, mixture.components, bip)
    ln_gamma = np.log(gamma)
    alphai = ai / (bi * R * T)

    if rule == 2:
        alpha = float(x @ alphai) - g / s1
        return alpha * b * R * T, b, alphai - ln_gamma / s1, bi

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
    return float(alpha) * b * R * T, b, alpha_bar, bi
