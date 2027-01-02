"""Mixing rules for cubic equations of state."""

from __future__ import annotations

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2, jet_outer, jet_sqrt
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel, VALID_MIXING_RULES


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
        Thermodynamic model (provides mixing_rule name and activity_model).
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
        If ``mixing_rule`` is not one of :data:`~pvttool.classes.thermo_model.VALID_MIXING_RULES`
        or Wong-Sandler is singular.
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

    if rule == "vdw":
        b = float(x @ bi)
        if kij is None:
            kij = bip.eos_cons + bip.eos_tdep * T
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - 0.5 * (kij + kij.T))
        a = float(x @ aij @ x)
        return a, b, (2.0 * (aij @ x) - a * bi / b) / (b * R * T), bi

    if rule not in VALID_MIXING_RULES:
        raise ValueError(f"Unknown mixing_rule {rule!r}; expected one of {VALID_MIXING_RULES}")

    if rule == "ws":
        # Wong-Sandler mixing rule (Wong and Sandler 1992).
        alphai = ai / (bi * R * T)
        if len(x) == 1:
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

    if rule == "umr":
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

    if rule == "vtpr":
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

    if rule == "hv":
        alpha = float(x @ alphai) - g / s1
        return alpha * b * R * T, b, alphai - ln_gamma / s1, bi

    # MHV1 and MHV2: q1 alpha + q2 alpha^2 = sum x_i (q1 alpha_i + q2 alpha_i^2) + g + sum x_i ln(b / b_i)
    q1, q2 = float(Q[0]), float(Q[1])
    ln_b = np.log(b / bi)
    rhs = float(x @ (q1 * alphai + q2 * alphai**2 + ln_b) + g)
    if rule == "mhv1":
        alpha = rhs / q1
    else:
        alpha = (-q1 - np.sqrt(max(q1**2 + 4.0 * q2 * rhs, 0.0))) / (2.0 * q2)
    alpha_bar = ((q1 * alphai + q2 * (alpha**2 + alphai**2) + ln_gamma + ln_b + bi / b - 1.0)
                 / (q1 + 2.0 * q2 * alpha))
    return float(alpha) * b * R * T, b, alpha_bar, bi


def _activity_dT(activity_model, T: float, x: np.ndarray, components, bip) -> tuple[Jet2, np.ndarray]:
    """``(Jet2(g_ert, dg/dT, d2g/dT2), gamma)``, with central-difference fallback for custom models."""
    dT_fn = getattr(activity_model, "_dT", None)
    if dT_fn is not None:
        return dT_fn(T, x, components, bip)
    h = min(1e-2, 1e-3 * T)
    g0, gamma = activity_model(T, x, components, bip)
    gp = activity_model(T + h, x, components, bip)[0]
    gm = activity_model(T - h, x, components, bip)[0]
    return Jet2(float(g0), float((gp - gm) / (2.0 * h)), float((gp - 2.0 * g0 + gm) / (h * h))), gamma


def mix_parameters_dT(
    mixture: Mixture,
    thermo: ThermoModel,
    ai: Jet2,
    bi: np.ndarray,
    s1: float,
    Q,
    kij: Jet2 | np.ndarray | None = None,
) -> tuple[Jet2, Jet2, np.ndarray, np.ndarray]:
    """As :func:`mix_parameters`, propagating exact 1st and 2nd temperature derivatives."""
    T = float(mixture.temperature)
    T_j = Jet2(T, 1.0, 0.0)
    RT = R * T_j
    x = np.asarray(mixture.mole_fraction, dtype=float)
    bip = mixture.bip
    rule = thermo.mixing_rule

    def _kij_jet() -> Jet2:
        if kij is None:
            k0 = bip.eos_cons + bip.eos_tdep * T
            k1 = np.array(bip.eos_tdep, dtype=float, copy=True)
            return Jet2(k0, k1, 0.0)
        if isinstance(kij, Jet2):
            return kij
        return Jet2(np.asarray(kij, dtype=float), 0.0, 0.0)

    if rule == "vdw":
        b = float(x @ bi)
        b_jet = Jet2(b, 0.0, 0.0)
        k_j = _kij_jet()
        k_sym = 0.5 * (k_j + k_j.T)
        aij = jet_sqrt(jet_outer(ai, ai)) * (1.0 - k_sym)
        a_jet = (x @ aij @ x).as_float()
        alpha_bar = (2.0 * (aij.v @ x) - a_jet.v * bi / b) / (b * R * T)
        return a_jet, b_jet, alpha_bar, bi

    if rule not in VALID_MIXING_RULES:
        raise ValueError(f"Unknown mixing_rule {rule!r}; expected one of {VALID_MIXING_RULES}")

    if rule == "ws":
        alphai = ai / (bi * RT)
        if len(x) == 1:
            return (x @ ai).as_float(), Jet2(float(x @ bi), 0.0, 0.0), alphai.v, bi
        k_j = _kij_jet()
        k_sym = 0.5 * (k_j + k_j.T)
        kv = np.array(k_sym.v, dtype=float, copy=True)
        np.fill_diagonal(kv, 0.0)
        kd1 = np.array(k_sym.d1, dtype=float, copy=True) if isinstance(k_sym.d1, np.ndarray) else 0.0
        if isinstance(kd1, np.ndarray):
            np.fill_diagonal(kd1, 0.0)
        kd2 = np.array(k_sym.d2, dtype=float, copy=True) if isinstance(k_sym.d2, np.ndarray) else 0.0
        if isinstance(kd2, np.ndarray):
            np.fill_diagonal(kd2, 0.0)
        k_clean = Jet2(kv, kd1, kd2)
        beta = bi - ai / RT
        bd1 = beta.d1[:, None] + beta.d1[None, :] if isinstance(beta.d1, np.ndarray) else 0.0
        bd2 = beta.d2[:, None] + beta.d2[None, :] if isinstance(beta.d2, np.ndarray) else 0.0
        Bij = 0.5 * Jet2(beta.v[:, None] + beta.v[None, :], bd1, bd2) * (1.0 - k_clean)
        Qm = (x @ Bij @ x).as_float()
        g_jet, gamma = _activity_dT(thermo.activity_model, T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        D = (x @ alphai).as_float() - g_jet / s1
        denom = 1.0 - D
        if abs(denom.v) < 1e-14:
            raise ValueError("Wong-Sandler mixing rule is singular (1 - D == 0)")
        b_jet = (Qm / denom).as_float()
        a_jet = (b_jet * D * RT).as_float()
        alpha_bar = alphai.v - ln_gamma / s1
        b_bar = (2.0 * (Bij.v @ x) - b_jet.v * (1.0 - alpha_bar)) / denom.v
        return a_jet, b_jet, alpha_bar, b_bar

    if rule == "umr":
        root_b = np.sqrt(bi)
        bij = 0.25 * (root_b[:, None] + root_b[None, :]) ** 2
        b = float(x @ bij @ x)
        b_bar = 2.0 * (bij @ x) - b
        g_jet, gamma = _activity_dT(thermo.activity_model, T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        alphai_v = ai.v / (bi * R * T)
        q1 = float(Q[0])
        a_jet = (b * (x @ (ai / bi)) + (b * R / q1) * (T_j * g_jet)).as_float()
        return a_jet, Jet2(b, 0.0, 0.0), alphai_v + ln_gamma / q1, b_bar

    if rule == "vtpr":
        b34 = bi ** 0.75
        bij = (0.5 * (b34[:, None] + b34[None, :])) ** (4.0 / 3.0)
        b = float(x @ bij @ x)
        b_bar = 2.0 * (bij @ x) - b
        g_jet, gamma = _activity_dT(thermo.activity_model, T, x, mixture.components, bip)
        ln_gamma = np.log(gamma)
        alphai_v = ai.v / (bi * R * T)
        q1 = float(Q[0])
        a_jet = (b * (x @ (ai / bi)) + (b * R / q1) * (T_j * g_jet)).as_float()
        return a_jet, Jet2(b, 0.0, 0.0), alphai_v + ln_gamma / q1, b_bar

    b = float(x @ bi)
    g_jet, gamma = _activity_dT(thermo.activity_model, T, x, mixture.components, bip)
    ln_gamma = np.log(gamma)
    alphai = ai / (bi * RT)

    if rule == "hv":
        a_jet = (b * (x @ (ai / bi)) - (b * R / s1) * (T_j * g_jet)).as_float()
        return a_jet, Jet2(b, 0.0, 0.0), alphai.v - ln_gamma / s1, bi

    q1, q2 = float(Q[0]), float(Q[1])
    ln_b = np.log(b / bi)
    alphai_v = ai.v / (bi * R * T)
    rhs = (x @ (q1 * alphai + q2 * (alphai * alphai) + ln_b)).as_float() + g_jet
    rhs_v = float(x @ (q1 * alphai_v + q2 * alphai_v**2 + ln_b) + g_jet.v)
    if rule == "mhv1":
        alpha_j = rhs / q1
        alpha_v = rhs_v / q1
    else:
        disc = q1 * q1 + 4.0 * q2 * rhs
        alpha_j = (-q1 - jet_sqrt(disc)) / (2.0 * q2) if disc.v > 0.0 else Jet2(-q1 / (2.0 * q2), 0.0, 0.0)
        alpha_v = (-q1 - np.sqrt(max(q1**2 + 4.0 * q2 * rhs_v, 0.0))) / (2.0 * q2)
    a_jet = (alpha_j * (b * RT)).as_float()
    a_jet = Jet2(float(alpha_v) * b * R * T, a_jet.d1, a_jet.d2)
    alpha_bar = ((q1 * alphai_v + q2 * (alpha_v**2 + alphai_v**2) + ln_gamma + ln_b + bi / b - 1.0)
                 / (q1 + 2.0 * q2 * alpha_v))
    return a_jet, Jet2(b, 0.0, 0.0), alpha_bar, bi
