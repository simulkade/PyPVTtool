"""Predictive Soave-Redlich-Kwong (PSRK) group-contribution equation of state.

PSRK (Holderbaum and Gmehling 1991; Horstmann et al. 2005) is the SRK
equation of state with

* the Mathias-Copeman alpha function (Mathias and Copeman 1983), whose
  constants ``c1, c2, c3`` are fitted to each component's vapour pressure
  (:attr:`~pvttool.Component.mathias_copeman`; :func:`mathias_copeman`
  looks them up by CAS); without them, ``c1`` is Soave's ``m(omega)`` and
  ``c2 = c3 = 0``, which is SRK;
* the MHV1 mixing rule with ``q1 = -0.64663``;
* UNIFAC with the PSRK parameter table as its gE model
  (:data:`~pvttool.activity.unifac.unifac_psrk`, reading each component's
  ``unifac_groups["PSRK"]``).

:func:`eos_vapor_pressure` gives a pure component's vapour pressure by any
of the toolbox's equations of state, and
:func:`fugacity_coefficient_infinite_dilution` a solute's fugacity
coefficient at infinite dilution in a liquid solvent.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._roots import select_z_roots


_R = 8.314
#: PSRK's MHV1 constant.
Q1_PSRK = -0.64663
_DATA = Path(__file__).parent.parent / "data" / "psrk_mathias_copeman.json"


@functools.lru_cache(maxsize=1)
def _mc_table() -> dict:
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


def mathias_copeman(cas: str) -> tuple[float, float, float] | None:
    """The PSRK Mathias-Copeman constants ``(c1, c2, c3)`` of the component
    with CAS number ``cas`` (ChemSep's table), or None."""
    v = _mc_table().get(cas)
    return None if v is None else tuple(float(c) for c in v)


def _mc_constants(components) -> np.ndarray:
    """``(n, 3)`` Mathias-Copeman constants, Soave's ``m`` where none are given."""
    out = []
    for c in components:
        mc = c.mathias_copeman
        if mc is None:
            w = c.acentric_factor
            mc = (0.48 + (1.574 - 0.176 * w) * w, 0.0, 0.0)
        out.append(mc)
    return np.array(out, dtype=float)


def _alpha_sqrt(T: float, Tc: np.ndarray, C: np.ndarray):
    """``sqrt(alpha)`` and its first and second temperature derivatives.

    Below the critical temperature ``sqrt(alpha) = 1 + c1 s + c2 s^2 + c3 s^3``
    with ``s = 1 - sqrt(T / Tc)``; above it, ``1 + c1 s``."""
    s = 1.0 - np.sqrt(T / Tc)
    sub = T < Tc
    c1, c2, c3 = C[:, 0], np.where(sub, C[:, 1], 0.0), np.where(sub, C[:, 2], 0.0)
    beta = 1.0 + c1 * s + c2 * s**2 + c3 * s**3
    beta_s = c1 + 2.0 * c2 * s + 3.0 * c3 * s**2
    beta_ss = 2.0 * c2 + 6.0 * c3 * s
    ds = -1.0 / (2.0 * np.sqrt(T * Tc))
    d2s = 1.0 / (4.0 * np.sqrt(Tc) * T**1.5)
    return beta, beta_s * ds, beta_ss * ds**2 + beta_s * d2s


def psrkeos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """The PSRK equation of state.

    It takes ``thermo``'s ``phase`` and ``fugacity_switch``; its mixing rule
    (MHV1, ``q1 = -0.64663``) and gE model (UNIFAC, PSRK table) are its own.
    For a single component it is SRK with the Mathias-Copeman alpha function.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.  Each component needs ``unifac_groups["PSRK"]`` when
        there is more than one.
    thermo : ThermoModel

    Returns
    -------
    z_liq, z_vap : float
        Liquid and vapour compressibility factors.
    fugacity : np.ndarray, shape (n,)
        Fugacity coefficients of the chosen phase (zeros if
        ``fugacity_switch == 0``).
    HR : float
        Residual molar enthalpy [J/mol] (the van der Waals-type estimate of
        ``da/dT``, as in :func:`~pvttool.srkeos`).
    props : dict
        Residual properties ``HR, SR, GR, VR, Cp_R, Cv_R``.
    """
    from pvttool.activity.unifac import unifac_psrk
    from pvttool.eos.srk import _S1_SRK, _fugacity_srk
    from pvttool.mixing_rules import mixing_rule

    th = dataclasses.replace(thermo, mixing_rule=3, activity_model=unifac_psrk)
    if len(mixture.components) == 1:
        th = dataclasses.replace(th, activity_model=_ideal)
    T = mixture.temperature
    p = mixture.pressure
    x = mixture.mole_fraction
    Tc = np.array([c.Tc for c in mixture.components])
    Pc = np.array([c.Pc for c in mixture.components])

    bi = 0.08664 * _R * Tc / Pc
    aci = 0.42748 * (_R * Tc) ** 2 / Pc
    beta, dbeta, d2beta = _alpha_sqrt(T, Tc, _mc_constants(mixture.components))
    ai = aci * beta**2
    Q = np.array([Q1_PSRK, 0.0])
    a, b = mixing_rule(mixture, th, ai, bi, _S1_SRK, Q)

    A_coef = a * p / (_R * T) ** 2
    B_coef = b * p / (_R * T)
    z_roots = np.roots([1.0, -1.0, A_coef - B_coef * (1.0 + B_coef), -A_coef * B_coef])
    z_liq, z_vap = select_z_roots(z_roots, B_coef)
    zz = z_liq if th.phase == 1 else z_vap

    fugacity = np.zeros(len(x))
    if th.fugacity_switch == 1:
        fugacity = _fugacity_srk(th, x, mixture.bip, ai, bi, a, b, A_coef, B_coef, zz, T,
                                 mixture, Q=Q)

    sqrt_ai = np.sqrt(aci) * beta
    dsqrt_ai = np.sqrt(aci) * dbeta
    d2sqrt_ai = np.sqrt(aci) * d2beta
    dadT = 2.0 * np.sum(x * sqrt_ai) * np.sum(x * dsqrt_ai)
    d2adT2 = 2.0 * np.sum(x * dsqrt_ai) ** 2 + 2.0 * np.sum(x * sqrt_ai) * np.sum(x * d2sqrt_ai)
    ln_term = np.log((zz + B_coef) / zz)
    HR = _R * T * (zz - 1.0) + (T * dadT - a) / b * ln_term
    SR = _R * np.log(zz - B_coef) + dadT / b * ln_term
    V_mol = zz * _R * T / p
    den = V_mol * (V_mol + b)
    dPdT_V = _R / (V_mol - b) - dadT / den
    dPdV_T = -_R * T / (V_mol - b) ** 2 + a * (2.0 * V_mol + b) / den**2
    Cv_R = -T * d2adT2 / b * ln_term
    Cp_R = Cv_R - T * dPdT_V**2 / dPdV_T - _R
    props = {"HR": HR, "SR": SR, "GR": HR - T * SR, "VR": _R * T * (zz - 1.0) / p,
             "Cp_R": Cp_R, "Cv_R": Cv_R}
    return z_liq, z_vap, fugacity, HR, props


def _ideal(T, x, components, bip=None):
    """The gE model of a single component: none."""
    return 0.0, np.ones(len(x))


def _phis(mixture: Mixture, thermo: ThermoModel) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Liquid and vapour fugacity coefficients and roots at the mixture's state."""
    tl = dataclasses.replace(thermo, phase=1, fugacity_switch=1)
    tv = dataclasses.replace(thermo, phase=2, fugacity_switch=1)
    zl, zv, phi_l, _, _ = tl.eos(mixture, tl)
    _, _, phi_v, _, _ = tv.eos(mixture, tv)
    return phi_l, phi_v, zl, zv


def eos_vapor_pressure(
    component,
    T: float,
    thermo: ThermoModel | None = None,
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """A pure component's vapour pressure [Pa] at ``T`` [K] by an equation of
    state (default PSRK, i.e. SRK with the Mathias-Copeman alpha function):
    the pressure at which its liquid and vapour fugacity coefficients are
    equal, by successive substitution ``P <- P phi_L / phi_V``.

    Raises
    ------
    ValueError
        If ``T`` is not below the critical temperature, or the iteration does
        not converge.
    """
    if T >= component.Tc:
        raise ValueError(f"{component.name}: T = {T} K is not below Tc = {component.Tc} K")
    thermo = thermo or ThermoModel(eos=psrkeos)
    Tr = T / component.Tc
    P = component.Pc * 10.0 ** (7.0 / 3.0 * (1.0 + component.acentric_factor) * (1.0 - 1.0 / Tr))
    mix = Mixture(components=[component], temperature=T, pressure=P)
    mix.mole_fraction = np.array([1.0])
    for _ in range(max_iter):
        mix.pressure = P
        phi_l, phi_v, zl, zv = _phis(mix, thermo)
        if abs(zv - zl) < 1e-9:
            # One root: move toward the two-phase region.
            P = P * (2.0 if zl > 0.3 else 0.5)
            continue
        ratio = float(phi_l[0] / phi_v[0])
        P *= ratio
        if abs(ratio - 1.0) < tol:
            return float(P)
    raise ValueError(f"{component.name}: vapour pressure at {T} K did not converge")


def fugacity_coefficient_infinite_dilution(
    solute,
    solvent: list,
    x_solvent,
    T: float,
    P: float = 101325.0,
    thermo: ThermoModel | None = None,
) -> float:
    """The fugacity coefficient of ``solute`` at infinite dilution in a liquid
    ``solvent`` (its components and mole fractions) at ``T`` [K] and ``P``
    [Pa], by an equation of state (default PSRK).

    The solute's fugacity is then ``x phi P``; with an ideal gas over the
    liquid, its gas/liquid partition coefficient is ``phi P v_liquid / (R T)``.
    """
    thermo = thermo or ThermoModel(eos=psrkeos)
    xs = np.asarray(x_solvent, dtype=float)
    mix = Mixture(components=[solute, *solvent], temperature=T, pressure=P)
    mix.mole_fraction = np.concatenate([[0.0], xs / xs.sum()])
    tl = dataclasses.replace(thermo, phase=1, fugacity_switch=1)
    _, _, phi, _, _ = tl.eos(mix, tl)
    return float(phi[0])
