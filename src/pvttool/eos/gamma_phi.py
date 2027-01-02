"""The gamma-phi model: an activity model for the liquid and an ideal gas for the vapour.

It has the form of an equation of state, so the flashes, the bubble and dew points and the stability tests
work with it.
"""

from __future__ import annotations

import math

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2
from pvttool.classes.component import Component
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PROPERTIES
from pvttool.volume import saturated_liquid_volume


class VapourPressureError(ValueError):
    """A component has no vapour pressure at the temperature."""


def _ln_psat(components, T: float) -> np.ndarray:
    out = []
    for c in components:
        if T >= c.Tc:
            raise VapourPressureError(f"gamma_phi: {c.name} is above its critical temperature ({c.Tc:.5g} K) "
                                      f"at {T:.5g} K; use an equation of state such as psrkeos")
        p = c.vapor_pressure(T)
        if not p > 0.0:
            raise VapourPressureError(f"gamma_phi: {c.name} has no vapour pressure at {T:.5g} K")
        out.append(np.log(p))
    return np.array(out)


def _safe_fd_jet(fn, T: float, T_max: float) -> Jet2:
    """Adaptive central/backward difference fallback for custom callables without ``_dT``."""
    f0 = float(fn(T))
    margin = T_max - T
    if margin > 0.01 and T > 0.01:
        h = min(0.01, 0.5 * margin)
        up, down = float(fn(T + h)), float(fn(T - h))
        return Jet2(f0, (up - down) / (2.0 * h), (up - 2.0 * f0 + down) / (h * h))
    if margin >= 1e-6 and T > 0.5 * margin:
        h = 0.5 * margin
        up, down = float(fn(T + h)), float(fn(T - h))
        return Jet2(f0, (up - down) / (2.0 * h), (up - 2.0 * f0 + down) / (h * h))
    h = min(0.01, 0.25 * T)
    f1, f2 = float(fn(T - h)), float(fn(T - 2.0 * h))
    return Jet2(f0, (3.0 * f0 - 4.0 * f1 + f2) / (2.0 * h), (f0 - 2.0 * f1 + f2) / (h * h))


def _ln_psat_dT(components, T: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ln Psat``, ``d ln Psat / dT`` and ``d2 ln Psat / dT2`` (exact for extended Antoine)."""
    l0, l1, l2 = [], [], []
    for c in components:
        if T >= c.Tc:
            raise VapourPressureError(f"gamma_phi: {c.name} is above its critical temperature ({c.Tc:.5g} K) "
                                      f"at {T:.5g} K; use an equation of state such as psrkeos")
        p = c.vapor_pressure(T)
        if not p > 0.0:
            raise VapourPressureError(f"gamma_phi: {c.name} has no vapour pressure at {T:.5g} K")
        if type(c).vapor_pressure is Component.vapor_pressure and "vapor_pressure" not in c.__dict__:
            c0, c1, c2, c3, c4 = c.psat_coefs
            ln_p = c0 + c1 / T + c2 * math.log(T) + (c3 * T ** c4 if c3 != 0.0 else 0.0)
            d1 = -c1 / (T * T) + c2 / T + (c3 * c4 * T ** (c4 - 1.0) if (c3 != 0.0 and c4 != 0.0) else 0.0)
            d2 = (2.0 * c1 / (T * T * T) - c2 / (T * T)
                  + (c3 * c4 * (c4 - 1.0) * T ** (c4 - 2.0)
                     if (c3 != 0.0 and c4 != 0.0 and c4 != 1.0) else 0.0))
            l0.append(ln_p)
            l1.append(d1)
            l2.append(d2)
        else:
            def _one(temp, comp=c):
                pv = comp.vapor_pressure(temp)
                if not pv > 0.0:
                    raise VapourPressureError(f"gamma_phi: {comp.name} has no vapour pressure at {temp:.5g} K")
                return math.log(pv)
            j = _safe_fd_jet(_one, T, float(c.Tc))
            l0.append(float(j.v))
            l1.append(float(j.d1))
            l2.append(float(j.d2))
    return np.array(l0, dtype=float), np.array(l1, dtype=float), np.array(l2, dtype=float)


def _volume(c, T: float) -> float:
    """Molar volume of the saturated liquid [m³/mol]."""
    z = 0.29056 - 0.08775 * c.acentric_factor
    v_c = c.Vc if np.isfinite(c.Vc) else R * c.Tc * z / c.Pc
    return float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, v_c))


def gamma_phi(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """Modified Raoult's law, ``y_i P = x_i gamma_i P_sat,i``, in the form of an equation of state.

    Use it as ``ThermoModel(eos=gamma_phi, activity_model=...)`` with any activity model: ``unifac`` and
    ``unifac_dortmund`` need no parameters for components of the database, and ``BIP.from_database`` has
    some for ``nrtl`` and ``uniquac``.  The vapour pressures are the components' own correlations.

    It is for low pressure (up to a few bar) and for components below their critical temperatures.  The
    vapour is an ideal gas, which is wrong for carboxylic acids (they form dimers), and the effect of pressure on the
    liquid is left out.  Liquid residual enthalpy ``HR`` and heat capacity ``Cp_R`` come from
    ``-R T^2 d ln(gamma P_sat) / dT``, which implicitly assumes ``Delta Z_vap = 1`` and no Poynting effect;
    they are accurate at low pressure and low reduced temperature (``Tr << 1``) and deviate as ``T`` approaches
    ``Tc``.  Two liquids are treated as well: :func:`~pvttool.lle_flash` uses the activity model only.
    There is no critical point, so :func:`~pvttool.phase_envelope` does not apply.

    Parameters
    ----------
    mixture : Mixture
    thermo : ThermoModel
        Its ``activity_model``, ``phase`` and switches are used.

    Returns
    -------
    z_liq, z_vap : float
        ``P v / R T`` of the liquid (Yamada and Gunn's volumes, additive) and 1.
    fugacity : np.ndarray, shape (n,)
        ``gamma_i P_sat,i / P`` of the liquid, or 1.
    HR : float
        Enthalpy relative to the ideal gas [J/mol].
    props : dict
        As :func:`~pvttool.preos`.  The liquid's ``Cv_R``, ``dP_dT`` and ``dP_dv`` are NaN.

    Raises
    ------
    VapourPressureError
        If a component is at or above its critical temperature, or has no vapour pressure correlation.  It is a
        ``ValueError``.
    """
    T, P = float(mixture.temperature), float(mixture.pressure)
    x = np.asarray(mixture.mole_fraction, dtype=float)
    components = mixture.components

    liquid = thermo.phase == 1
    if thermo.residual_switch == 1 and liquid:
        ln_p0, ln_p1, ln_p2 = _ln_psat_dT(components, T)
        if len(components) == 1:
            g_jet = Jet2(0.0, 0.0, 0.0)
            ln_gamma = np.zeros(1)
        else:
            dT_fn = getattr(thermo.activity_model, "_dT", None)
            if dT_fn is not None:
                g_jet, gamma = dT_fn(T, x, components, mixture.bip)
                ln_gamma = np.log(gamma)
            else:
                gamma = thermo.activity_model(T, x, components, mixture.bip)[1]
                ln_gamma = np.log(gamma)
                T_max = min(float(c.Tc) for c in components)
                g_jet = _safe_fd_jet(
                    lambda t: float(x @ np.log(thermo.activity_model(t, x, components, mixture.bip)[1])),
                    T, T_max,
                )
        here = ln_gamma + ln_p0
        mid = float(g_jet.v) + float(x @ ln_p0)
        d1 = float(g_jet.d1) + float(x @ ln_p1)
        d2 = float(g_jet.d2) + float(x @ ln_p2)
        z_liq = P / (R * T) * float(x @ [_volume(c, T) for c in components])
        fugacity = np.exp(here) / P if thermo.fugacity_switch == 1 else np.zeros(len(x))
        HR, GR = -R * T**2 * d1, R * T * (mid - np.log(P))
        props = {"HR": HR, "SR": (HR - GR) / T, "GR": GR, "VR": R * T * (z_liq - 1.0) / P,
                 "Cp_R": -R * (2.0 * T * d1 + T**2 * d2),
                 "Cv_R": float("nan"), "dP_dT": float("nan"), "dP_dv": float("nan")}
        return z_liq, 1.0, fugacity, props["HR"], props

    def ln_f(temperature):
        """``ln(gamma P_sat)``."""
        if len(components) == 1:
            return _ln_psat(components, temperature)
        gamma = thermo.activity_model(temperature, x, components, mixture.bip)[1]
        return np.log(gamma) + _ln_psat(components, temperature)

    here = ln_f(T)            # for the vapour too, so that the range of the model is the same
    z_liq = P / (R * T) * float(x @ [_volume(c, T) for c in components])
    fugacity = np.zeros(len(x))
    if thermo.fugacity_switch == 1:
        fugacity = np.exp(here) / P if liquid else np.ones(len(x))
    if thermo.residual_switch != 1:
        props = dict.fromkeys(PROPERTIES, float("nan"))
    else:
        props = dict.fromkeys(PROPERTIES, 0.0) | {"dP_dT": P / T, "dP_dv": -P**2 / (R * T)}
    return z_liq, 1.0, fugacity, props["HR"], props
