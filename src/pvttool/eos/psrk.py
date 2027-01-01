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

from pvttool._jet import Jet2
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import SRK, critical_constants, evaluate


#: PSRK's MHV1 constant.
Q1_PSRK = -0.64663
_PSRK = dataclasses.replace(SRK, mhv1=(Q1_PSRK, 0.0))
_DATA = Path(__file__).parent.parent / "data" / "psrk_mathias_copeman.json"

#: Components of the database that do not get the table's constants automatically. With them, PSRK's vapour
#: pressure at 0.6 Tc (or where the database's correlation starts, if higher) is more than 20 % off the
#: database's, and further off than with Soave's alpha function. tests/test_database.py recomputes the list.
POOR_MATHIAS_COPEMAN = frozenset({
    "79-10-7",  # acrylic acid, +193 %
    "79-24-3",  # nitroethane, -80 %
    "108-24-7",  # acetic anhydride, -78 %
    "80-62-6",  # methyl methacrylate, -61 %
    "108-05-4",  # vinyl acetate, -53 %
    "79-41-4",  # methacrylic acid, -40 %
    "107-92-6",  # n-butyric acid, +37 %
    "107-15-3",  # ethylenediamine, -34 %
    "1678-92-8",  # propylcyclohexane, +30 %
    "98-06-6",  # tert-butylbenzene, +28 %
    "3877-15-4",  # methyl propyl sulfide, -27 %
    "123-38-6",  # propanal, -24 %
    "68-12-2",  # N,N-dimethylformamide, -24 %
    "111-71-7",  # heptanal, -23 %
    "590-19-2",  # 1,2-butadiene, -22 %
    "98-01-1",  # 2-furaldehyde, -22 %
    "66-25-1",  # hexanal, -21 %
    "123-19-3",  # 4-heptanone, -21 %
})


@functools.lru_cache(maxsize=1)
def _mc_table() -> dict:
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


def mathias_copeman(cas: str) -> tuple[float, float, float] | None:
    """The PSRK Mathias-Copeman constants ``(c1, c2, c3)`` of the component
    with CAS number ``cas`` (ChemSep's table), or None.

    This is the table as it is. The constants in :data:`POOR_MATHIAS_COPEMAN`
    are in it too, but a component of the database does not get them."""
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


def _mathias_copeman_alpha(Tc: np.ndarray, C: np.ndarray):
    """The Mathias-Copeman alpha function with constants ``C`` (n, 3).

    Below the critical temperature ``sqrt(alpha) = 1 + c1 s + c2 s^2 + c3 s^3``
    with ``s = 1 - sqrt(T / Tc)``; above it, ``1 + c1 s``.
    """
    c1, c2, c3 = C[:, 0], C[:, 1], C[:, 2]

    def alpha(T):
        s = 1.0 - np.sqrt(T / Tc)
        higher = np.where(T < Tc, (c2 + c3 * s) * s**2, 0.0)
        return (1.0 + c1 * s + higher) ** 2

    def alpha_dT(T: float) -> Jet2:
        sub = T < Tc
        r = np.sqrt(T / Tc)
        s = 1.0 - r
        s1 = -r / (2.0 * T)
        s2 = r / (4.0 * T * T)
        u = 1.0 + c1 * s + np.where(sub, (c2 + c3 * s) * s**2, 0.0)
        us = c1 + np.where(sub, (2.0 * c2 + 3.0 * c3 * s) * s, 0.0)
        uss = np.where(sub, 2.0 * c2 + 6.0 * c3 * s, 0.0)
        u1 = us * s1
        u2 = uss * s1**2 + us * s2
        return Jet2(u * u, 2.0 * u * u1, 2.0 * (u1 * u1 + u * u2))

    alpha._dT = alpha_dT
    return alpha


def psrkeos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """The PSRK equation of state.

    It takes ``thermo``'s ``phase`` and its two switches; its mixing rule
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
        Residual molar enthalpy [J/mol].
    props : dict
        Residual properties ``HR, SR, GR, VR, Cp_R, Cv_R``.
    """
    from pvttool.activity.unifac import unifac_psrk

    th = dataclasses.replace(
        thermo, mixing_rule=3,
        activity_model=unifac_psrk if len(mixture.components) > 1 else _ideal)
    Tc, _, _ = critical_constants(mixture)
    alpha = _mathias_copeman_alpha(Tc, _mc_constants(mixture.components))
    return evaluate(mixture, th, _PSRK, alpha)


def _ideal(T, x, components, bip=None):
    """The gE model of a single component: none."""
    return 0.0, np.ones(len(x))


def _ideal_dT(T, x, components, bip=None):
    return Jet2(0.0, 0.0, 0.0), np.ones(len(x))


_ideal._dT = _ideal_dT


def _phis(mixture: Mixture, thermo: ThermoModel) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Liquid and vapour fugacity coefficients and roots at the mixture's state."""
    tl = dataclasses.replace(thermo, phase=1, fugacity_switch=1, residual_switch=0)
    tv = dataclasses.replace(thermo, phase=2, fugacity_switch=1, residual_switch=0)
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
    equal, by Newton's method on ``ln P`` (the slope of ``ln(phi_L / phi_V)`` is
    ``Z_L - Z_V``).

    Raises
    ------
    ValueError
        If ``T`` is not positive or not below the critical temperature, or the
        iteration does not converge.
    """
    if T <= 0:
        raise ValueError(f"{component.name}: T = {T} K is not positive")
    if thermo is not None and hasattr(thermo.eos, "_pure_vapor_pressure"):
        return float(thermo.eos._pure_vapor_pressure(component, T, tol=tol, max_iter=max_iter))
    if T >= component.Tc:
        raise ValueError(f"{component.name}: T = {T} K is not below Tc = {component.Tc} K")
    thermo = thermo or ThermoModel(eos=psrkeos)
    Tr = T / component.Tc
    P = component.Pc * 10.0 ** (7.0 / 3.0 * (1.0 + component.acentric_factor) * (1.0 - 1.0 / Tr))
    mix = Mixture(components=[component], temperature=T, pressure=P)
    v_c = None
    low, high = 0.0, math.inf
    for _ in range(max_iter):
        mix.pressure = P
        phi_l, phi_v, zl, zv = _phis(mix, thermo)
        if abs(zv - zl) < 1e-9:
            # One root: double or halve P until the two-phase region is bracketed, then bisect.
            if v_c is None:
                # The equation's critical volume (times P / R T), which tells a liquid from a vapour below Tc
                at_tc = dataclasses.replace(mix, temperature=component.Tc, pressure=component.Pc)
                v_c = (thermo.eos(at_tc, dataclasses.replace(thermo, residual_switch=0))[0]
                       * component.Tc / component.Pc)
            if zl * T / P < v_c:
                high = P
            else:
                low = P
            P = 0.5 * high if low == 0 else 2.0 * low if math.isinf(high) else math.sqrt(low * high)
            continue
        ratio = float(phi_l[0] / phi_v[0])
        P *= ratio ** (1.0 / (zv - zl))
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
    mix = Mixture([solute, *solvent], T, P, np.concatenate([[0.0], xs / xs.sum()]))
    tl = dataclasses.replace(thermo, phase=1, fugacity_switch=1, residual_switch=0)
    _, _, phi, _, _ = tl.eos(mix, tl)
    return float(phi[0])
