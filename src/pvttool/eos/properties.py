"""EOS-generic pure-component and infinite-dilution property helpers."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos.psrk import psrkeos
from pvttool.eos.result import EOSResult

__all__ = ["eos_vapor_pressure", "fugacity_coefficient_infinite_dilution"]


def _phis(mixture: Mixture, thermo: ThermoModel) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Liquid and vapour fugacity coefficients and roots at the mixture's state."""
    tl = dataclasses.replace(thermo, phase="liquid", compute_fugacity=True, compute_residuals=False)
    tv = dataclasses.replace(thermo, phase="vapor", compute_fugacity=True, compute_residuals=False)
    rl = tl.eos(mixture, tl)
    rv = tv.eos(mixture, tv)
    return rl.fugacity, rv.fugacity, rl.z_liq, rl.z_vap


def _liquid_result(mixture: Mixture, thermo: ThermoModel, *, compute_residuals: bool = False) -> EOSResult:
    """The equation of state's result for a liquid.

    With ``phase="liquid"`` an equation of state takes its smallest root, which is the vapour's where
    there is no other.

    Raises
    ------
    ValueError
        If the only root is a vapour's.
    """
    tl = dataclasses.replace(thermo, phase="liquid", compute_fugacity=True, compute_residuals=compute_residuals)
    res = tl.eos(mixture, tl)
    if abs(res.z_vap - res.z_liq) < 1e-9 and not _single_root_is_liquid(mixture, thermo, res.z_liq):
        names = ", ".join(str(getattr(c, "name", c))
                          for c, x in zip(mixture.components, mixture.mole_fraction) if x > 0.0)
        raise ValueError(
            f"the equation of state has no liquid of {names} at T = {mixture.temperature:.6g} K and "
            f"P = {mixture.pressure:.6g} Pa, only a vapour (Z = {res.z_liq:.4g}); use a higher pressure"
        )
    return res


def _single_root_is_liquid(mixture: Mixture, thermo: ThermoModel, Z: float) -> bool:
    from pvttool.flash._fluid import Fluid

    fluid = Fluid(mixture, thermo)
    if not np.all(np.isfinite(fluid.Tc / fluid.Pc)):
        return True  # no critical constants to tell by
    return bool(fluid.is_liquid(fluid.z, Z, fluid.T, fluid.P))


def _pure_liquid_result(component, T: float, P: float, thermo: ThermoModel) -> tuple[EOSResult, float]:
    """The result, with residual properties, for a pure liquid at ``P``, or at its vapour pressure where
    that is higher, and the pressure used.

    The two pressures differ for a volatile solute, whose reference state, the pure liquid, does not
    exist at ``P``.  Compare fugacities then, ``phi P``, not fugacity coefficients.
    """
    mix = Mixture([component], T, P, np.array([1.0]))
    phi_l, phi_v, z_l, z_v = _phis(mix, thermo)
    if abs(z_v - z_l) < 1e-9:
        stable = _single_root_is_liquid(mix, thermo, z_l)
    else:
        stable = phi_l[0] <= phi_v[0]
    if not stable:
        P = max(P, eos_vapor_pressure(component, T, thermo))
        mix.pressure = P
    return _liquid_result(mix, thermo, compute_residuals=True), P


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
                v_c = (thermo.eos(at_tc, dataclasses.replace(thermo, compute_residuals=False)).z_liq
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
    It is not checked that the solvent is a liquid: where the equation has only a vapour or a
    supercritical fluid at ``T`` and ``P``, the value is for that.
    """
    thermo = thermo or ThermoModel(eos=psrkeos)
    xs = np.asarray(x_solvent, dtype=float)
    mix = Mixture([solute, *solvent], T, P, np.concatenate([[0.0], xs / xs.sum()]))
    tl = dataclasses.replace(thermo, phase="liquid", compute_fugacity=True, compute_residuals=False)
    return float(tl.eos(mix, tl).fugacity[0])
