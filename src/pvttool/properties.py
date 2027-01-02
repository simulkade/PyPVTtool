"""Total properties of a phase: density, enthalpy, entropy, heat capacities, speed of sound."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from pvttool._constants import R
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import Phase, ThermoModel
from pvttool.volume import saturated_liquid_volume

#: The reference state of the ideal gas: 298.15 K and 1 bar.
T_REF, P_REF = 298.15, 1e5

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(20)


@dataclass
class PhaseProperties:
    """The properties of a phase, in SI units and per mole.

    Attributes
    ----------
    Z : float
        Compressibility factor.
    molar_volume : float
        [m³/mol]
    molar_mass : float
        [kg/mol]
    density : float
        [kg/m³]
    H, S, G, U : float
        Enthalpy [J/mol], entropy [J/(mol K)], Gibbs energy and internal energy [J/mol].
    Cp, Cv : float
        Heat capacities [J/(mol K)].
    speed_of_sound : float
        [m/s]; NaN where the phase is mechanically unstable.
    joule_thomson : float
        Joule-Thomson coefficient, dT/dP at constant H [K/Pa].
    thermal_expansion : float
        Isobaric expansivity, (dv/dT)/v at constant P [1/K].
    compressibility : float
        Isothermal compressibility, -(dv/dP)/v at constant T [1/Pa].
    """

    Z: float
    molar_volume: float
    molar_mass: float
    density: float
    H: float
    S: float
    G: float
    U: float
    Cp: float
    Cv: float
    speed_of_sound: float
    joule_thomson: float
    thermal_expansion: float
    compressibility: float


def _ideal_gas(components, x, T: float) -> tuple[float, float, float]:
    """``Cp`` of the ideal-gas mixture at ``T``, and its integrals over ``dT`` and ``dT/T`` from ``T_REF``."""
    nodes = T_REF + 0.5 * (T - T_REF) * (_NODES + 1.0)
    weights = 0.5 * (T - T_REF) * _WEIGHTS
    active = [(c, xi) for c, xi in zip(components, x) if xi > 0]
    cp = sum(xi * np.array([c.cp_ig(t) for t in nodes]) for c, xi in active)
    return sum(xi * c.cp_ig(T) for c, xi in active), float(weights @ cp), float(weights @ (cp / nodes))


def phase_properties(
    mixture: Mixture,
    thermo: ThermoModel,
    phase: Phase | None = None,
    volume_shift: np.ndarray | None = None,
    formation: bool = False,
) -> PhaseProperties:
    """Density, enthalpy, entropy, heat capacities and derived properties of one phase.

    The ideal gas is that of ``Component.cp_ig``; the rest comes from the residual properties of ``thermo``'s
    equation of state.  The mixture is taken as a single phase: after a flash, call this once for each phase.
    Where the equation of state has one root, both phases give the same.

    Parameters
    ----------
    mixture : Mixture
        The phase's temperature, pressure and composition.
    thermo : ThermoModel
        The model; its switches are ignored.
    phase : {"liquid", "vapor"}, optional
        Phase to evaluate (default: ``thermo.phase``).
    volume_shift : array_like, shape (n,), optional
        A volume [m³/mol] for each component to subtract from the equation of state's (Péneloux et al. 1982),
        such as :func:`volume_shift` gives.  It improves the density of liquids, and leaves phase
        equilibria as they are.
    formation : bool
        By default H and S of each component are zero in the ideal gas at 298.15 K and 1 bar.  If True, they are its
        enthalpy of formation and standard entropy there (``Component.dhf_ig`` and ``ds_ig``), so that differences include
        reactions.

    Returns
    -------
    PhaseProperties
        NaN for what the components' data or the model do not give: a component made by
        ``Component.from_critical`` has no ``cp_ig``, and :func:`~pvttool.gamma_phi` no compressibility of the
        liquid.
    """
    T, P = float(mixture.temperature), float(mixture.pressure)
    x = np.asarray(mixture.mole_fraction, dtype=float)
    components = mixture.components
    th = dataclasses.replace(
        thermo,
        phase=phase if phase is not None else thermo.phase,
        compute_fugacity=False,
        compute_residuals=True,
    )
    res = th.eos(mixture, th)

    # The shift c changes v to v - c at the same P, so H and G change by -c P, and S and Cp do not
    if volume_shift is not None:
        _check_volume_shift_eos(thermo.eos)
    c = 0.0 if volume_shift is None else float(x @ np.asarray(volume_shift, dtype=float))
    v = res.Z * R * T / P - c

    cp_ig, dh, ds = _ideal_gas(components, x, T)
    positive = x > 0
    mixing = -R * float(x[positive] @ np.log(x[positive]))
    H = dh + res.HR - c * P
    S = ds - R * np.log(P / P_REF) + mixing + res.SR
    if formation:
        H += sum(xi * k.dhf_ig for xi, k in zip(x, components) if xi > 0)
        S += sum(xi * k.ds_ig for xi, k in zip(x, components) if xi > 0)
    Cp, Cv = cp_ig + res.Cp_R, cp_ig - R + res.Cv_R

    molar_mass = float(x @ [k.MW for k in components])
    dv_dT = -res.dP_dT / res.dP_dv
    w2 = -v**2 * res.dP_dv * Cp / Cv / molar_mass
    return PhaseProperties(
        Z=P * v / (R * T), molar_volume=v, molar_mass=molar_mass, density=molar_mass / v,
        H=H, S=S, G=H - T * S, U=H - P * v, Cp=Cp, Cv=Cv,
        speed_of_sound=float(np.sqrt(w2)) if w2 > 0 else float("nan"),
        joule_thomson=(T * dv_dT - v) / Cp, thermal_expansion=dv_dT / v,
        compressibility=-1.0 / (v * res.dP_dv))


def _check_volume_shift_eos(eos) -> None:
    """Reject EOS functions that already translate volumes or are non-cubic."""
    from pvttool.eos.gamma_phi import gamma_phi

    if eos is gamma_phi:
        raise ValueError("volume_shift does not apply to gamma_phi (it already uses Yamada-Gunn liquid volumes)")
    mod = getattr(eos, "__module__", "")
    if mod == "pvttool.eos.vtpr":
        raise ValueError("volume_shift does not apply to VTPR (it already applies built-in volume translation)")
    if mod == "pvttool.eos.cpa":
        raise ValueError("volume_shift does not apply to CPA (it is already fitted to liquid volumes)")
    if mod.startswith("pvttool.eos.pcsaft"):
        raise ValueError("volume_shift does not apply to PC-SAFT / GC-PC-SAFT (non-cubic EOS fitted to liquid densities)")
    if mod.startswith("pvttool.eos.saft_gamma_mie"):
        raise ValueError("volume_shift does not apply to SAFT-gamma-Mie (non-cubic EOS fitted to liquid densities)")


def volume_shift(components: list, thermo: ThermoModel) -> np.ndarray:
    """Each component's volume shift [m³/mol] for :func:`phase_properties`: the equation of state's volume of the
    saturated liquid at 0.7 Tc less that of Yamada and Gunn (:func:`~pvttool.saturated_liquid_volume`, from
    ``Component.Vc``).

    It is a constant, so it does not help near the critical point.

    Raises
    ------
    ValueError
        If ``thermo.eos`` is :func:`~pvttool.gamma_phi`, VTPR, CPA, PC-SAFT, or GC-PC-SAFT,
        or any component lacks a positive finite ``Vc``.
    """
    from pvttool.eos.properties import eos_vapor_pressure

    _check_volume_shift_eos(thermo.eos)

    out = []
    for c in components:
        if not (np.isfinite(c.Vc) and c.Vc > 0.0):
            raise ValueError(f"volume_shift: component {c.name!r} needs a positive finite critical volume Vc")
        T = 0.7 * c.Tc
        P = eos_vapor_pressure(c, T, thermo)
        th = dataclasses.replace(thermo, phase="liquid", compute_fugacity=False, compute_residuals=False)
        v = th.eos(Mixture([c], T, P), th).z_liq * R * T / P
        out.append(v - float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc)))
    return np.array(out)
