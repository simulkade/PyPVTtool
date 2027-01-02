"""Partition coefficients, Henry's constants, transfer enthalpies, batch screening, and
concentration conversions.

A solute's fugacity in a liquid is ``x gamma_inf P_L`` (activity models) or ``x phi_inf P``
(equations of state), with ``x = c v`` at infinite dilution: ``c`` is its concentration
[mol/m³], ``v`` the liquid's molar volume [m³/mol], and ``P_L`` the vapour pressure of the pure
(subcooled) liquid solute [Pa].  Two phases in equilibrium have the same fugacity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from pvttool._constants import R
from pvttool.activity.lle import _ln_fugacity_ratio, solid_solubility
from pvttool.activity.solubility import binary_solubility
from pvttool.activity.unifac import (
    UnifacError,
    UnifacParameters,
    _ln_gamma,
    _ln_gamma_dT,
    _setup,
    component_groups,
    unifac_gammas,
)
from pvttool.classes.bip import BIP
from pvttool.classes.component import Component
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos.properties import _liquid_result, _pure_liquid_result
from pvttool.volume import liquid_molar_volume


@dataclass(frozen=True, eq=False)
class PartitionResult:
    """Result of :func:`liquid_liquid_partition` or :func:`octanol_water_partition`.

    Attributes
    ----------
    K : float
        Concentration-basis partition coefficient ``c_a / c_b`` [-] (e.g. ``K_ow``).
    log10_K : float
        ``log10(K)`` [-].
    x_a, x_b : np.ndarray, shape (2,)
        Equilibrium solvent mole fractions ``[x_solvent_a, x_solvent_b]`` in phases a and b.
    v_a, v_b : float
        Molar volumes [m³/mol] of phases a and b.
    dH_transfer : float or None
        Infinite-dilution transfer enthalpy ``b -> a`` [J/mol] if ``compute_enthalpy=True``.
    """

    K: float
    log10_K: float
    x_a: np.ndarray
    x_b: np.ndarray
    v_a: float
    v_b: float
    dH_transfer: float | None = None


def partition_coefficient(gamma_a, v_a, gamma_b, v_b):
    """Partition coefficient of a solute between two liquids, ``c_a / c_b`` [-].

    K_ow has octanol as ``a`` and water as ``b``.  Its temperature dependence is
    ``d ln K / d(1/T) = -(h_a - h_b) / R``, with the partial molar excess enthalpies ``h``
    (:func:`~pvttool.excess_enthalpy_infinite`) and constant volumes.

    Parameters
    ----------
    gamma_a, gamma_b : float or array_like
        The solute's activity coefficients at infinite dilution in each liquid [-].
    v_a, v_b : float or array_like
        The liquids' molar volumes [m³/mol], per mole of mixture for a mixed solvent.
    """
    return (np.asarray(gamma_b) * v_b) / (np.asarray(gamma_a) * v_a)


def air_water_partition(T, gamma_water, v_water, p_liquid):
    """Partition coefficient of a solute between air and water, ``c_air / c_water`` [-], with
    the air an ideal gas.

    Multiplied by ``R T`` it is Henry's constant [Pa m³/mol].  For another liquid, give that
    liquid's values: ``K_oa = 1 / air_water_partition(T, gamma_octanol, v_octanol, p_liquid)``.

    Parameters
    ----------
    T : float or array_like
        Temperature [K].
    gamma_water : float or array_like
        The solute's activity coefficient at infinite dilution in the water [-].
    v_water : float or array_like
        The water's molar volume [m³/mol].
    p_liquid : float or array_like
        Vapour pressure of the solute as a pure liquid [Pa].  For a solid this is the subcooled
        liquid's: the solid's divided by its fugacity ratio
        (:func:`~pvttool.solid_fugacity_ratio` gives ln of it).
    """
    return np.asarray(gamma_water) * v_water * p_liquid / (R * np.asarray(T))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_thermo_model(model) -> bool:
    return isinstance(model, ThermoModel)


def _is_gamma_phi(model) -> bool:
    from pvttool.eos.gamma_phi import gamma_phi

    return isinstance(model, ThermoModel) and model.eos is gamma_phi


#: The matrices of a :class:`BIP`.
_BIP_MATRICES = (
    "eos_cons",
    "eos_tdep",
    "nrtl_cons",
    "nrtl_tdep",
    "nrtl_tdep2",
    "nrtl_tdepm1",
    "nrtl_tdeplog",
    "nrtl_alfa",
    "wilson_cons",
    "wilson_tdep",
    "uniquac_cons",
    "uniquac_tdep",
)


def _slice_bip(bip: BIP | None, indices: Sequence[int]) -> BIP | None:
    """Extract a sub-:class:`BIP` for the given component indices."""
    if bip is None:
        return None
    idx_list = list(indices)
    if len(idx_list) == bip.n and idx_list == list(range(bip.n)):
        return bip
    idx = np.asarray(idx_list, dtype=int)
    out = BIP(len(idx_list))
    ix = np.ix_(idx, idx)
    for field_name in _BIP_MATRICES:
        setattr(out, field_name, np.array(getattr(bip, field_name)[ix], dtype=float, copy=True))
    out.uniquac_r = np.array(bip.uniquac_r[idx], dtype=float, copy=True)
    out.uniquac_q = np.array(bip.uniquac_q[idx], dtype=float, copy=True)
    return out


def _common_solvent_bip(bips: Sequence[BIP | None]) -> BIP | None:
    """The solvents' part of the :class:`BIP` of every solute, ``[solute, solvent_a, solvent_b]``."""
    if all(b is None for b in bips):
        return None
    blocks = [BIP(2) if b is None else _slice_bip(b, (1, 2)) for b in bips]
    fields = (*_BIP_MATRICES, "uniquac_r", "uniquac_q")
    for other in blocks[1:]:
        if not all(np.array_equal(getattr(blocks[0], f), getattr(other, f)) for f in fields):
            raise ValueError(
                "partition_many: the solutes' bip differ in the parameters between the two solvents; "
                "make them the same or give bip_solvents"
            )
    return blocks[0]


def _normalize_solvents(solvent, x_solvent, caller: str) -> tuple[list, np.ndarray]:
    """Normalize a single solvent or sequence of solvents and its mole fractions."""
    if isinstance(solvent, (Mapping, Component)) or not isinstance(solvent, Sequence):
        solv_list = [solvent]
    else:
        solv_list = list(solvent)
    if not solv_list:
        raise ValueError(f"{caller}: at least one solvent is required")
    if x_solvent is None:
        if len(solv_list) != 1:
            raise ValueError(f"{caller}: give x_solvent for a mixed solvent")
        return solv_list, np.array([1.0], dtype=float)
    xs = np.asarray(x_solvent, dtype=float)
    if xs.ndim != 1 or len(xs) != len(solv_list):
        raise ValueError(f"{caller}: x_solvent must match the number of solvents")
    if not np.all(np.isfinite(xs) & (xs >= 0.0)) or float(xs.sum()) <= 0.0:
        raise ValueError(f"{caller}: x_solvent must be non-negative and have positive sum")
    return solv_list, xs / float(xs.sum())


def _normalize_phases(solvent_a, solvent_b, x_a, x_b, caller: str) -> tuple[list, np.ndarray, np.ndarray]:
    """The two solvents, and their normalized mole fractions in phases a and b."""
    solvents = [solvent_a, solvent_b]
    _, xa = _normalize_solvents(solvents, x_a, f"{caller}, phase a")
    _, xb = _normalize_solvents(solvents, x_b, f"{caller}, phase b")
    return solvents, xa, xb


def _volume_variant(model) -> str | UnifacParameters:
    if isinstance(model, UnifacParameters):
        return model if model.form == "original" else "UNIFAC"
    if isinstance(model, str):
        from pvttool.activity.unifac import unifac_parameters

        p = unifac_parameters(model)
        return model if p.form == "original" else "UNIFAC"
    var = getattr(model, "variant", None)
    if var is not None:
        from pvttool.activity.unifac import unifac_parameters

        p = unifac_parameters(var)
        return var if p.form == "original" else "UNIFAC"
    return "UNIFAC"


def _mixture_liquid_volume(
    solvents: Sequence,
    x_s: np.ndarray,
    T: float,
    model,
    volume_method: str,
) -> float:
    """Ideal-mixing molar volume [m³/mol] of a liquid solvent mixture."""
    var = _volume_variant(model)
    total = 0.0
    for s_i, xi in zip(solvents, x_s):
        if xi == 0.0:
            continue
        vi = liquid_molar_volume(s_i, T, method=volume_method, variant=var)
        if not (math.isfinite(vi) and vi > 0.0):
            raise ValueError(
                f"cannot compute liquid molar volume for {getattr(s_i, 'name', s_i)!r} at T={T!r} K"
            )
        total += float(xi) * vi
    return total


def _eval_ln_gamma(T: float, x: np.ndarray, components: list, model, bip) -> np.ndarray:
    if callable(model):
        return np.log(np.asarray(model(T, x, components, bip)[1], dtype=float))
    s = _setup(component_groups(components, model), model)
    return _ln_gamma(s, float(T), x)


def _ln_gamma_and_dT(
    T: float,
    x: np.ndarray,
    components: list,
    model,
    bip,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ln_gamma, d ln_gamma / dT)`` for all components."""
    T_f = float(T)
    x_arr = np.asarray(x, dtype=float)
    if callable(model):
        hook = getattr(model, "_ln_gamma_dT", None)
        if hook is not None:
            ln0, ln1, _ = hook(T_f, x_arr, components, bip)
            return np.asarray(ln0, dtype=float), np.asarray(ln1, dtype=float)
        # Central-difference fallback for custom user activity models without _ln_gamma_dT.
        f0 = np.log(np.asarray(model(T_f, x_arr, components, bip)[1], dtype=float))
        h = min(1e-2, 1e-3 * T_f)
        fp = np.log(np.asarray(model(T_f + h, x_arr, components, bip)[1], dtype=float))
        fm = np.log(np.asarray(model(T_f - h, x_arr, components, bip)[1], dtype=float))
        return f0, (fp - fm) / (2.0 * h)
    s = _setup(component_groups(components, model), model)
    ln0, ln1, _ = _ln_gamma_dT(s, T_f, x_arr)
    return ln0, ln1


def _eos_ln_phi(T: float, P: float, x: np.ndarray, components: list, thermo: ThermoModel, bip) -> np.ndarray:
    mix = Mixture(components, float(T), float(P), np.asarray(x, dtype=float), bip=bip)
    return np.log(np.asarray(_liquid_result(mix, thermo).fugacity, dtype=float))


def _eos_ln_phi_and_dT(
    T: float,
    P: float,
    x: np.ndarray,
    components: list,
    thermo: ThermoModel,
    bip,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ln_phi, d ln_phi / dT)`` at fixed ``(P, x)`` for a liquid phase."""
    T_f = float(T)
    P_f = float(P)
    x_arr = np.asarray(x, dtype=float)
    if _is_gamma_phi(thermo):
        from pvttool.eos.gamma_phi import _ln_psat_dT

        lp0, lp1, _ = _ln_psat_dT(components, T_f)
        if len(components) == 1:
            return lp0 - math.log(P_f), lp1
        lg0, lg1 = _ln_gamma_and_dT(T_f, x_arr, components, thermo.activity_model, bip)
        return lg0 + lp0 - math.log(P_f), lg1 + lp1

    f0 = _eos_ln_phi(T_f, P_f, x_arr, components, thermo, bip)
    h = min(1e-3 * T_f, 0.25 * T_f)
    for step in (h, h * 0.1, h * 0.01):
        try:
            fp2 = _eos_ln_phi(T_f + 2.0 * step, P_f, x_arr, components, thermo, bip)
            fp1 = _eos_ln_phi(T_f + step, P_f, x_arr, components, thermo, bip)
            fm1 = _eos_ln_phi(T_f - step, P_f, x_arr, components, thermo, bip)
            fm2 = _eos_ln_phi(T_f - 2.0 * step, P_f, x_arr, components, thermo, bip)
            d1 = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * step)
            if np.all(np.isfinite(d1)):
                return f0, d1
        except ValueError:
            pass
    for step in (h, h * 0.1, h * 0.01):
        try:
            fp1 = _eos_ln_phi(T_f + step, P_f, x_arr, components, thermo, bip)
            fm1 = _eos_ln_phi(T_f - step, P_f, x_arr, components, thermo, bip)
            d1 = (fp1 - fm1) / (2.0 * step)
            if np.all(np.isfinite(d1)):
                return f0, d1
        except ValueError:
            pass
    step = h * 0.1
    fm1 = _eos_ln_phi(T_f - step, P_f, x_arr, components, thermo, bip)
    fm2 = _eos_ln_phi(T_f - 2.0 * step, P_f, x_arr, components, thermo, bip)
    return f0, (3.0 * f0 - 4.0 * fm1 + fm2) / (2.0 * step)


def _solve_solvent_lle(
    solvent_a,
    solvent_b,
    T: float,
    model,
    P: float,
    bip_solv: BIP | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve mutual solubility between ``solvent_a`` and ``solvent_b``.

    Returns ``(x_a, x_b)`` ordered so that ``x_a[0] > x_b[0]`` (phase a is rich in ``solvent_a``).
    """
    if _is_thermo_model(model) and not _is_gamma_phi(model):
        from pvttool.flash.lle import lle_flash

        tl = dataclasses.replace(model, phase="liquid", compute_fugacity=True, compute_residuals=False)
        comps = [solvent_a, solvent_b]
        found = None
        for z0 in ([0.5, 0.5], [0.2, 0.8], [0.8, 0.2]):
            mix = Mixture(comps, float(T), float(P), np.array(z0, dtype=float), bip=bip_solv)
            res = lle_flash(mix, tl)
            if res.split:
                found = (res.x1, res.x2)
                break
        if found is None:
            raise ValueError(
                f"liquid_liquid_partition: {getattr(solvent_a, 'name', solvent_a)!r} and "
                f"{getattr(solvent_b, 'name', solvent_b)!r} did not split into two liquid phases "
                f"at T={T:.5g} K, P={P:.5g} Pa"
            )
        p1, p2 = found
        if p1[0] >= p2[0]:
            return np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
        return np.asarray(p2, dtype=float), np.asarray(p1, dtype=float)

    act_model = model.activity_model if _is_gamma_phi(model) else model
    r = binary_solubility(float(T), solvent_a, solvent_b, act_model, bip=bip_solv)
    if r.state != "lle":
        raise ValueError(
            f"liquid_liquid_partition: solvents are not in two-liquid equilibrium "
            f"(state={r.state!r}) at T={T:.5g} K"
        )
    x_a = np.array([r.x1_rich, 1.0 - r.x1_rich], dtype=float)
    x_b = np.array([r.x1, 1.0 - r.x1], dtype=float)
    return x_a, x_b


def _phase_volume(
    solvents: list,
    x_s: np.ndarray,
    T: float,
    model,
    P: float,
    bip_solv: BIP | None,
    volume_method: str,
) -> float:
    """Molar volume [m³/mol] of a liquid solvent phase."""
    if _is_thermo_model(model) and not _is_gamma_phi(model):
        res = _liquid_result(Mixture(solvents, float(T), float(P), x_s, bip=bip_solv), model)
        return float(res.z_liq) * R * float(T) / float(P)
    act_model = model.activity_model if _is_gamma_phi(model) else model
    return _mixture_liquid_volume(solvents, x_s, float(T), act_model, volume_method)


def _phase_ln_coeff_and_dT(
    solute,
    solvents: list,
    x_s: np.ndarray,
    T: float,
    model,
    P: float,
    bip: BIP | None,
) -> tuple[float, float]:
    """Return ``(ln_coeff_inf, d ln_coeff_inf / dT)`` for solute in a solvent phase."""
    x_full = np.concatenate([[0.0], x_s])
    comps = [solute, *solvents]
    if _is_thermo_model(model):
        ln0, ln1 = _eos_ln_phi_and_dT(T, P, x_full, comps, model, bip)
        return float(ln0[0]), float(ln1[0])
    ln0, ln1 = _ln_gamma_and_dT(T, x_full, comps, model, bip)
    return float(ln0[0]), float(ln1[0])


def _phase_ln_coeff_and_vol(
    solute,
    solvents: list,
    x_s: np.ndarray,
    T: float,
    model,
    P: float,
    bip: BIP | None,
    v_override: float | None,
    volume_method: str,
) -> tuple[float, float]:
    """Return ``(ln_coeff_inf, v_phase)`` for solute in a solvent phase."""
    x_full = np.concatenate([[0.0], x_s])
    comps = [solute, *solvents]
    if _is_thermo_model(model) and not _is_gamma_phi(model):
        res = _liquid_result(Mixture(comps, float(T), float(P), x_full, bip=bip), model)
        v = float(v_override) if v_override is not None else float(res.z_liq) * R * float(T) / float(P)
        return float(math.log(float(res.fugacity[0]))), v
    act_model = model.activity_model if _is_gamma_phi(model) else model
    ln_g = float(_eval_ln_gamma(float(T), x_full, comps, act_model, bip)[0])
    v = (
        float(v_override)
        if v_override is not None
        else _mixture_liquid_volume(solvents, x_s, float(T), act_model, volume_method)
    )
    return ln_g, v


def _resolve_mw(mw) -> np.ndarray:
    """Extract molar mass [kg/mol] from a Component, scalar, or array."""
    if isinstance(mw, Component):
        return np.asarray(mw.MW, dtype=float)
    return np.asarray(mw, dtype=float)


# ---------------------------------------------------------------------------
# Unified Henry's law, air-liquid and liquid-liquid partitioning
# ---------------------------------------------------------------------------

def henrys_constant(
    solute,
    solvent,
    x_solvent=None,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    p_liquid: float | None = None,
    v_liquid: float | None = None,
    bip: BIP | None = None,
    basis: str = "concentration",
    volume_method: str = "costald",
) -> float:
    """Infinite-dilution Henry's constant of ``solute`` in ``solvent``.

    Supports UNIFAC variant strings / :class:`~pvttool.UnifacParameters`, callable activity
    models, :func:`~pvttool.gamma_phi`, and any EOS :class:`~pvttool.ThermoModel` (for which
    ``H_x = phi_inf * P`` requires no separate vapor-pressure correlation, so supercritical
    gases such as CO₂ or CH₄ work directly).

    Parameters
    ----------
    solute : Component or mapping
        Solute component (or UNIFAC subgroup dict if ``p_liquid`` is provided).
    solvent : Component, mapping, or sequence thereof
        Pure solvent or sequence of co-solvents.
    x_solvent : sequence of float, optional
        Solvent mole fractions (normalized; required for a mixed solvent).
    T : float, optional
        Temperature [K] (default: ``298.15``).
    model : str, UnifacParameters, callable, or ThermoModel, optional
        Activity model or EOS ``ThermoModel`` (default: ``"UNIFAC"``).
    P : float, optional
        System pressure [Pa] for EOS models (default: ``101325.0``).  A ``ValueError`` is raised
        if the solvent is not a liquid at ``T`` and ``P``.
    p_liquid : float, optional
        Pure (subcooled) liquid vapor pressure [Pa] of ``solute`` (used for activity models
        and ``gamma_phi``; defaults to ``solute.vapor_pressure(T)``).
    v_liquid : float, optional
        Molar volume [m³/mol] of the liquid solvent (optional override for
        ``basis="concentration"``).
    bip : BIP, optional
        Binary interaction parameters for ``[solute, *solvent]``.
    basis : {"concentration", "mole_fraction"}, optional
        ``"concentration"`` returns ``H_c = c_air R T / c_liq`` [Pa·m³/mol] (default);
        ``"mole_fraction"`` returns ``H_x = y P / x`` [Pa].
    volume_method : {"costald", "yamada_gunn", "group"}, optional
        Pure liquid volume method for activity models when ``v_liquid`` is omitted.
    """
    if basis not in ("concentration", "mole_fraction"):
        raise ValueError(
            f"henrys_constant: unknown basis {basis!r}; expected 'concentration' or 'mole_fraction'"
        )
    T_f = float(T)
    P_f = float(P)
    solv_list, x_s = _normalize_solvents(solvent, x_solvent, "henrys_constant")
    x_full = np.concatenate([[0.0], x_s])
    comps = [solute, *solv_list]

    if _is_thermo_model(model) and not _is_gamma_phi(model):
        res = _liquid_result(Mixture(comps, T_f, P_f, x_full, bip=bip), model)
        h_x = float(res.fugacity[0]) * P_f
        if basis == "mole_fraction":
            return h_x
        v_l = float(v_liquid) if v_liquid is not None else float(res.z_liq) * R * T_f / P_f
        return h_x * v_l

    act_model = model.activity_model if _is_gamma_phi(model) else model
    if p_liquid is None:
        if not isinstance(solute, Component):
            raise ValueError("henrys_constant: provide p_liquid when solute is not a Component")
        tc = float(solute.Tc)
        if math.isfinite(tc) and T_f >= tc:
            raise ValueError(
                f"henrys_constant: {solute.name} is above its critical temperature ({tc:.5g} K) "
                f"at {T_f:.5g} K; provide p_liquid or use an EOS ThermoModel"
            )
        p_liq = float(solute.vapor_pressure(T_f))
        if not (math.isfinite(p_liq) and p_liq > 0.0):
            raise ValueError(
                f"henrys_constant: {solute.name} has no valid vapor pressure at {T_f:.5g} K"
            )
    else:
        p_liq = float(p_liquid)
        if not (math.isfinite(p_liq) and p_liq >= 0.0):
            raise ValueError(f"henrys_constant: invalid p_liquid={p_liq!r}")
    gamma_inf = math.exp(float(_eval_ln_gamma(T_f, x_full, comps, act_model, bip)[0]))

    h_x = gamma_inf * p_liq
    if basis == "mole_fraction":
        return h_x
    v_l = (
        float(v_liquid)
        if v_liquid is not None
        else _mixture_liquid_volume(solv_list, x_s, T_f, act_model, volume_method)
    )
    return h_x * v_l


def air_liquid_partition(
    solute,
    solvent,
    x_solvent=None,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    p_liquid: float | None = None,
    v_liquid: float | None = None,
    bip: BIP | None = None,
    volume_method: str = "costald",
) -> float:
    """Dimensionless air-liquid partition coefficient ``K_al = c_air / c_liquid = H_c / (R T)``."""
    h_c = henrys_constant(
        solute,
        solvent,
        x_solvent=x_solvent,
        T=T,
        model=model,
        P=P,
        p_liquid=p_liquid,
        v_liquid=v_liquid,
        bip=bip,
        basis="concentration",
        volume_method=volume_method,
    )
    return float(h_c / (R * float(T)))


def _resolve_ll_phases(
    solvent_a,
    solvent_b,
    T: float,
    model,
    P: float,
    x_a,
    x_b,
    v_a,
    v_b,
    bip_solvents: BIP | None,
    volume_method: str,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Resolve equilibrium phase compositions and molar volumes for a solvent pair.

    A composition that is not given comes from the solvents' mutual solubility.  Each volume is that of the
    final composition of its phase.
    """
    if x_a is None or x_b is None:
        x_a_s, x_b_s = _solve_solvent_lle(solvent_a, solvent_b, T, model, P, bip_solvents)
        x_a = x_a_s if x_a is None else x_a
        x_b = x_b_s if x_b is None else x_b
    solvents, xa, xb = _normalize_phases(solvent_a, solvent_b, x_a, x_b, "liquid_liquid_partition")
    if v_a is None:
        v_a = _phase_volume(solvents, xa, T, model, P, bip_solvents, volume_method)
    if v_b is None:
        v_b = _phase_volume(solvents, xb, T, model, P, bip_solvents, volume_method)
    return xa, xb, float(v_a), float(v_b)


def liquid_liquid_partition(
    solute,
    solvent_a,
    solvent_b,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    x_a=None,
    x_b=None,
    v_a: float | None = None,
    v_b: float | None = None,
    bip: BIP | None = None,
    bip_solvents: BIP | None = None,
    compute_enthalpy: bool = False,
    volume_method: str = "costald",
) -> PartitionResult:
    """Self-consistent liquid-liquid partition coefficient ``K = c_a / c_b``.

    If ``x_a`` or ``x_b`` is omitted, solves mutual solubility between ``solvent_a`` and
    ``solvent_b`` first (via :func:`binary_solubility` for activity models or
    :func:`~pvttool.lle_flash` for EOS models), ordering phase ``a`` as the phase richer
    in ``solvent_a``.
    """
    T_f = float(T)
    P_f = float(P)
    bsolv = bip_solvents if bip_solvents is not None else _slice_bip(bip, (1, 2))
    xa, xb, va, vb = _resolve_ll_phases(
        solvent_a, solvent_b, T_f, model, P_f, x_a, x_b, v_a, v_b, bsolv, volume_method
    )
    solvents = [solvent_a, solvent_b]
    ln_a, va = _phase_ln_coeff_and_vol(solute, solvents, xa, T_f, model, P_f, bip, va, volume_method)
    ln_b, vb = _phase_ln_coeff_and_vol(solute, solvents, xb, T_f, model, P_f, bip, vb, volume_method)
    K = float(math.exp(ln_b - ln_a) * (vb / va))
    log10_K = float(math.log10(K)) if K > 0.0 else float("-inf")
    dH = (
        transfer_enthalpy(solute, solvent_a, solvent_b, xa, xb, T_f, model, P=P_f, bip=bip)
        if compute_enthalpy
        else None
    )
    return PartitionResult(K=K, log10_K=log10_K, x_a=xa, x_b=xb, v_a=va, v_b=vb, dH_transfer=dH)


def octanol_water_partition(
    solute,
    T: float = 298.15,
    model="UNIFAC",
    *,
    wet: bool = True,
    P: float = 101325.0,
    x_octanol=None,
    x_water=None,
    v_octanol: float | None = None,
    v_water: float | None = None,
    bip: BIP | None = None,
    compute_enthalpy: bool = False,
    volume_method: str = "costald",
) -> PartitionResult:
    """Octanol-water partition coefficient ``K_ow = c_octanol / c_water``."""
    octanol = Component.from_database("1-Octanol")
    water = Component.from_database("Water")
    if not wet:
        if x_octanol is None:
            x_octanol = [1.0, 0.0]
        if x_water is None:
            x_water = [0.0, 1.0]
    return liquid_liquid_partition(
        solute,
        octanol,
        water,
        T=T,
        model=model,
        P=P,
        x_a=x_octanol,
        x_b=x_water,
        v_a=v_octanol,
        v_b=v_water,
        bip=bip,
        compute_enthalpy=compute_enthalpy,
        volume_method=volume_method,
    )


# ---------------------------------------------------------------------------
# Infinite-dilution transfer and solution enthalpies
# ---------------------------------------------------------------------------

def transfer_enthalpy(
    solute,
    solvent_a,
    solvent_b,
    x_a,
    x_b,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    bip: BIP | None = None,
) -> float:
    """Infinite-dilution transfer enthalpy ``b -> a`` [J/mol].

    ``dH_{b->a} = h_a - h_b = -R T^2 (d ln coeff_a / dT - d ln coeff_b / dT)``,
    so at constant molar volumes ``d ln K_{a/b} / d(1/T) = -dH_{b->a} / R``.
    For octanol (a) and water (b), this is ``dH_ow``.
    """
    T_f = float(T)
    solvents, xa, xb = _normalize_phases(solvent_a, solvent_b, x_a, x_b, "transfer_enthalpy")
    if _is_gamma_phi(model):
        model = model.activity_model  # the solute's vapour pressure cancels, and need not be known
    _, dln_a = _phase_ln_coeff_and_dT(solute, solvents, xa, T_f, model, P, bip)
    _, dln_b = _phase_ln_coeff_and_dT(solute, solvents, xb, T_f, model, P, bip)
    return float(-R * T_f * T_f * (dln_a - dln_b))


def air_liquid_transfer_enthalpy(
    solute,
    solvent,
    x_solvent=None,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    bip: BIP | None = None,
) -> float:
    """Infinite-dilution liquid-to-gas transfer enthalpy ``dH_{l->g}`` [J/mol].

    Equals ``+R T^2 d ln H_x / dT`` (for water this is ``dH_aw``; for octanol,
    ``dH_oa = -air_liquid_transfer_enthalpy(...)``, so ``dH_ow = dH_aw + dH_oa``).
    For activity models without ``gamma_phi``, uses ``solute``'s pure liquid vapor
    pressure derivative via exact extended Antoine (matching ``gamma_phi``).
    """
    T_f = float(T)
    solv_list, x_s = _normalize_solvents(solvent, x_solvent, "air_liquid_transfer_enthalpy")
    if _is_thermo_model(model):
        _, dln = _phase_ln_coeff_and_dT(solute, solv_list, x_s, T_f, model, P, bip)
        return float(R * T_f * T_f * dln)

    from pvttool.eos.gamma_phi import _ln_psat_dT

    if not isinstance(solute, Component):
        raise ValueError(
            "air_liquid_transfer_enthalpy: solute must be a Component for activity models "
            "(needed for d ln Psat / dT)"
        )
    _, dln_psat, _ = _ln_psat_dT([solute], T_f)
    _, dln_g = _phase_ln_coeff_and_dT(solute, solv_list, x_s, T_f, model, P, bip)
    return float(R * T_f * T_f * (float(dln_g) + float(dln_psat[0])))


def solution_enthalpy(
    solute,
    solvent,
    x_solvent=None,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    solid: bool = False,
    dCp: float | str = 0.0,
    bip: BIP | None = None,
) -> float:
    """Infinite-dilution enthalpy of solution [J/mol] of ``solute`` in ``solvent``.

    * ``solid=False``: pure liquid solute to infinite dilution (``h_inf^E``).
    * ``solid=True``: pure solid solute to infinite dilution
      (``dH_fus(T) + h_inf^E`` for ``T < Tm``, else ``h_inf^E``).

    With an equation of state the pure liquid solute is at ``P``, or at its vapour pressure if that
    is higher.
    """
    T_f = float(T)
    solv_list, x_s = _normalize_solvents(solvent, x_solvent, "solution_enthalpy")
    if _is_thermo_model(model) and not _is_gamma_phi(model):
        _, dln_inf = _phase_ln_coeff_and_dT(solute, solv_list, x_s, T_f, model, P, bip)
        pure, _ = _pure_liquid_result(solute, T_f, float(P), model)
        h_excess = float(-R * T_f * T_f * dln_inf - pure.HR)
    else:
        act_model = model.activity_model if _is_gamma_phi(model) else model
        _, dln_g = _phase_ln_coeff_and_dT(solute, solv_list, x_s, T_f, act_model, P, bip)
        h_excess = float(-R * T_f * T_f * dln_g)

    if not solid:
        return h_excess

    if not isinstance(solute, Component):
        raise ValueError("solution_enthalpy: solid=True requires a Component with Tm and dH_fus")
    Tm = float(solute.Tm)
    dH_fus = float(solute.dH_fus)
    if not (math.isfinite(Tm) and Tm > 0.0 and math.isfinite(dH_fus) and dH_fus >= 0.0):
        raise ValueError(
            f"solution_enthalpy: {solute.name!r} lacks valid Tm and dH_fus for solid=True"
        )
    if T_f >= Tm:
        return h_excess
    if isinstance(dCp, str):
        if dCp != "entropy":
            raise ValueError(
                f"solution_enthalpy: unknown dCp option {dCp!r}; expected a number or 'entropy'"
            )
        dh_fus_T = dH_fus * (T_f / Tm)
    else:
        dh_fus_T = dH_fus + float(dCp) * (T_f - Tm)
    return float(dh_fus_T + h_excess)


# ---------------------------------------------------------------------------
# Batch screening
# ---------------------------------------------------------------------------

def solubility_many(
    T: float,
    solutes: Sequence,
    solvent,
    x_solvent=None,
    model="UNIFAC",
    *,
    ln_f=None,
    dCp: float | str = 0.0,
    bip=None,
) -> tuple[list, list[str | None]]:
    """Screen solubility of many solutes in a single solvent or co-solvent mixture.

    Uses :func:`binary_solubility` for a single solvent and :func:`solid_solubility` for
    a co-solvent mixture, isolating errors per solute.

    ``ln_f`` (one value, or one per solute) is the solute's ``ln(f_S / f_L)``.  Where it is None it
    comes from the solute's ``Tm`` and ``dH_fus``; a solute without these gets an error, since it could be a
    solid.  Give ``ln_f=0`` for a solute that is known to be a liquid.

    Returns
    -------
    results : list
        List of :class:`BinarySolubility` or :class:`SolidSolubility` (or ``None`` on error).
    errors : list of str or None
        Per-solute error message, or ``None`` if succeeded.
    """
    T_f = float(T)
    solv_list, x_s = _normalize_solvents(solvent, x_solvent, "solubility_many")
    single = len(solv_list) == 1

    results: list = [None] * len(solutes)
    errors: list[str | None] = [None] * len(solutes)

    for i, solute in enumerate(solutes):
        if solute is None:
            errors[i] = "no solute"
            continue
        try:
            if isinstance(bip, Sequence) and not isinstance(bip, (str, bytes)):
                bip_i = bip[i]
            else:
                bip_i = bip
            if isinstance(ln_f, Sequence) and not isinstance(ln_f, (str, bytes)):
                ln_f_i = ln_f[i]
            elif isinstance(ln_f, np.ndarray):
                ln_f_i = float(ln_f[i])
            else:
                ln_f_i = ln_f

            if ln_f_i is None:
                ln_f_i = _ln_fugacity_ratio(solute, T_f, dCp, "solubility_many")

            if single:
                results[i] = binary_solubility(T_f, solute, solv_list[0], model, float(ln_f_i), bip=bip_i)
            else:
                results[i] = solid_solubility(
                    T_f, solute, solv_list, x_solvent=x_s, ln_f=float(ln_f_i), dCp=dCp, model=model, bip=bip_i
                )
        except (UnifacError, ValueError, KeyError, ZeroDivisionError) as e:
            errors[i] = f"{type(e).__name__}: {e}"

    return results, errors


def partition_many(
    solutes: Sequence,
    solvent_a,
    solvent_b,
    T: float = 298.15,
    model="UNIFAC",
    *,
    P: float = 101325.0,
    x_a=None,
    x_b=None,
    v_a: float | None = None,
    v_b: float | None = None,
    bip=None,
    bip_solvents: BIP | None = None,
    compute_enthalpy: bool = False,
    volume_method: str = "costald",
) -> tuple[list[PartitionResult | None], list[str | None]]:
    """Screen liquid-liquid partition coefficients for many solutes.

    Computes the solvent mutual-solubility equilibrium ``(x_a, x_b, v_a, v_b)`` once up
    front and reuses it across all solutes, isolating per-solute errors.

    ``bip`` is one :class:`~pvttool.BIP` for ``[solute, solvent_a, solvent_b]``, or one per solute.  The
    solvents' equilibrium uses ``bip_solvents``, or else the solvents' part of ``bip``, which then has to be
    the same for every solute.
    """
    T_f = float(T)
    P_f = float(P)
    bips = list(bip) if isinstance(bip, Sequence) else [bip] * len(solutes)
    if len(bips) != len(solutes):
        raise ValueError("partition_many: per-solute bip sequence must match len(solutes)")
    bsolv = bip_solvents
    if bsolv is None:
        bsolv = _common_solvent_bip([b for b, s in zip(bips, solutes) if s is not None])

    xa, xb, va, vb = _resolve_ll_phases(
        solvent_a, solvent_b, T_f, model, P_f, x_a, x_b, v_a, v_b, bsolv, volume_method
    )
    results: list[PartitionResult | None] = [None] * len(solutes)
    errors: list[str | None] = [None] * len(solutes)

    for i, solute in enumerate(solutes):
        if solute is None:
            errors[i] = "no solute"
            continue
        try:
            results[i] = liquid_liquid_partition(
                solute,
                solvent_a,
                solvent_b,
                T=T_f,
                model=model,
                P=P_f,
                x_a=xa,
                x_b=xb,
                v_a=va,
                v_b=vb,
                bip=bips[i],
                bip_solvents=bsolv,
                compute_enthalpy=compute_enthalpy,
                volume_method=volume_method,
            )
        except (UnifacError, ValueError, KeyError, ZeroDivisionError) as e:
            errors[i] = f"{type(e).__name__}: {e}"

    return results, errors


# ---------------------------------------------------------------------------
# Concentration conversion helpers
# ---------------------------------------------------------------------------

def mole_fraction_to_molar(x, v_solvent, v_solute=None) -> np.ndarray:
    """Convert solute mole fraction ``x`` [-] to molar concentration ``c`` [mol/m³].

    Without ``v_solute`` (dilute limit): ``c = x / v_solvent``.
    With ``v_solute`` (ideal mixing): ``c = x / (x * v_solute + (1 - x) * v_solvent)``.
    """
    x_arr = np.asarray(x, dtype=float)
    v_s = np.asarray(v_solvent, dtype=float)
    if v_solute is None:
        return x_arr / v_s
    v_u = np.asarray(v_solute, dtype=float)
    return x_arr / (x_arr * v_u + (1.0 - x_arr) * v_s)


def molar_to_mole_fraction(c, v_solvent, v_solute=None) -> np.ndarray:
    """Convert molar concentration ``c`` [mol/m³] to solute mole fraction ``x`` [-].

    Inverse of :func:`mole_fraction_to_molar`.
    """
    c_arr = np.asarray(c, dtype=float)
    v_s = np.asarray(v_solvent, dtype=float)
    if v_solute is None:
        return c_arr * v_s
    v_u = np.asarray(v_solute, dtype=float)
    return (c_arr * v_s) / (1.0 + c_arr * (v_s - v_u))


def molar_to_mass_conc(c, mw) -> np.ndarray:
    """Convert molar concentration ``c`` [mol/m³] to mass concentration [mg/L].

    ``mw`` is molar mass [kg/mol] or a :class:`~pvttool.Component`.
    Note: ``1 mol/m³ * 1 kg/mol = 1 kg/m³ = 1000 mg/L``.
    """
    return np.asarray(c, dtype=float) * _resolve_mw(mw) * 1000.0


def mass_conc_to_molar(mg_per_l, mw) -> np.ndarray:
    """Convert mass concentration [mg/L] to molar concentration [mol/m³].

    ``mw`` is molar mass [kg/mol] or a :class:`~pvttool.Component`.
    """
    return np.asarray(mg_per_l, dtype=float) / (_resolve_mw(mw) * 1000.0)


def mole_fraction_to_mass_conc(x, v_solvent, mw, v_solute=None) -> np.ndarray:
    """Convert solute mole fraction ``x`` [-] to mass concentration [mg/L]."""
    return molar_to_mass_conc(mole_fraction_to_molar(x, v_solvent, v_solute=v_solute), mw)


def mass_conc_to_mole_fraction(mg_per_l, v_solvent, mw, v_solute=None) -> np.ndarray:
    """Convert mass concentration [mg/L] to solute mole fraction ``x`` [-]."""
    return molar_to_mole_fraction(mass_conc_to_molar(mg_per_l, mw), v_solvent, v_solute=v_solute)
