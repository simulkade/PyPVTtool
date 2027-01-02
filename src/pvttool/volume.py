"""Saturated and liquid molar volumes of pure components."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2

__all__ = [
    "saturated_liquid_volume",
    "costald_liquid_volume",
    "group_liquid_volume",
    "liquid_molar_volume",
]

#: van der Waals volume of one UNIFAC volume unit [m³/mol].
_VDW_UNIT = 15.17e-6
#: Average liquid packing factor relative to Bondi van der Waals volume (298.15 K).
_BONDI_PACKING = 1.75
#: Bondi volume parameter R of the alcohol OH group (UNIFAC's 1.0 is refitted).
_BONDI_R_OH = 0.53
#: Reference temperature and thermal expansion coefficients for group_liquid_volume.
_T_REF_GROUP = 298.15
_ALPHA_ORGANIC = 1.0e-3
_WATER_V298 = 18.07e-6
_WATER_ALPHA = 2.6e-4
_GROUP_VARIANT_ORDER = ("UNIFAC", "UNIFAC 2.0", "PSRK", "UNIFAC-LLE")


def _costald_factor(Tr: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Dimensionless COSTALD ratio ``V_s / V*`` (Hankinson and Thomson 1979)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = np.maximum(1.0 - Tr, 0.0)
        tau_13 = np.cbrt(tau)
        v0 = 1.0 + tau_13 * (-1.52816 + tau_13 * (1.43907 + tau_13 * (-0.81446 + 0.190454 * tau_13)))
        vd = (-0.296123 + Tr * (0.386914 + Tr * (-0.0427258 - 0.0480645 * Tr))) / (Tr - 1.00001)
        f = v0 * (1.0 - omega * vd)
        f = np.where(Tr == 1.0, 1.0, f)
        valid = np.isfinite(Tr) & np.isfinite(f) & (Tr > 0.0) & (Tr <= 1.0) & (f > 0.0)
    return np.where(valid, f, np.nan)


def costald_liquid_volume(Tc, omega, T, v_star, T_ref=None) -> np.ndarray:
    """Molar volume of the saturated liquid [m³/mol] by COSTALD (Hankinson and Thomson,
    AIChE J. 25 (1979) 653-663).

    ``V_s = v_star * V^(0)(Tr) * (1 - omega * V^(delta)(Tr))``, where ``v_star`` is the
    COSTALD characteristic volume (or ``Vc`` as an approximation) and ``omega`` is ideally
    the SRK acentric factor (or Pitzer's acentric factor).  When ``T_ref`` is supplied,
    ``v_star`` is treated as a known liquid molar volume at ``T_ref`` and scaled via the
    ratio of COSTALD factors.

    Parameters
    ----------
    Tc, omega : array_like
        Critical temperature [K] and acentric factor.  All arguments are broadcast together.
    T : array_like
        Temperature [K].
    v_star : array_like
        Characteristic molar volume [m³/mol] (or known molar volume at ``T_ref``).
    T_ref : array_like, optional
        Reference temperature [K] of ``v_star``.

    Returns
    -------
    np.ndarray
        Saturated liquid molar volume [m³/mol]; NaN for invalid inputs or ``T > Tc``.
    """
    Tc, omega, T, v_star = (np.asarray(v, dtype=float) for v in (Tc, omega, T, v_star))
    with np.errstate(invalid="ignore", divide="ignore"):
        f_T = _costald_factor(T / Tc, omega)
        if T_ref is None:
            v = v_star * f_T
            valid = (Tc > 0.0) & (T > 0.0) & (T <= Tc) & (v_star > 0.0)
        else:
            T_ref = np.asarray(T_ref, dtype=float)
            f_ref = _costald_factor(T_ref / Tc, omega)
            v = v_star * f_T / f_ref
            valid = (
                (Tc > 0.0)
                & (T > 0.0)
                & (T <= Tc)
                & (T_ref > 0.0)
                & (T_ref <= Tc)
                & (v_star > 0.0)
            )
    return np.where(valid, v, np.nan)


def saturated_liquid_volume(
    Tc,
    omega,
    T,
    v_ref,
    T_ref=None,
    *,
    method: str = "yamada_gunn",
) -> np.ndarray:
    """Molar volume of the saturated liquid [m³/mol] by corresponding states.

    By default uses Yamada and Gunn's form of the Rackett equation
    (J. Chem. Eng. Data 18 (1973) 234):

    ``v = v_ref z^((1 - T/Tc)^(2/7) - (1 - T_ref/Tc)^(2/7))``, ``z = 0.29056 - 0.08775 omega``

    With the critical volume, half of the 290 database components compared with Perry's densities
    at 298 K are within 2.6 % and nine in ten within 9 % (the liquid root of Peng-Robinson: 4.5
    and 17 %).  Small polar molecules are the worst: hydrogen cyanide 27 %, methylamine 26 %;
    so is a doubtful critical volume (hydrazine 61 %).  If one density of the liquid is known,
    give its volume and temperature instead: carried from 298 K to 0.7-0.9 Tc, half are then
    within 0.6 % and nine in ten within 4 %.

    Pass ``method="costald"`` to use Hankinson and Thomson's COSTALD correlation
    (:func:`costald_liquid_volume`), which is often slightly more accurate for heavy organics
    and large acentric factors.

    Parameters
    ----------
    Tc, omega : array_like
        Critical temperature [K] and acentric factor.  All arguments are broadcast together.
    T : array_like
        Temperature [K].
    v_ref : array_like
        Molar volume at ``T_ref`` [m³/mol]: the critical volume (``Component.Vc``) or, with
        ``T_ref``, a known volume of the liquid.  Without Vc, ``R Tc z / Pc`` can stand in, but
        it is poor for polar liquids (acetone: 14 %).
    T_ref : array_like, optional
        Temperature of ``v_ref`` [K] (default: ``Tc``).
    method : {"yamada_gunn", "costald"}, optional
        Corresponding-states correlation (default: ``"yamada_gunn"``).

    Returns
    -------
    np.ndarray
        NaN above ``Tc`` and for ``T <= 0``.
    """
    if method == "costald":
        return costald_liquid_volume(Tc, omega, T, v_ref, T_ref=T_ref)
    if method != "yamada_gunn":
        raise ValueError(
            f"saturated_liquid_volume: unknown method {method!r}; expected 'yamada_gunn' or 'costald'"
        )
    Tc, omega, T, v_ref = (np.asarray(v, dtype=float) for v in (Tc, omega, T, v_ref))
    T_ref = Tc if T_ref is None else np.asarray(T_ref, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = 0.29056 - 0.08775 * omega
        v = v_ref * z ** ((1.0 - T / Tc) ** (2 / 7) - (1.0 - T_ref / Tc) ** (2 / 7))
    return np.where(T > 0, v, np.nan)


def _group_liquid_volume_params(
    groups_or_component,
    variant: str = "UNIFAC",
) -> tuple[float, float] | None:
    """Return ``(v_298 [m³/mol], alpha [1/K])`` from Bondi subgroup volumes, or ``None``."""
    from pvttool.activity.unifac import UnifacError, unifac_parameters

    if isinstance(groups_or_component, Mapping):
        if not groups_or_component:
            return None
        p = unifac_parameters(variant)
        if p.form != "original":
            raise UnifacError(
                f"{p.variant}: group_liquid_volume requires original-form Bondi subgroup volumes R; "
                f'use one of {_GROUP_VARIANT_ORDER}'
            )
        groups = groups_or_component
        table = p.subgroups
    else:
        comp_groups = getattr(groups_or_component, "groups", None) or {}
        groups = None
        table = None
        for var in _GROUP_VARIANT_ORDER:
            g = comp_groups.get(var)
            if g:
                groups = g
                table = unifac_parameters(var).subgroups
                break
        if groups is None:
            r_val = float(getattr(groups_or_component, "uniquac_r", 0.0) or 0.0)
            if math.isfinite(r_val) and r_val > 0.0:
                return (_BONDI_PACKING * _VDW_UNIT * r_val, _ALPHA_ORGANIC)
            return None

    # Pure water: use experimental 298.15 K molar volume and thermal expansion.
    nonzero = [(k, count) for k, count in groups.items() if count > 0]
    if not nonzero:
        return None
    if len(nonzero) == 1:
        k, count = nonzero[0]
        if count == 1 and k in table and table[k].name.upper() == "H2O":
            return (_WATER_V298, _WATER_ALPHA)

    r_bondi = 0.0
    for k, count in nonzero:
        if k not in table:
            raise UnifacError(f"group_liquid_volume: unknown subgroup {k}")
        sub = table[k]
        # Alcohol OH uses Bondi's 0.53 rather than UNIFAC's refitted 1.0.
        r_k = _BONDI_R_OH if (sub.name.upper() == "OH" and abs(sub.R - 1.0) < 1e-6) else sub.R
        r_bondi += float(count) * float(r_k)
    if not (math.isfinite(r_bondi) and r_bondi > 0.0):
        return None
    return (_BONDI_PACKING * _VDW_UNIT * r_bondi, _ALPHA_ORGANIC)


def _group_liquid_volume_jet(
    groups_or_component,
    T: float,
    variant: str = "UNIFAC",
) -> Jet2 | None:
    """Exact :class:`Jet2` for :func:`group_liquid_volume` with respect to ``T``."""
    params = _group_liquid_volume_params(groups_or_component, variant=variant)
    if params is None or not (math.isfinite(T) and T > 0.0):
        return None
    v298, alpha = params
    v0 = v298 * math.exp(alpha * (T - _T_REF_GROUP))
    return Jet2(v0, alpha * v0, alpha * alpha * v0)


def group_liquid_volume(
    groups_or_component,
    T=298.15,
    *,
    variant: str = "UNIFAC",
) -> float | np.ndarray:
    """Estimate pure liquid molar volume [m³/mol] from Bondi van der Waals group volumes.

    Uses original-form UNIFAC subgroup ``R`` values (``v_vdw = 15.17e-6 * R_Bondi`` [m³/mol])
    with an empirical packing factor of ``1.75`` at 298.15 K and mild exponential thermal
    expansion (``alpha = 1.0e-3 K^-1`` for organics; pure water uses ``18.07e-6 m³/mol`` and
    ``2.6e-4 K^-1``).  Requires no optional dependencies (RDKit / ugropy).

    Parameters
    ----------
    groups_or_component : Mapping[int, int] or Component
        Either a UNIFAC subgroup mapping (in ``variant``'s numbering) or a
        :class:`~pvttool.Component` (checked in preference order ``"UNIFAC"``, ``"UNIFAC 2.0"``,
        ``"PSRK"``, ``"UNIFAC-LLE"``, falling back to ``Component.uniquac_r``).
    T : float or array_like, optional
        Temperature [K] (default: ``298.15``).
    variant : str or UnifacParameters, optional
        Original-form UNIFAC table when ``groups_or_component`` is a mapping.

    Returns
    -------
    float or np.ndarray
        Estimated liquid molar volume [m³/mol]; NaN if unavailable or ``T <= 0``.
    """
    params = _group_liquid_volume_params(groups_or_component, variant=variant)
    is_scalar = np.ndim(T) == 0
    T_arr = np.asarray(T, dtype=float)
    if params is None:
        out = np.full(T_arr.shape, np.nan, dtype=float)
        return float(out) if is_scalar else out
    v298, alpha = params
    with np.errstate(invalid="ignore", over="ignore"):
        v = v298 * np.exp(alpha * (T_arr - _T_REF_GROUP))
    out = np.where(np.isfinite(T_arr) & (T_arr > 0.0), v, np.nan)
    return float(out) if is_scalar else out


def liquid_molar_volume(
    component,
    T: float,
    *,
    method: str = "costald",
    variant: str = "UNIFAC",
) -> float:
    """Best available pure liquid molar volume [m³/mol] for a component or subgroup dict.

    Fallback order for a :class:`~pvttool.Component` (with ``method`` in
    ``{"costald", "yamada_gunn"}``):

    1. Corresponding states from ``(Tc, omega, Vc)`` when finite and ``0 < T < Tc``.
    2. Bondi group-contribution volume (:func:`group_liquid_volume`).
    3. Corresponding states with ``Vc`` estimated as ``R Tc z_RA / Pc``.

    If ``component`` is a subgroup mapping or ``method == "group"``, uses
    :func:`group_liquid_volume` directly.

    Raises
    ------
    ValueError
        If ``method`` is not one of ``"costald"``, ``"yamada_gunn"``, or ``"group"``.
    """
    if isinstance(component, Mapping) or method == "group":
        if method not in ("costald", "yamada_gunn", "group"):
            raise ValueError(
                f"liquid_molar_volume: unknown method {method!r}; "
                "expected 'costald', 'yamada_gunn', or 'group'"
            )
        return float(group_liquid_volume(component, T, variant=variant))
    if method not in ("costald", "yamada_gunn"):
        raise ValueError(
            f"liquid_molar_volume: unknown method {method!r}; "
            "expected 'costald', 'yamada_gunn', or 'group'"
        )

    T_f = float(T)
    if not (math.isfinite(T_f) and T_f > 0.0):
        return math.nan

    Tc = float(getattr(component, "Tc", math.nan))
    Pc = float(getattr(component, "Pc", math.nan))
    Vc = float(getattr(component, "Vc", math.nan))
    omega = float(getattr(component, "acentric_factor", math.nan))

    if (
        math.isfinite(Vc)
        and Vc > 0.0
        and math.isfinite(Tc)
        and Tc > 0.0
        and math.isfinite(omega)
        and T_f < Tc
    ):
        v = float(saturated_liquid_volume(Tc, omega, T_f, Vc, method=method))
        if math.isfinite(v) and v > 0.0:
            return v

    v_grp = float(group_liquid_volume(component, T_f, variant=variant))
    if math.isfinite(v_grp) and v_grp > 0.0:
        return v_grp

    if (
        math.isfinite(Tc)
        and Tc > 0.0
        and math.isfinite(Pc)
        and Pc > 0.0
        and math.isfinite(omega)
        and T_f < Tc
    ):
        z = 0.29056 - 0.08775 * omega
        if z > 0.0:
            v_est = R * Tc * z / Pc
            v = float(saturated_liquid_volume(Tc, omega, T_f, v_est, method=method))
            if math.isfinite(v) and v > 0.0:
                return v

    return math.nan
