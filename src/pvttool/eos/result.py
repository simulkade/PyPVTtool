"""Structured result type returned by equations of state."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class EOSResult:
    """Result of evaluating an equation of state at a mixture state.

    Attributes
    ----------
    z_liq : float
        Liquid compressibility factor (smallest real root above the covolume,
        shifted when volume translation is active).
    z_vap : float
        Vapor compressibility factor (largest real root above the covolume,
        shifted when volume translation is active).
    Z : float
        Compressibility factor of the requested phase (``z_liq`` for ``"liquid"``,
        ``z_vap`` for ``"vapor"``).
    fugacity : np.ndarray, shape (n,)
        Fugacity coefficients of the requested phase (zeros when
        ``thermo.compute_fugacity`` is ``False``).
    HR : float
        Residual molar enthalpy [J/mol] (``NaN`` when ``compute_residuals=False``).
    SR : float
        Residual molar entropy [J/(mol*K)] (``NaN`` when ``compute_residuals=False``).
    GR : float
        Residual molar Gibbs energy [J/mol] (``NaN`` when ``compute_residuals=False``).
    VR : float
        Residual molar volume [m³/mol] (``NaN`` when ``compute_residuals=False``).
    Cp_R : float
        Residual isobaric heat capacity [J/(mol*K)] (``NaN`` when ``compute_residuals=False``).
    Cv_R : float
        Residual isochoric heat capacity [J/(mol*K)] (``NaN`` when ``compute_residuals=False``).
    dP_dT : float
        Pressure derivative ``(dP/dT)_v`` [Pa/K] (``NaN`` when ``compute_residuals=False``).
    dP_dv : float
        Pressure derivative ``(dP/dv)_T`` [Pa*mol/m³] (``NaN`` when ``compute_residuals=False``).
    """

    z_liq: float
    z_vap: float
    Z: float
    fugacity: np.ndarray
    HR: float = math.nan
    SR: float = math.nan
    GR: float = math.nan
    VR: float = math.nan
    Cp_R: float = math.nan
    Cv_R: float = math.nan
    dP_dT: float = math.nan
    dP_dv: float = math.nan
