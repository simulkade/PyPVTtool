"""Peng-Robinson Equation of State (1976)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha


def preos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """Peng-Robinson (1976) equation of state.

    Computes compressibility factors, fugacity coefficients, residual
    enthalpy, and optionally a full set of residual properties.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, components, bip).
    thermo : ThermoModel
        Thermodynamic model configuration.

    Returns
    -------
    z_liq : float
        Liquid compressibility factor (smallest real root > B).
    z_vap : float
        Vapor compressibility factor (largest real root > B).
    fugacity : np.ndarray, shape (n,)
        Fugacity coefficients (zeros if ``fugacity_switch == 0``).
    HR : float
        Residual molar enthalpy [J/mol].
    props : dict
        Residual properties with keys ``HR, SR, GR, VR, Cp_R, Cv_R``, and the derivatives of
        the pressure ``dP_dT`` (at constant volume) and ``dP_dv`` (at constant temperature).
    """
    Tc, _, omega = critical_constants(mixture)
    m = 0.37464 + (1.54226 - 0.26992 * omega) * omega
    return evaluate(mixture, thermo, PR, soave_alpha(m, Tc))
