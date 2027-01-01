"""Soave-Redlich-Kwong Equation of State (1972)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import SRK, critical_constants, evaluate, soave_alpha


def srkeos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """Soave-Redlich-Kwong (1972) equation of state.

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
        Residual properties: ``HR, SR, GR, VR, Cp_R, Cv_R``.
    """
    Tc, _, omega = critical_constants(mixture)
    m = 0.48 + (1.574 - 0.176 * omega) * omega
    return evaluate(mixture, thermo, SRK, soave_alpha(m, Tc))
