"""Peng-Robinson Equation of State (1976)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha
from pvttool.eos.result import EOSResult


def preos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> EOSResult:
    """Peng-Robinson (1976) equation of state.

    Computes compressibility factors, fugacity coefficients, and optionally residual
    thermodynamic properties.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, components, bip).
    thermo : ThermoModel
        Thermodynamic model configuration.

    Returns
    -------
    EOSResult
        Compressibility factors (``z_liq``, ``z_vap``, ``Z``), ``fugacity``, and
        residual properties (``HR``, ``SR``, ``GR``, ``VR``, ``Cp_R``, ``Cv_R``,
        ``dP_dT``, ``dP_dv``).
    """
    Tc, _, omega = critical_constants(mixture)
    m = 0.37464 + (1.54226 - 0.26992 * omega) * omega
    return evaluate(mixture, thermo, PR, soave_alpha(m, Tc))
