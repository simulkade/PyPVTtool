"""Soave-Redlich-Kwong Equation of State (1972)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import SRK, critical_constants, evaluate, soave_alpha
from pvttool.eos.result import EOSResult


def srkeos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> EOSResult:
    """Soave-Redlich-Kwong (1972) equation of state.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, components, bip).
    thermo : ThermoModel
        Thermodynamic model configuration.

    Returns
    -------
    EOSResult
        Compressibility factors, fugacity coefficients, and residual properties.
    """
    Tc, _, omega = critical_constants(mixture)
    m = 0.48 + (1.574 - 0.176 * omega) * omega
    return evaluate(mixture, thermo, SRK, soave_alpha(m, Tc))
