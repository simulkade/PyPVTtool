"""Peng-Robinson EOS with 1978 alpha-function correction (PR78)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha
from pvttool.eos.result import EOSResult


def pr78eos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> EOSResult:
    """Peng-Robinson EOS with 1978 alpha-function correction.

    Identical to PREOS except the m-parameter is modified for components
    with acentric factor > 0.491:

    * omega <= 0.491: m = 0.37464 + 1.54226*omega - 0.26992*omega^2
    * omega > 0.491: m = 0.379642 + 1.48503*omega - 0.164423*omega^2 + 0.016666*omega^3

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
    m = np.where(
        omega <= 0.491,
        0.37464 + (1.54226 - 0.26992 * omega) * omega,
        0.379642 + 1.48503 * omega - 0.164423 * omega**2 + 0.016666 * omega**3,
    )
    return evaluate(mixture, thermo, PR, soave_alpha(m, Tc))
