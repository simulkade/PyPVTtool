"""Peng-Robinson EOS with 1978 alpha-function correction (PR78)."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha


def pr78eos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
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
    z_liq : float
        Liquid compressibility factor.
    z_vap : float
        Vapor compressibility factor.
    fugacity : np.ndarray, shape (n,)
        Fugacity coefficients.
    HR : float
        Residual molar enthalpy [J/mol].
    props : dict
        Residual properties: ``HR, SR, GR, VR, Cp_R, Cv_R``.
    """
    Tc, _, omega = critical_constants(mixture)
    m = np.where(
        omega <= 0.491,
        0.37464 + (1.54226 - 0.26992 * omega) * omega,
        0.379642 + 1.48503 * omega - 0.164423 * omega**2 + 0.016666 * omega**3,
    )
    return evaluate(mixture, thermo, PR, soave_alpha(m, Tc))
