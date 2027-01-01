"""Wilson's K-value estimate."""

from __future__ import annotations

import numpy as np

from pvttool.classes.mixture import Mixture


def kval_estimate(mixture: Mixture) -> np.ndarray:
    """Wilson correlation initial K-value estimate.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.

    Returns
    -------
    K : np.ndarray, shape (n,)
        Wilson K-values.
    """
    p = mixture.pressure
    T = mixture.temperature
    Pc = np.array([c.Pc for c in mixture.components])
    Tc = np.array([c.Tc for c in mixture.components])
    omega = np.array([c.acentric_factor for c in mixture.components])
    return (Pc / p) * np.exp(5.37 * (1.0 + omega) * (1.0 - Tc / T))
