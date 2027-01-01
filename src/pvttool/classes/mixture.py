"""Multicomponent mixture state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bip import BIP
from .component import Component


@dataclass
class Mixture:
    """Multicomponent mixture at fixed temperature and pressure.

    Parameters
    ----------
    components : list[Component]
        Pure-component objects in the mixture.
    temperature : float
        Temperature [K].
    pressure : float
        Pressure [Pa].
    mole_fraction : array_like, shape (n,), optional
        Overall mole fractions, which sum to 1 (default: equimolar).  The mixture keeps a copy.
    bip : BIP, optional
        Binary interaction parameters (default: all zero).  Not copied, so that several mixtures
        can share one.

    Raises
    ------
    ValueError
        If ``mole_fraction`` or ``bip`` is not of the components' number, or a mole fraction is
        negative or not finite, or they do not sum to 1 within 1e-6.  Values assigned to the
        attributes later are not checked.
    """

    components: list[Component]
    temperature: float
    pressure: float
    mole_fraction: np.ndarray | None = None
    bip: BIP | None = None

    def __post_init__(self):
        n = len(self.components)
        if self.mole_fraction is None:
            self.mole_fraction = np.ones(n) / n
        else:
            self.mole_fraction = _checked(self.mole_fraction, n)
        if self.bip is None:
            self.bip = BIP(n)
        elif self.bip.n != n:
            raise ValueError(f"bip is for {self.bip.n} components; the mixture has {n}")


def _checked(mole_fraction, n: int) -> np.ndarray:
    """A copy of ``mole_fraction`` as floats, if it is a composition of ``n`` components."""
    z = np.array(mole_fraction, dtype=float)
    if z.shape != (n,):
        raise ValueError(f"mole_fraction has shape {z.shape}; the mixture has {n} components")
    if not np.all(np.isfinite(z)):
        raise ValueError(f"mole_fraction must be finite: {z}")
    if np.any(z < 0):
        raise ValueError(f"mole_fraction must not be negative: {z}")
    if abs(z.sum() - 1.0) > 1e-6:
        raise ValueError(f"mole_fraction sums to {z.sum():.8g}, not 1; see pvttool.normalize")
    return z
