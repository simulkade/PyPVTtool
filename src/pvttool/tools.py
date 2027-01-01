"""Convenience wrappers mirroring the MATLAB Tools/ functions."""

from __future__ import annotations

import numpy as np

from pvttool.classes.bip import BIP
from pvttool.classes.component import Component
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel


def add_components(names: list[str]) -> list[Component]:
    """Load components from the built-in database.

    Parameters
    ----------
    names : list[str]
        Component names, CAS numbers or chemical formulae; see
        :meth:`Component.from_database`.

    Returns
    -------
    list[Component]
        Loaded components in the order of `names`.

    Raises
    ------
    KeyError
        If any name is not found in the database.
    """
    return Component.from_database_array(names)


def add_mixture(
    components: list[Component],
    T: float,
    p: float,
    mole_fraction: np.ndarray | None = None,
    bip: BIP | None = None,
) -> Mixture:
    """Create a :class:`Mixture`.

    Parameters
    ----------
    components : list[Component]
        Pure-component objects.
    T : float
        Temperature [K].
    p : float
        Pressure [Pa].
    mole_fraction : array_like, shape (n,), optional
        Mole fractions, which sum to 1 (default: equimolar).
    bip : BIP, optional
        Binary interaction parameters (default: all zero).

    Returns
    -------
    Mixture

    Raises
    ------
    ValueError
        If ``mole_fraction`` or ``bip`` does not fit the components; see :class:`Mixture`.
    """
    return Mixture(components, T, p, mole_fraction, bip)


def add_thermo() -> ThermoModel:
    """Create a ThermoModel with default settings (PREOS, vdW mixing rule).

    Returns
    -------
    ThermoModel
        Default thermodynamic model configuration.
    """
    return ThermoModel()


def zero_bip(components: list[Component]) -> BIP:
    """Create a BIP object with all matrices initialised to zero.

    Parameters
    ----------
    components : list[Component]
        Components in the mixture (determines size n).

    Returns
    -------
    BIP
        All-zero binary interaction parameter container.
    """
    return BIP(n=len(components))
