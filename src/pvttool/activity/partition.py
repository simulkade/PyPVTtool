"""Partition coefficients at infinite dilution, from activity coefficients.

A solute's fugacity in a liquid is ``x gamma_inf P_L``, with ``x = c v`` at infinite dilution:
``c`` is its concentration, ``v`` the liquid's molar volume and ``P_L`` the vapour pressure of
the pure (subcooled) liquid solute.  Two phases in equilibrium have the same fugacity.

The functions take the activity coefficients, from any model and for any composition
(:func:`~pvttool.gamma_infinite_many` gives them for water and wet octanol in one call), and the
molar volumes.  There are no defaults for octanol, because the composition and the volume of
the wet phase are choices that change the result.  All arguments can be arrays.
"""

from __future__ import annotations

import numpy as np

from pvttool._constants import R


def partition_coefficient(gamma_a, v_a, gamma_b, v_b):
    """Partition coefficient of a solute between two liquids, ``c_a / c_b`` [-].

    K_ow has octanol as ``a`` and water as ``b``.  Its temperature dependence is
    ``d ln K / d(1/T) = -(h_a - h_b) / R``, with the partial molar excess enthalpies ``h``
    (:func:`~pvttool.excess_enthalpy_infinite`) and constant volumes.

    Parameters
    ----------
    gamma_a, gamma_b : float or array_like
        The solute's activity coefficients at infinite dilution in each liquid [-].
    v_a, v_b : float or array_like
        The liquids' molar volumes [m³/mol], per mole of mixture for a mixed solvent.
    """
    return (np.asarray(gamma_b) * v_b) / (np.asarray(gamma_a) * v_a)


def air_water_partition(T, gamma_water, v_water, p_liquid):
    """Partition coefficient of a solute between air and water, ``c_air / c_water`` [-], with
    the air an ideal gas.

    Multiplied by ``R T`` it is Henry's constant [Pa m³/mol].  For another liquid, give that
    liquid's values: ``K_oa = 1 / air_water_partition(T, gamma_octanol, v_octanol, p_liquid)``.

    Parameters
    ----------
    T : float or array_like
        Temperature [K].
    gamma_water : float or array_like
        The solute's activity coefficient at infinite dilution in the water [-].
    v_water : float or array_like
        The water's molar volume [m³/mol].
    p_liquid : float or array_like
        Vapour pressure of the solute as a pure liquid [Pa].  For a solid this is the subcooled
        liquid's: the solid's divided by its fugacity ratio
        (:func:`~pvttool.solid_fugacity_ratio` gives ln of it).
    """
    return np.asarray(gamma_water) * v_water * p_liquid / (R * np.asarray(T))
