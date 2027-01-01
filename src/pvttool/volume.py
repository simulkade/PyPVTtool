"""Saturated liquid volume of pure components, by corresponding states."""

from __future__ import annotations

import numpy as np


def saturated_liquid_volume(Tc, omega, T, v_ref, T_ref=None) -> np.ndarray:
    """Molar volume of the saturated liquid [m³/mol] by Yamada and Gunn's form of the Rackett
    equation (J. Chem. Eng. Data 18 (1973) 234):

    ``v = v_ref z^((1 - T/Tc)^(2/7) - (1 - T_ref/Tc)^(2/7))``, ``z = 0.29056 - 0.08775 omega``

    With the critical volume, half of the 290 database components compared with Perry's densities
    at 298 K are within 2.6 % and nine in ten within 9 % (the liquid root of Peng-Robinson: 4.5
    and 17 %).  Small polar molecules are the worst: hydrogen cyanide 27 %, methylamine 26 %;
    so is a doubtful critical volume (hydrazine 61 %).  If one density of the liquid is known,
    give its volume and temperature instead: carried from 298 K to 0.7-0.9 Tc, half are then
    within 0.6 % and nine in ten within 4 %.

    Parameters
    ----------
    Tc, omega : array_like
        Critical temperature [K] and acentric factor.  All arguments are broadcast together.
    T : array_like
        Temperature [K].
    v_ref : array_like
        Molar volume at ``T_ref`` [m³/mol]: the critical volume (``Component.Vc``) or, with
        ``T_ref``, a known volume of the liquid.  Without Vc, ``R Tc z / Pc`` can stand in, but
        it is poor for polar liquids (acetone: 14 %).
    T_ref : array_like, optional
        Temperature of ``v_ref`` [K] (default: ``Tc``).

    Returns
    -------
    np.ndarray
        NaN above ``Tc`` and for ``T <= 0``.
    """
    Tc, omega, T, v_ref = (np.asarray(v, dtype=float) for v in (Tc, omega, T, v_ref))
    T_ref = Tc if T_ref is None else np.asarray(T_ref, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = 0.29056 - 0.08775 * omega
        v = v_ref * z ** ((1.0 - T / Tc) ** (2 / 7) - (1.0 - T_ref / Tc) ** (2 / 7))
    return np.where(T > 0, v, np.nan)
