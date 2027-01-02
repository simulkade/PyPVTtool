"""Lightweight Henderson-Hasselbalch speciation and Setschenow salting-out corrections.

Pure algebraic speciation for ionizable organic compounds from user-supplied ``pKa`` values
(monoprotic and polyprotic acids/bases, and ampholytes/zwitterions).  Does not implement a
full aqueous electrolyte equation of state.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
from scipy.special import logsumexp

_LN10 = math.log(10.0)


def _as_pka_array(pKa, name: str = "pKa") -> np.ndarray:
    """Validate and return a non-empty 1D float array of finite pKa values."""
    arr = np.atleast_1d(np.asarray(pKa, dtype=float))
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name}: expected a scalar or non-empty 1D sequence of pKa values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: all pKa values must be finite")
    return arr


def _check_ampholyte_order(pka_base: float, pka_acid: float) -> None:
    if pka_base > pka_acid:
        raise ValueError(
            f"neutral_fraction: ampholyte requires pKa_base <= pKa_acid (got {pka_base} > {pka_acid}). "
            "Give the measured (macroscopic) constants: 'base' for cation -> neutral and 'acid' for "
            "neutral -> anion, whichever group loses the proton (glycine: 2.34 and 9.60)"
        )


def _ln_neutral_fraction(pH, pKa, kind: str = "acid") -> np.ndarray:
    """Natural logarithm of the neutral fraction ``f_0(pH)`` (overflow/underflow-safe)."""
    if kind not in ("acid", "base", "ampholyte"):
        raise ValueError(
            f"neutral_fraction: unknown kind {kind!r}; expected 'acid', 'base', or 'ampholyte'"
        )
    pH_arr = np.asarray(pH, dtype=float)
    zeros = np.zeros_like(pH_arr, dtype=float)
    terms: list[np.ndarray] = [zeros]

    if kind == "acid":
        pka = np.sort(_as_pka_array(pKa))
        acc = zeros
        for p in pka:
            acc = acc + _LN10 * (pH_arr - p)
            terms.append(acc)
    elif kind == "base":
        # Sort conjugate-acid pKa descending so cumulative protonation goes B -> BH+ -> BH2^2+.
        pka = np.sort(_as_pka_array(pKa))[::-1]
        acc = zeros
        for p in pka:
            acc = acc + _LN10 * (p - pH_arr)
            terms.append(acc)
    else:
        if isinstance(pKa, Mapping):
            allowed = {"base", "acid"}
            extra = set(pKa.keys()) - allowed
            if extra:
                raise ValueError(
                    f"neutral_fraction: ampholyte mapping keys must be subset of {sorted(allowed)} "
                    f"(got {sorted(pKa.keys())})"
                )
            pka_b = pka_a = None
            if pKa.get("base") is not None:
                pka_b = np.sort(_as_pka_array(pKa["base"], "pKa['base']"))[::-1]
                acc = zeros
                for p in pka_b:
                    acc = acc + _LN10 * (p - pH_arr)
                    terms.append(acc)
            if pKa.get("acid") is not None:
                pka_a = np.sort(_as_pka_array(pKa["acid"], "pKa['acid']"))
                acc = zeros
                for p in pka_a:
                    acc = acc + _LN10 * (pH_arr - p)
                    terms.append(acc)
            if pka_b is None and pka_a is None:
                raise ValueError("neutral_fraction: ampholyte mapping must specify 'base' and/or 'acid'")
            if pka_b is not None and pka_a is not None:
                _check_ampholyte_order(float(pka_b[0]), float(pka_a[0]))
        else:
            pka = _as_pka_array(pKa)
            if pka.size != 2:
                raise ValueError(
                    "neutral_fraction: ampholyte pKa must be a 2-element sequence (pKa_base, pKa_acid) "
                    "or a mapping {'base': ..., 'acid': ...}"
                )
            pka_base, pka_acid = float(pka[0]), float(pka[1])
            _check_ampholyte_order(pka_base, pka_acid)
            terms.append(_LN10 * (pka_base - pH_arr))
            terms.append(_LN10 * (pH_arr - pka_acid))

    stacked = np.stack(terms, axis=0)
    with np.errstate(invalid="ignore"):
        return -logsumexp(stacked, axis=0)


def neutral_fraction(pH, pKa, kind: str = "acid") -> np.ndarray:
    """Fraction of the species without net charge (uncharged and zwitterionic together) at ``pH``.

    Parameters
    ----------
    pH : float or array_like
        Aqueous pH.
    pKa : float, sequence of float, or mapping
        For ``kind="acid"`` or ``kind="base"``, a scalar or sequence of stepwise ``pKa`` values
        (for bases, conjugate-acid ``pKa`` values ``BH+ -> B + H+``).
        For ``kind="ampholyte"``, either ``(pKa_base, pKa_acid)`` or a mapping
        ``{"base": ..., "acid": ...}``, of one or more values each.  These are the measured
        (macroscopic) constants by the charge of the molecule, not by the group that loses the proton:
        ``base`` for the steps from a cation to the neutral species and ``acid`` for those from the neutral
        species to an anion.  Every ``base`` value is therefore at most the lowest ``acid`` value, also
        for a zwitterion (glycine: ``(2.34, 9.60)``, its carboxyl group first).
    kind : {"acid", "base", "ampholyte"}, optional
        Ionization class (default: ``"acid"``).

    Returns
    -------
    np.ndarray
        Neutral species fraction in ``[0, 1]``.  How it divides between the uncharged form and the
        zwitterion does not follow from these constants.
    """
    return np.exp(_ln_neutral_fraction(pH, pKa, kind=kind))


def apparent_partition(
    K_neutral,
    pH,
    pKa,
    kind: str = "acid",
    *,
    delta_log_K_ion=None,
) -> np.ndarray:
    """pH-dependent apparent distribution ratio ``D(pH)`` from neutral ``K``.

    Without ``delta_log_K_ion``, assumes only the neutral species partitions:
    ``D(pH) = f_neutral(pH) * K_neutral``.

    With ``delta_log_K_ion`` (where ``K_ion = K_neutral * 10**delta_log_K_ion``, typically
    negative such as ``-3.5`` for octanol-water):
    ``D(pH) = K_neutral * (f_neutral + (1 - f_neutral) * 10**delta_log_K_ion)``.

    For an ampholyte that forms a zwitterion (amino acids, fluoroquinolones), ``f_neutral`` includes the
    zwitterion, so ``K_neutral`` has to be that of the two forms together, as measured at the isoelectric
    point.  With the ``K`` of the uncharged form alone, such as a UNIFAC estimate, ``D`` is far too high.

    Parameters
    ----------
    K_neutral : float or array_like
        Neutral-species partition coefficient (e.g. ``K_ow``).
    pH, pKa, kind
        Passed to :func:`neutral_fraction`.
    delta_log_K_ion : float or array_like, optional
        Log10 ratio ``log10(K_ion / K_neutral)``.
    """
    f0 = neutral_fraction(pH, pKa, kind=kind)
    K0 = np.asarray(K_neutral, dtype=float)
    if delta_log_K_ion is None:
        return K0 * f0
    dlog = np.asarray(delta_log_K_ion, dtype=float)
    return K0 * (f0 + (1.0 - f0) * (10.0 ** dlog))


def apparent_solubility(S_neutral, pH, pKa, kind: str = "acid") -> np.ndarray:
    """pH-dependent apparent aqueous solubility ``S(pH) = S_neutral / f_neutral(pH)``.

    Uses log-space evaluation to avoid overflow/underflow at extreme pH values.
    """
    ln_f0 = _ln_neutral_fraction(pH, pKa, kind=kind)
    with np.errstate(over="ignore"):
        return np.asarray(S_neutral, dtype=float) * np.exp(-ln_f0)


def apparent_air_water_partition(K_aw_neutral, pH, pKa, kind: str = "acid") -> np.ndarray:
    """pH-dependent apparent air-water partition coefficient ``D_aw(pH) = f_neutral * K_aw``.

    Ions are treated as non-volatile.  A zwitterion is not volatile either, but counts as neutral here: see
    :func:`apparent_partition`.
    """
    return np.asarray(K_aw_neutral, dtype=float) * neutral_fraction(pH, pKa, kind=kind)


def salting_out(
    value,
    ionic_strength,
    K_s,
    *,
    kind: str = "solubility",
) -> np.ndarray:
    """Apply the Setschenow salting-out correction for aqueous ionic strength ``I``.

    * For ``kind="solubility"``: ``S_salt = S_0 * 10^(-K_s * I)``
    * For ``kind="partition"`` or ``kind="activity"``: ``val_salt = val_0 * 10^(+K_s * I)``

    Parameters
    ----------
    value : float or array_like
        Value in pure water (solubility, partition coefficient, or activity coefficient).
    ionic_strength : float or array_like
        Ionic strength ``I`` [mol/L] (non-negative).
    K_s : float or array_like
        Setschenow constant [L/mol].
    kind : {"solubility", "partition", "activity"}, optional
        Quantity type (default: ``"solubility"``).
    """
    if kind not in ("solubility", "partition", "activity"):
        raise ValueError(
            f"salting_out: unknown kind {kind!r}; expected 'solubility', 'partition', or 'activity'"
        )
    I_arr = np.asarray(ionic_strength, dtype=float)
    if np.any(np.isfinite(I_arr) & (I_arr < 0.0)):
        raise ValueError("salting_out: ionic_strength must be non-negative")
    sign = -1.0 if kind == "solubility" else 1.0
    return np.asarray(value, dtype=float) * (10.0 ** (sign * np.asarray(K_s, dtype=float) * I_arr))
