"""The predictive Peng-Robinson equation of state, E-PPR78.

Peng and Robinson's equation (1978 form) with van der Waals mixing rules, whose ``kij(T)`` follows from the
molecules' groups (Jaubert and Mutelet, Fluid Phase Equilib. 224 (2004) 285-304; 40 groups in its extended
form).  It covers hydrocarbons, CO2, N2, H2S, H2, CO, water, thiols, noble gases and some refrigerants.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path
import warnings

import numpy as np

from pvttool._constants import R
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha
from pvttool.eos.pure import _kappa

_DATA = Path(__file__).parent.parent / "data" / "ppr78.json"
#: The key of ``Component.unifac_groups`` that holds the groups.
GROUPS = "E-PPR78"


@functools.lru_cache(maxsize=1)
def _table() -> tuple[frozenset, dict]:
    with open(_DATA, encoding="utf-8") as f:
        d = json.load(f)
    pairs = {}
    for a, b, A, B in d["interactions"]:
        pairs[a, b] = pairs[b, a] = (A, B)
    return frozenset(d["groups"]), pairs


def _groups(components) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each component's group fractions (n, g), and ``A`` [Pa] and the exponent ``B/A - 1`` of each pair of
    groups (g, g)."""
    known, pairs = _table()
    counts = []
    for c in components:
        g = c.unifac_groups.get(GROUPS)
        if not g:
            raise ValueError(f"E-PPR78: component {c.name!r} has no groups for it "
                             f"(Component.unifac_groups[{GROUPS!r}])")
        unknown = set(g) - known
        if unknown:
            raise ValueError(f"E-PPR78: {c.name!r} has unknown groups {sorted(unknown)}")
        counts.append(g)
    names = list(dict.fromkeys(k for g in counts for k in g))
    X = np.array([[g.get(k, 0) for k in names] for g in counts], dtype=float)
    X /= X.sum(axis=1, keepdims=True)
    A, E = np.zeros((2, len(names), len(names)))
    missing = []
    for k, a in enumerate(names):
        for m in range(k + 1, len(names)):
            if (a, names[m]) not in pairs:
                missing.append(f"{a}/{names[m]}")
                continue
            A_, B_ = pairs[a, names[m]]
            if A_ == 0.0:
                if B_ != 0.0:
                    raise ValueError(f"E-PPR78: invalid parameters (A=0, B={B_}) for {a}/{names[m]}")
                continue
            A[k, m] = A[m, k] = A_ * 1e6
            E[k, m] = E[m, k] = B_ / A_ - 1.0
    if missing:
        raise ValueError(f"E-PPR78: no interaction parameters for {', '.join(missing)}")
    return X, A, E


def _kij(components):
    """``kij(T)`` of the mixture as a function."""
    Tc = np.array([c.Tc for c in components], dtype=float)
    Pc = np.array([c.Pc for c in components], dtype=float)
    omega = np.array([c.acentric_factor for c in components], dtype=float)
    alpha = soave_alpha(_kappa("PR78", omega), Tc)
    X, A, E = _groups(components)
    root_ac, b = np.sqrt(PR.omega_a / Pc) * R * Tc, PR.omega_b * R * Tc / Pc

    def kij(T):
        if not (math.isfinite(T) and T > 0.0):
            raise ValueError(f"E-PPR78: temperature must be positive and finite [K] (got {T!r})")
        M = A * (298.15 / T) ** E
        XMX = X @ M @ X.T
        d = np.diag(XMX)
        groups = d[:, None] + d - 2.0 * XMX       # sum_kl (X_ik - X_jk)(X_il - X_jl) M_kl
        delta = root_ac * np.sqrt(alpha(T)) / b
        res = (-0.5 * groups - (delta[:, None] - delta) ** 2) / (2.0 * np.outer(delta, delta))
        if not np.all(np.isfinite(res)) or np.any(np.abs(res) > 1.0):
            warnings.warn(
                f"E-PPR78: predicted |kij| exceeds 1.0 at T = {T:.4g} K (max |kij| = {np.nanmax(np.abs(res)):.3g}); "
                "some group pairs have large temperature exponents and extrapolate poorly far from 298.15 K",
                RuntimeWarning,
                stacklevel=2,
            )
        return res
    return kij


def ppr78_kij(components: list, T: float) -> np.ndarray:
    """The binary interaction parameters ``kij`` that E-PPR78 predicts at ``T`` [K], for the 1978 form of
    Peng and Robinson's equation (:func:`~pvttool.pr78eos`).

    A few published group pairs (e.g. alkyne/alkene pairs such as ``('CH', 'C≡C')``) have large exponents
    ``|B/A - 1|`` and extrapolate poorly far from 298.15 K; a ``RuntimeWarning`` is emitted if ``|kij| > 1``.

    Returns
    -------
    np.ndarray, shape (n, n)

    Raises
    ------
    ValueError
        If ``T`` is not positive and finite, a component has no E-PPR78 groups, or a pair of groups has no
        published or valid parameters.
    """
    return _kij(components)(float(T))


def ppr78eos(
    mixture: Mixture,
    thermo: ThermoModel,
) -> tuple[float, float, np.ndarray, float, dict]:
    """The E-PPR78 equation of state: Peng-Robinson (1978) with predicted ``kij(T)``.

    The groups of 198 components of the database are filled in (``Component.unifac_groups["E-PPR78"]``, such
    as ``{"CH3": 2, "CH2": 1}`` for propane).  The mixing rule is its own; ``mixture.bip`` is not used.
    Some published group pairs (e.g. alkyne/alkene pairs with large ``|B/A - 1|``) extrapolate poorly far
    from 298.15 K; a ``RuntimeWarning`` is emitted when ``|kij| > 1``.

    Parameters
    ----------
    mixture : Mixture
    thermo : ThermoModel
        Its ``phase`` and switches are used.

    Returns
    -------
    z_liq, z_vap, fugacity, HR, props
        As :func:`~pvttool.preos`.

    Raises
    ------
    ValueError
        As :func:`ppr78_kij`, for a mixture.
    """
    Tc, _, omega = critical_constants(mixture)
    kij = _kij(mixture.components) if len(mixture.components) > 1 else None
    return evaluate(mixture, dataclasses.replace(thermo, mixing_rule=1), PR, soave_alpha(_kappa("PR78", omega), Tc), kij)
