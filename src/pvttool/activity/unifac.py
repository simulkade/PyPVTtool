"""UNIFAC group-contribution activity coefficient model.

Variants (:data:`UNIFAC_VARIANTS`), each a table of subgroups and main-group
interaction parameters in ``data/unifac/`` (written by
``scripts/convert_unifac.py``, with its references):

* ``"UNIFAC"``: original UNIFAC (Fredenslund et al. 1975), vapour-liquid
  parameters (the public DDBST matrix, Hansen et al. 1991, Wittig et al. 2003);
* ``"UNIFAC-LLE"``: original UNIFAC, liquid-liquid parameters (Magnussen et
  al. 1981);
* ``"UNIFAC 2.0"``: original UNIFAC's groups, the matrix refitted and completed
  by machine learning (Hayer et al. 2025);
* ``"Dortmund"``: modified UNIFAC (Dortmund) (Weidlich and Gmehling 1987; the
  public matrix of Constantinescu and Gmehling 2016);
* ``"Dortmund 2.0"``: modified UNIFAC's groups, the matrix completed by machine
  learning (Hayer et al. 2025);
* ``"NIST"``: modified UNIFAC (NIST) (Kang et al. 2011, 2015), using the Dortmund
  combinatorial form and the NIST-evaluated parameter matrix;
* ``"VTPR"``: the residual-only modified UNIFAC table of the VTPR equation of
  state (Ahlers and Gmehling 2001, 2002; Schmid and Gmehling 2012, 2016);
* ``"PSRK"``: the gE model of the PSRK equation of state (Holderbaum and
  Gmehling 1991; Horstmann et al. 2005).

The original form (UNIFAC, LLE, 2.0, PSRK) has the Staverman-Guggenheim
combinatorial part; the Dortmund form (Dortmund, Dortmund 2.0, NIST) takes
``r^(3/4)`` in its volume fraction; the residual form (VTPR) omits the
combinatorial part entirely (subgroup ``R = 0``).  The residual part's
``Psi_mn = exp(-(a + b T + c T^2) / T)``, with ``b = c = 0`` in the original
and LLE tables.

A component's groups are a mapping ``{subgroup number: count}`` in its
variant's numbering (:func:`pvttool.groups.unifac_groups` gives them from a
SMILES string).  A solute at infinite dilution is a mole fraction of 0: the
expressions hold there (:func:`gamma_infinite`).

The combinatorial part does not depend on temperature and ``dPsi/dT`` is known, so the excess
enthalpies (:func:`unifac_excess_enthalpy`) are exact derivatives of the same expressions.
"""

from __future__ import annotations

import functools
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from pvttool._constants import R as R_GAS
from pvttool._jet import Jet2, jet_log

_DATA = Path(__file__).parent.parent / "data" / "unifac"

#: The variants, by name, with their parameter files.
UNIFAC_VARIANTS = {
    "UNIFAC": "unifac",
    "UNIFAC-LLE": "unifac_lle",
    "UNIFAC 2.0": "unifac_2",
    "Dortmund": "dortmund",
    "Dortmund 2.0": "dortmund_2",
    "NIST": "nist",
    "VTPR": "vtpr",
    "PSRK": "psrk",
}


class UnifacError(ValueError):
    """A mixture the variant cannot describe."""


class UnknownSubgroup(UnifacError):
    """A subgroup number the variant's table does not have."""


class MissingInteraction(UnifacError):
    """A pair of main groups with no interaction parameter in the table.

    Attributes
    ----------
    pairs : list[tuple[str, str]]
        The main groups' names, each pair once.
    """

    def __init__(self, variant: str, pairs: list[tuple[str, str]]):
        self.variant = variant
        self.pairs = pairs
        super().__init__(f"{variant}: no interaction parameters for "
                         + ", ".join(f"{a}/{b}" for a, b in pairs))


@dataclass(frozen=True)
class Subgroup:
    """A UNIFAC subgroup: its name, main group, volume ``R`` and area ``Q``."""

    number: int
    name: str
    main: int
    R: float
    Q: float


@dataclass(frozen=True)
class UnifacParameters:
    """A variant's parameter table.

    Attributes
    ----------
    variant : str
        The variant's name (a key of :data:`UNIFAC_VARIANTS`).
    form : str
        ``"original"``, ``"dortmund"``, or ``"residual"``.
    subgroups : dict[int, Subgroup]
    main_groups : dict[int, str]
        Main group names by number.
    interactions : dict[tuple[int, int], tuple[float, float, float]]
        ``(a, b, c)`` [K, -, 1/K] by ordered pair of main groups ``(m, n)``.
    references : tuple[str, ...]
    doc : str
    """

    variant: str
    form: str
    subgroups: dict
    main_groups: dict
    interactions: dict
    references: tuple
    doc: str

    def subgroup_by_name(self, name: str) -> Subgroup:
        """The subgroup called ``name`` (case and spaces ignored).

        Raises
        ------
        UnknownSubgroup
            If no subgroup has the name.
        UnifacError
            If several have it: ``CHO`` is both the aldehyde and the secondary ether in
            every table.  Take those by number, from ``subgroups``.
        """
        key = name.replace(" ", "").upper()
        found = [g for g in self.subgroups.values() if g.name.replace(" ", "").upper() == key]
        if not found:
            raise UnknownSubgroup(f"{self.variant}: no subgroup {name!r}")
        if len(found) > 1:
            raise UnifacError(f"{self.variant}: {name!r} is the name of several subgroups: "
                              + ", ".join(f"{g.number} (main group "
                                          f"{self.main_groups.get(g.main, g.main)})"
                                          for g in found))
        return found[0]


def unifac_parameters(variant: "str | UnifacParameters" = "UNIFAC") -> UnifacParameters:
    """The parameter table of ``variant``: a name (see :data:`UNIFAC_VARIANTS`), or a
    :class:`UnifacParameters` (an extended table, :func:`extend_parameters`), returned as
    it is.

    Raises
    ------
    KeyError
        If the variant is unknown.
    """
    if isinstance(variant, UnifacParameters):
        return variant
    return _table(variant)


def extend_parameters(
    base: "str | UnifacParameters",
    subgroups: Sequence[Subgroup] = (),
    main_groups: Mapping[int, str] | None = None,
    interactions: Mapping[tuple[int, int], tuple[float, float, float]] | None = None,
    variant: str | None = None,
) -> UnifacParameters:
    """A table extended by subgroups, main groups and interactions the base lacks.

    Every function that takes a ``variant`` takes the result.  A subgroup in a main group
    of the base uses that main group's interactions, so new subgroups of existing main
    groups need no new parameters.  New entries replace the base's where both exist.

    Parameters
    ----------
    base : str or UnifacParameters
        The table to extend.
    subgroups : sequence of Subgroup
        New subgroups (numbers the base does not use, or replacements).
    main_groups : mapping, optional
        New main groups, ``{number: name}``.
    interactions : mapping, optional
        ``{(m, n): (a, b, c)}`` for ordered pairs of main groups.
    variant : str, optional
        The new table's name (default: the base's name with " (extended)").
    """
    p = unifac_parameters(base)
    subs = dict(p.subgroups)
    subs.update({int(g.number): g for g in subgroups})
    mains = dict(p.main_groups)
    mains.update({int(k): v for k, v in (main_groups or {}).items()})
    inter = dict(p.interactions)
    inter.update({(int(m), int(n)): tuple(map(float, v))
                  for (m, n), v in (interactions or {}).items()})
    return UnifacParameters(variant=variant or f"{p.variant} (extended)", form=p.form,
                            subgroups=subs, main_groups=mains, interactions=inter,
                            references=p.references, doc=p.doc)


@functools.lru_cache(maxsize=None)
def _table(variant: str) -> UnifacParameters:
    """The parameter table of ``variant`` (see :data:`UNIFAC_VARIANTS`).

    Raises
    ------
    KeyError
        If the variant is unknown.
    """
    if variant not in UNIFAC_VARIANTS:
        raise KeyError(f"no UNIFAC variant {variant!r}; the variants are "
                       f"{', '.join(UNIFAC_VARIANTS)}")
    with open(_DATA / f"{UNIFAC_VARIANTS[variant]}.json", encoding="utf-8") as f:
        d = json.load(f)
    subgroups = {int(n): Subgroup(int(n), g["name"], g["main"], g["R"], g["Q"])
                 for n, g in d["subgroups"].items()}
    inter = {(int(m), int(n)): tuple(v)
             for m, row in d["interactions"].items() for n, v in row.items()}
    return UnifacParameters(variant=variant, form=d["form"], subgroups=subgroups,
                            main_groups={int(k): v for k, v in d["main_groups"].items()},
                            interactions=inter, references=tuple(d["references"]),
                            doc=d["doc"])


@dataclass(frozen=True)
class _Setup:
    """The arrays of a set of components under one variant."""

    nu: np.ndarray        # (n_components, n_groups) counts
    R: np.ndarray         # (n_groups,)
    Q: np.ndarray
    r: np.ndarray         # (n_components,)
    q: np.ndarray
    a: np.ndarray         # (n_groups, n_groups) interaction a, b, c by subgroup
    b: np.ndarray
    c: np.ndarray
    form: str


def component_groups(components: Sequence, variant: "str | UnifacParameters") -> list[Mapping[int, int]]:
    """Each component's subgroups for ``variant``: of a :class:`~pvttool.Component` its
    ``groups[variant]``; a mapping ``{subgroup number: count}`` is taken as it is."""
    name = unifac_parameters(variant).variant
    groups = []
    for c in components:
        g = c if isinstance(c, Mapping) else c.groups.get(name)
        if not g:
            raise UnifacError(f"{name}: component {getattr(c, 'name', c)!r} has no groups for it "
                              f"(Component.groups[{name!r}])")
        groups.append(g)
    return groups


def _setup(groups: Sequence[Mapping[int, int]], variant) -> _Setup:
    p = unifac_parameters(variant)
    for i, g in enumerate(groups):
        if not g:
            raise UnifacError(f"{p.variant}: component {i} has no subgroups")
        if any(v < 0 for v in g.values()):
            raise UnifacError(f"{p.variant}: component {i} has negative subgroup counts")
    numbers = sorted({int(k) for g in groups for k in g})
    unknown = [k for k in numbers if k not in p.subgroups]
    if unknown:
        raise UnknownSubgroup(f"{p.variant}: no subgroup {unknown}")
    sg = [p.subgroups[k] for k in numbers]
    nu = np.array([[float(g.get(k, 0)) for k in numbers] for g in groups])
    R = np.array([s.R for s in sg])
    Q = np.array([s.Q for s in sg])
    r, q = nu @ R, nu @ Q
    if np.any(q <= 0.0) or (p.form != "residual" and np.any(r <= 0.0)):
        if p.form == "residual":
            raise UnifacError(f"{p.variant}: every component must have positive surface area q")
        raise UnifacError(f"{p.variant}: every component must have positive volume r and area q")
    n = len(sg)
    a, b, c = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    missing = []
    for i, si in enumerate(sg):
        for j, sj in enumerate(sg):
            if si.main == sj.main:
                continue
            v = p.interactions.get((si.main, sj.main))
            if v is None:
                pair = tuple(sorted((p.main_groups.get(si.main, str(si.main)),
                                     p.main_groups.get(sj.main, str(sj.main)))))
                if pair not in missing:
                    missing.append(pair)
                continue
            a[i, j], b[i, j], c[i, j] = v
    if missing:
        raise MissingInteraction(p.variant, missing)
    return _Setup(nu=nu, R=R, Q=Q, r=r, q=q, a=a, b=b, c=c, form=p.form)


#: Bondi van der Waals segment volume [m³/mol] used in UNIFAC-FV.
_VDW_UNIT = 15.17e-6


def _ln_gamma_residual(s: _Setup, T: float, x: np.ndarray) -> np.ndarray:
    """Residual contribution to ``ln gamma``."""
    psi = _psi(s, T)

    def ln_Gamma(theta: np.ndarray) -> np.ndarray:
        S = theta @ psi                              # S[., k] = sum_m theta_m psi_mk
        return s.Q * (1.0 - np.log(S) - (theta / S) @ psi.T)

    return _residual(s, x, ln_Gamma)


def _ln_gamma_sg_res(s: _Setup, T: float, x: np.ndarray) -> np.ndarray:
    """Staverman-Guggenheim term plus UNIFAC residual (no Flory-Huggins term).

    Used by the Universal Mixing Rule (UMR), whose quadratic covolume already accounts
    for molecular size asymmetry.
    """
    V = s.r / (x @ s.r)[..., None]
    F = s.q / (x @ s.q)[..., None]
    ln_sg = -5.0 * s.q * (1.0 - V / F + np.log(V / F))
    return ln_sg + _ln_gamma_residual(s, T, x)


def _ln_gamma(s: _Setup, T: float, x: np.ndarray) -> np.ndarray:
    """ln gamma at the compositions ``x``, shape (..., n_components); the same shape."""
    if s.form == "residual":
        return _ln_gamma_residual(s, T, x)
    # Combinatorial part
    V = s.r / (x @ s.r)[..., None]
    F = s.q / (x @ s.q)[..., None]
    if s.form == "dortmund":
        r34 = s.r ** 0.75
        Vp = r34 / (x @ r34)[..., None]
        ln_c = 1.0 - Vp + np.log(Vp) - 5.0 * s.q * (1.0 - V / F + np.log(V / F))
    else:
        ln_c = 1.0 - V + np.log(V) - 5.0 * s.q * (1.0 - V / F + np.log(V / F))

    return ln_c + _ln_gamma_residual(s, T, x)


def _ln_gamma_dT(s: _Setup, T: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ln gamma``, ``d ln gamma / dT`` and ``d2 ln gamma / dT2`` at constant composition."""
    r0, r1, r2 = _ln_gamma_residual_dT(s, T, x)
    if s.form == "residual":
        return r0, r1, r2
    V = s.r / (x @ s.r)[..., None]
    F = s.q / (x @ s.q)[..., None]
    if s.form == "dortmund":
        r34 = s.r ** 0.75
        Vp = r34 / (x @ r34)[..., None]
        ln_c = 1.0 - Vp + np.log(Vp) - 5.0 * s.q * (1.0 - V / F + np.log(V / F))
    else:
        ln_c = 1.0 - V + np.log(V) - 5.0 * s.q * (1.0 - V / F + np.log(V / F))
    return ln_c + r0, r1, r2


def _ln_gamma_sg_res_dT(s: _Setup, T: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Staverman-Guggenheim term plus UNIFAC residual, with exact 1st and 2nd T derivatives."""
    V = s.r / (x @ s.r)[..., None]
    F = s.q / (x @ s.q)[..., None]
    ln_sg = -5.0 * s.q * (1.0 - V / F + np.log(V / F))
    r0, r1, r2 = _ln_gamma_residual_dT(s, T, x)
    return ln_sg + r0, r1, r2


def _dln_gamma_dT(s: _Setup, T: float, x: np.ndarray) -> np.ndarray:
    """d ln gamma / dT [1/K] at constant composition; shapes as in :func:`_ln_gamma`."""
    psi = _psi(s, T)
    dpsi = psi * (s.a / (T * T) - s.c)

    def dln_Gamma(theta: np.ndarray) -> np.ndarray:
        S = theta @ psi
        dln_S = (theta @ dpsi) / S
        return -s.Q * (dln_S + (theta / S) @ dpsi.T - (theta / S * dln_S) @ psi.T)

    return _residual(s, x, dln_Gamma)


def _ln_gamma_residual_dT(s: _Setup, T: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residual ``ln gamma`` and its first two temperature derivatives in one pass."""
    psi0, psi1, psi2 = _psi_dT(s, T)

    def ln_Gamma_dT(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        S0 = theta @ psi0
        S1 = theta @ psi1
        S2 = theta @ psi2
        lnS1 = S1 / S0
        lnS2 = S2 / S0 - lnS1 * lnS1
        w0 = theta / S0
        w1 = -w0 * lnS1
        w2 = w0 * (lnS1 * lnS1 - lnS2)
        g0 = s.Q * (1.0 - np.log(S0) - w0 @ psi0.T)
        g1 = -s.Q * (lnS1 + w1 @ psi0.T + w0 @ psi1.T)
        g2 = -s.Q * (lnS2 + w2 @ psi0.T + 2.0 * (w1 @ psi1.T) + w0 @ psi2.T)
        return g0, g1, g2

    def theta_of(X):
        t = X * s.Q
        return t / t.sum(axis=-1, keepdims=True)

    m0, m1, m2 = ln_Gamma_dT(theta_of(x @ s.nu))
    p0, p1, p2 = ln_Gamma_dT(theta_of(s.nu))
    return (
        (s.nu * (m0[..., None, :] - p0)).sum(axis=-1),
        (s.nu * (m1[..., None, :] - p1)).sum(axis=-1),
        (s.nu * (m2[..., None, :] - p2)).sum(axis=-1),
    )


def _psi_dT(s: _Setup, T: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Psi``, ``dPsi/dT`` and ``d2Psi/dT2`` between subgroups."""
    psi = _psi(s, T)
    u1 = s.a / (T * T) - s.c
    u2 = -2.0 * s.a / (T * T * T)
    return psi, psi * u1, psi * (u2 + u1 * u1)


def _psi(s: _Setup, T: float) -> np.ndarray:
    """Psi[m, n] between subgroups, by their main groups."""
    if not (np.isfinite(T) and T > 0.0):
        raise ValueError(f"UNIFAC: temperature must be positive and finite [K] (got {T!r})")
    return np.exp(-(s.a + s.b * T + s.c * T * T) / T)


def _residual(s: _Setup, x: np.ndarray, of_group) -> np.ndarray:
    """Each component's sum over its groups of ``of_group`` in the mixture less that in the
    pure component.  ``of_group`` takes group surface fractions (rows: mixtures)."""
    def theta(X):
        t = X * s.Q
        return t / t.sum(axis=-1, keepdims=True)

    in_mix, in_pure = of_group(theta(x @ s.nu)), of_group(theta(s.nu))
    return (s.nu * (in_mix[..., None, :] - in_pure)).sum(axis=-1)


def unifac_gammas(
    T: float,
    x: Sequence[float],
    groups: Sequence[Mapping[int, int]],
    variant: str = "UNIFAC",
) -> tuple[float, np.ndarray]:
    """Activity coefficients by UNIFAC.

    Parameters
    ----------
    T : float
        Temperature [K].
    x : sequence of float, shape (n,)
        Mole fractions (a component at infinite dilution has 0).
    groups : sequence of mapping
        Each component's subgroups, ``{subgroup number: count}``, in the
        variant's numbering.
    variant : str
        One of :data:`UNIFAC_VARIANTS`.

    Returns
    -------
    g_ert : float
        Excess Gibbs energy over RT [-].
    gamma : np.ndarray, shape (n,)
        Activity coefficients.

    Raises
    ------
    UnknownSubgroup, MissingInteraction
        If the variant's table cannot describe the mixture.
    """
    x = np.asarray(x, dtype=float)
    ln_g = _ln_gamma(_setup(groups, variant), float(T), x)
    return float(x @ ln_g), np.exp(ln_g)


def gamma_infinite(
    T: float,
    solute: Mapping[int, int],
    solvent: Sequence[Mapping[int, int]],
    x_solvent: Sequence[float] | None = None,
    variant: str = "UNIFAC",
) -> float:
    """The activity coefficient of ``solute`` at infinite dilution in a
    solvent of one or more components.

    Parameters
    ----------
    T : float
        Temperature [K].
    solute : mapping
        The solute's subgroups.
    solvent : sequence of mapping
        The solvent's components' subgroups.
    x_solvent : sequence of float, optional
        The solvent's composition (default: a single component; required for
        more than one).  It is normalised.
    variant : str
        One of :data:`UNIFAC_VARIANTS`.

    Returns
    -------
    float
        ``gamma_inf`` of the solute [-] (mole-fraction scale, the pure liquid
        as reference).
    """
    x = _dilute("gamma_infinite", solvent, x_solvent)
    _, g = unifac_gammas(T, x, [solute, *solvent], variant)
    return float(g[0])


def _dilute(name, solvent, x_solvent) -> np.ndarray:
    """The composition of a solute at infinite dilution and its solvent, for the function
    ``name``."""
    if x_solvent is None:
        if len(solvent) != 1:
            raise ValueError(f"{name}: give x_solvent for a mixed solvent")
        x_solvent = [1.0]
    xs = np.asarray(x_solvent, dtype=float)
    return np.concatenate([[0.0], xs / xs.sum()])


def gamma_infinite_many(
    T: float,
    solutes: Sequence[Mapping[int, int] | object | None],
    solvent: Sequence[Mapping[int, int] | object],
    x_solvent: Sequence[Sequence[float]] | Sequence[float] | None = None,
    variant: "str | UnifacParameters | Callable | object" = "UNIFAC",
    *,
    P: float = 101325.0,
    bip=None,
) -> tuple[np.ndarray, list[str | None]]:
    """``gamma_inf`` of many solutes, each in one or more compositions of the
    same solvent.

    One table set-up per solute serves every composition, so water, wet
    octanol and dry octanol cost one call: ``solvent = [water, octanol]``,
    ``x_solvent = [[1, 0], [0.275, 0.725], [0, 1]]``.

    Accepts a UNIFAC variant string / :class:`UnifacParameters`, any callable
    activity model ``(T, x, components, bip) -> (g_ert, gamma)``, or a
    :class:`~pvttool.ThermoModel` (any EOS; for :func:`~pvttool.gamma_phi`
    its ``activity_model`` is evaluated directly).

    Parameters
    ----------
    T : float
        Temperature [K].
    solutes : sequence of mapping, Component, or None
        Each solute's subgroups or :class:`~pvttool.Component`; ``None`` gives NaN.
    solvent : sequence of mapping or Component
        The solvent's components or subgroups.
    x_solvent : array_like, shape (n_compositions, n_solvent) or (n_solvent,)
        The solvent compositions (each row normalised).  Default: one
        component, pure.
    variant : str, UnifacParameters, callable, or ThermoModel
        Model used to evaluate infinite-dilution activity coefficients.
    P : float, optional
        Pressure [Pa] used when ``variant`` is an EOS ``ThermoModel`` (default: ``101325.0``).
        The solute's reference state is its pure liquid at ``P``, or at its vapour pressure if that
        is higher.  A solvent that is no liquid at ``P`` is an error.
    bip : BIP or sequence of BIP, optional
        Binary interaction parameters for callable activity models or EOS models.
        May be a single :class:`~pvttool.BIP` shared across solutes or a sequence
        of length ``len(solutes)``.

    Returns
    -------
    gamma : np.ndarray, shape (n_solutes, n_compositions)
        NaN where the model cannot describe the solute.
    errors : list of str or None
        Per solute, why it has no value (``"no groups"``, ``"no solute"``, or the
        exception's class and message), or None.
    """
    from pvttool.classes.thermo_model import ThermoModel

    T_f = float(T)
    if not (np.isfinite(T_f) and T_f > 0.0):
        raise ValueError(f"gamma_infinite_many: temperature must be positive and finite [K] (got {T!r})")

    solv_list = list(solvent)
    if x_solvent is None:
        if len(solv_list) != 1:
            raise ValueError("gamma_infinite_many: give x_solvent for a mixed solvent")
        x_solvent = [[1.0]]
    xs = np.atleast_2d(np.asarray(x_solvent, dtype=float))
    if xs.shape[1] != len(solv_list):
        raise ValueError("gamma_infinite_many: x_solvent needs a column per solvent component")
    xs = xs / xs.sum(axis=1, keepdims=True)
    x = np.hstack([np.zeros((xs.shape[0], 1)), xs])

    def _bip_for(i: int):
        if isinstance(bip, Sequence) and not isinstance(bip, (str, bytes)):
            if len(bip) != len(solutes):
                raise ValueError("gamma_infinite_many: per-solute bip sequence must match len(solutes)")
            return bip[i]
        return bip

    if isinstance(variant, ThermoModel):
        from pvttool.eos.gamma_phi import gamma_phi

        if variant.eos is gamma_phi:
            return gamma_infinite_many(T_f, solutes, solv_list, xs, variant.activity_model, P=P, bip=bip)

        from pvttool.classes.mixture import Mixture
        from pvttool.eos.properties import _liquid_result, _pure_liquid_result

        P_f = float(P)
        out = np.full((len(solutes), xs.shape[0]), np.nan)
        errors: list[str | None] = [None] * len(solutes)
        for i, solute in enumerate(solutes):
            if solute is None:
                errors[i] = "no solute"
                continue
            try:
                tc = float(getattr(solute, "Tc", math.nan))
                if math.isfinite(tc) and T_f >= tc:
                    raise ValueError(
                        f"{getattr(solute, 'name', solute)!r} is above its critical temperature "
                        f"({tc:.5g} K) at {T_f:.5g} K"
                    )
                bip_i = _bip_for(i)
                pure, P_pure = _pure_liquid_result(solute, T_f, P_f, variant)
                f_pure = float(pure.fugacity[0]) * P_pure
                if not (math.isfinite(f_pure) and f_pure > 0.0):
                    raise ValueError("non-finite or non-positive pure-liquid fugacity")
                comps_i = [solute, *solv_list]
                vals = np.empty(xs.shape[0], dtype=float)
                for j, x_row in enumerate(x):
                    mix = Mixture(comps_i, T_f, P_f, x_row, bip=bip_i)
                    vals[j] = float(_liquid_result(mix, variant).fugacity[0]) * P_f / f_pure
                out[i] = vals
            except (UnifacError, ValueError, KeyError, ZeroDivisionError) as e:
                errors[i] = f"{type(e).__name__}: {e}"
        return out, errors

    if callable(variant):
        out = np.full((len(solutes), xs.shape[0]), np.nan)
        errors = [None] * len(solutes)
        for i, solute in enumerate(solutes):
            if solute is None:
                errors[i] = "no solute"
                continue
            try:
                bip_i = _bip_for(i)
                comps_i = [solute, *solv_list]
                vals = np.empty(xs.shape[0], dtype=float)
                for j, x_row in enumerate(x):
                    vals[j] = float(variant(T_f, x_row, comps_i, bip_i)[1][0])
                out[i] = vals
            except (UnifacError, ValueError, KeyError, ZeroDivisionError) as e:
                errors[i] = f"{type(e).__name__}: {e}"
        return out, errors

    solv_groups = component_groups(solv_list, variant)
    out = np.full((len(solutes), xs.shape[0]), np.nan)
    errors = [None] * len(solutes)
    for i, solute in enumerate(solutes):
        if solute is None or (isinstance(solute, Mapping) and not solute):
            errors[i] = "no groups"
            continue
        try:
            sol_g = component_groups([solute], variant)[0]
            s = _setup([sol_g, *solv_groups], variant)
        except UnifacError as e:
            errors[i] = f"{type(e).__name__}: {e}"
            continue
        out[i] = np.exp(_ln_gamma(s, T_f, x))[:, 0]
    return out, errors


def _infinite_many(name, prop, T, solutes, solvent, x_solvent, variant):
    """``prop(setup, T, x)`` of each solute at infinite dilution, for the function ``name``."""
    T = float(T)
    if not (np.isfinite(T) and T > 0.0):
        raise ValueError(f"UNIFAC: temperature must be positive and finite [K] (got {T!r})")
    if x_solvent is None:
        if len(solvent) != 1:
            raise ValueError(f"{name}: give x_solvent for a mixed solvent")
        x_solvent = [[1.0]]
    xs = np.atleast_2d(np.asarray(x_solvent, dtype=float))
    if xs.shape[1] != len(solvent):
        raise ValueError(f"{name}: x_solvent needs a column per solvent component")
    xs = xs / xs.sum(axis=1, keepdims=True)
    x = np.hstack([np.zeros((xs.shape[0], 1)), xs])
    out = np.full((len(solutes), xs.shape[0]), np.nan)
    errors: list[str | None] = [None] * len(solutes)
    for i, solute in enumerate(solutes):
        if not solute:
            errors[i] = "no groups"
            continue
        try:
            s = _setup([solute, *solvent], variant)
        except UnifacError as e:
            errors[i] = f"{type(e).__name__}: {e}"
            continue
        out[i] = prop(s, T, x)[:, 0]
    return out, errors


def unifac_excess_enthalpy(
    T: float,
    x: Sequence[float],
    groups: Sequence[Mapping[int, int]],
    variant: "str | UnifacParameters" = "UNIFAC",
) -> tuple[float, np.ndarray]:
    """Excess enthalpy by UNIFAC, from the exact temperature derivative of ln gamma.

    The derivative is exact, the model is not.  Use ``"Dortmund"`` or ``"Dortmund 2.0"``, whose
    interactions depend on temperature; the other tables can give the wrong sign (ethanol in
    water: measured about -10 kJ/mol, Dortmund -3.7, UNIFAC +1.4).

    Parameters
    ----------
    T, x, groups, variant
        As in :func:`unifac_gammas`.

    Returns
    -------
    h_excess : float
        Excess enthalpy (the enthalpy of mixing) [J/mol].
    h_partial : np.ndarray, shape (n,)
        Partial molar excess enthalpies, ``-R T^2 dln(gamma_i)/dT`` [J/mol].

    Raises
    ------
    UnknownSubgroup, MissingInteraction
        If the variant's table cannot describe the mixture.
    """
    x, T = np.asarray(x, dtype=float), float(T)
    h = _h_partial(_setup(groups, variant), T, x)
    return float(x @ h), h


def _h_partial(s: _Setup, T: float, x: np.ndarray) -> np.ndarray:
    return -R_GAS * T * T * _dln_gamma_dT(s, T, x)


def excess_enthalpy_infinite(
    T: float,
    solute: Mapping[int, int],
    solvent: Sequence[Mapping[int, int]],
    x_solvent: Sequence[float] | None = None,
    variant: "str | UnifacParameters" = "UNIFAC",
) -> float:
    """The partial molar excess enthalpy [J/mol] of ``solute`` at infinite dilution: the
    enthalpy of dissolving the pure liquid solute in the solvent.

    The enthalpy of transfer from solvent a to b is the value in b less that in a; from a
    solvent to the gas, the solute's enthalpy of vaporisation less the value in the solvent.
    See :func:`unifac_excess_enthalpy` for the choice of table.

    Parameters
    ----------
    T, solute, solvent, x_solvent, variant
        As in :func:`gamma_infinite`.
    """
    x = _dilute("excess_enthalpy_infinite", solvent, x_solvent)
    return float(unifac_excess_enthalpy(T, x, [solute, *solvent], variant)[1][0])


def excess_enthalpy_infinite_many(
    T: float,
    solutes: Sequence[Mapping[int, int] | None],
    solvent: Sequence[Mapping[int, int]],
    x_solvent: Sequence[Sequence[float]] | Sequence[float] | None = None,
    variant: "str | UnifacParameters" = "UNIFAC",
) -> tuple[np.ndarray, list[str | None]]:
    """:func:`excess_enthalpy_infinite` [J/mol] of many solutes, each in one or more
    compositions of the same solvent.  Arguments and result are those of
    :func:`gamma_infinite_many`.
    """
    return _infinite_many("excess_enthalpy_infinite_many", _h_partial,
                          T, solutes, solvent, x_solvent, variant)


def unifac_model(variant: "str | UnifacParameters" = "UNIFAC"):
    """An activity model for :class:`~pvttool.ThermoModel` (signature
    ``(T, x, components, bip) -> (g_ert, gamma)``) by the UNIFAC ``variant``.

    It reads each component's ``groups[name]`` (its subgroups in the variant's
    numbering), where ``name`` is the variant's name: for an extended table
    (:func:`extend_parameters`) the table's own ``variant``.  The binary interaction
    parameters are not used.
    """
    p = unifac_parameters(variant)
    name = p.variant

    def model(T: float, x: np.ndarray, components: list, bip=None) -> tuple[float, np.ndarray]:
        return unifac_gammas(T, x, component_groups(components, p), p)

    def model_ln_gamma_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        return _ln_gamma_dT(_setup(component_groups(components, p), p), float(T), x_arr)

    def model_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[Jet2, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        ln0, ln1, ln2 = model_ln_gamma_dT(T, x_arr, components, bip)
        return Jet2(float(x_arr @ ln0), float(x_arr @ ln1), float(x_arr @ ln2)), np.exp(ln0)

    model.__name__ = f"unifac_{UNIFAC_VARIANTS.get(name, name)}"
    model.__doc__ = f"UNIFAC ({name}) activity model."
    model.variant = name
    model._dT = model_dT
    model._ln_gamma_dT = model_ln_gamma_dT
    return model


#: The original UNIFAC as an activity model.
unifac = unifac_model("UNIFAC")
#: The modified UNIFAC (Dortmund) as an activity model.
unifac_dortmund = unifac_model("Dortmund")
#: The modified UNIFAC (NIST) as an activity model.
unifac_nist = unifac_model("NIST")
#: The PSRK equation of state's UNIFAC as an activity model.
unifac_psrk = unifac_model("PSRK")


def _fv_parameters(variant: "str | UnifacParameters") -> UnifacParameters:
    """The table of ``variant``, if its subgroup volumes ``R`` are van der Waals volumes."""
    p = unifac_parameters(variant)
    if p.form != "original":
        raise UnifacError(
            f"{p.variant}: UNIFAC-FV requires subgroup volumes R that are van der Waals volumes; those of this table are "
            + ("zero (residual-only)" if p.form == "residual" else "fitted")
            + '. Use "UNIFAC", "UNIFAC-LLE", "UNIFAC 2.0" or "PSRK"'
        )
    return p


def _warn_if_aqueous_fv(groups: Sequence[Mapping[int, int]], p: UnifacParameters, stacklevel: int = 3) -> None:
    """Warn when an aqueous mixture is evaluated with Elbro entropic UNIFAC-FV."""
    if len(groups) > 1 and any(
        count > 0 and k in p.subgroups and p.subgroups[k].name.upper() == "H2O"
        for g in groups for k, count in g.items()
    ):
        warnings.warn(
            f"{p.variant} (FV): Elbro entropic UNIFAC-FV replaces the entire Staverman-Guggenheim "
            "combinatorial term and is intended for non-aqueous asymmetric / hydrocarbon / polymer "
            "mixtures; it can be unreliable for aqueous mixtures and aqueous partitioning.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def unifac_fv_gammas(
    T: float,
    x: Sequence[float],
    groups: Sequence[Mapping[int, int]],
    volumes: Sequence[float],
    variant: "str | UnifacParameters" = "UNIFAC",
) -> tuple[float, np.ndarray]:
    """Activity coefficients by entropic free-volume UNIFAC (Elbro, Fredenslund and Rasmussen 1990).

    Replaces the entire Staverman-Guggenheim combinatorial term (both Flory-Huggins and
    Staverman-Guggenheim) with one based on each component's free volume
    ``v_i - 15.17e-6 * r_i`` [m³/mol], keeping the standard UNIFAC residual part.  This form is
    intended for non-aqueous asymmetric, hydrocarbon, and polymer mixtures — not aqueous mixtures
    or aqueous environmental partitioning.  Emits a ``RuntimeWarning`` when water is present in a
    mixture.

    Parameters
    ----------
    T : float
        Temperature [K].
    x : sequence of float, shape (n,)
        Mole fractions.
    groups : sequence of mapping
        Each component's subgroups, ``{subgroup number: count}``.
    volumes : sequence of float, shape (n,)
        Liquid molar volumes [m³/mol] at ``T``.
    variant : str or UnifacParameters
        ``"UNIFAC"``, ``"UNIFAC-LLE"``, ``"UNIFAC 2.0"``, ``"PSRK"``, or a table extended from one of
        them.  The ``R`` of the modified tables (Dortmund, NIST) are fitted, not van der Waals volumes.

    Returns
    -------
    g_ert : float
        Excess Gibbs energy over RT [-].
    gamma : np.ndarray, shape (n,)
        Activity coefficients.

    Raises
    ------
    ValueError
        If ``T`` or ``volumes`` are invalid.
    UnifacError
        If any component's liquid molar volume is not greater than its van der Waals volume, or the
        table's ``R`` are not van der Waals volumes.
    """
    p = _fv_parameters(variant)
    x = np.asarray(x, dtype=float)
    vol = np.asarray(volumes, dtype=float)
    if vol.ndim != 1 or len(vol) != len(groups):
        raise ValueError(f"UNIFAC-FV: expected {len(groups)} molar volumes (got shape {vol.shape})")
    if not np.all(np.isfinite(vol) & (vol > 0.0)):
        raise ValueError("UNIFAC-FV: molar volumes must be positive and finite [m³/mol]")
    s = _setup(groups, p)
    _warn_if_aqueous_fv(groups, p)
    v_vdw = _VDW_UNIT * s.r
    v_fv = vol - v_vdw
    bad = np.flatnonzero(v_fv <= 0.0)
    if len(bad):
        detail = ", ".join(
            f"component {i} (v={vol[i]:.4g} <= v_vdw={v_vdw[i]:.4g} m³/mol)" for i in bad
        )
        raise UnifacError(f"{p.variant} (FV): non-positive free volume for {detail}")
    V_fv = v_fv / (x @ v_fv)[..., None]
    ln_c_fv = 1.0 - V_fv + np.log(V_fv)
    ln_g = ln_c_fv + _ln_gamma_residual(s, float(T), x)
    return float(x @ ln_g), np.exp(ln_g)


def unifac_fv_model(variant: "str | UnifacParameters" = "UNIFAC"):
    """An entropic free-volume UNIFAC activity model for :class:`~pvttool.ThermoModel`.

    Reads each component's ``groups[name]`` and estimates pure liquid molar volumes at ``T``
    with :func:`~pvttool.saturated_liquid_volume`.  ``variant`` is as for :func:`unifac_fv_gammas`.
    Because Elbro entropic UNIFAC-FV replaces the entire Staverman-Guggenheim combinatorial term,
    it is intended for non-aqueous asymmetric, hydrocarbon, and polymer mixtures — not aqueous
    mixtures or aqueous environmental partitioning.
    """
    from pvttool.volume import _group_liquid_volume_jet, group_liquid_volume, saturated_liquid_volume

    p = _fv_parameters(variant)
    name = p.variant

    def model(T: float, x: np.ndarray, components: list, bip=None) -> tuple[float, np.ndarray]:
        groups = []
        volumes = []
        for c in components:
            g = (getattr(c, "groups", None) or {}).get(name)
            if not g:
                raise UnifacError(f"{name} (FV): component {c.name!r} has no groups for it "
                                  f"(Component.groups[{name!r}])")
            v = float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc))
            if not (np.isfinite(v) and v > 0.0):
                v = float(group_liquid_volume(g, T, variant=p))
            if not (np.isfinite(v) and v > 0.0):
                raise UnifacError(f"{name} (FV): cannot compute saturated liquid volume for {c.name!r} at T={T!r} K")
            groups.append(g)
            volumes.append(v)
        return unifac_fv_gammas(T, x, groups, volumes, p)

    def model_ln_gamma_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T_f = float(T)
        if not (np.isfinite(T_f) and T_f > 0.0):
            raise ValueError(f"UNIFAC: temperature must be positive and finite [K] (got {T!r})")
        groups = []
        v0_list, v1_list, v2_list = [], [], []
        for c in components:
            g = (getattr(c, "groups", None) or {}).get(name)
            if not g:
                raise UnifacError(f"{name} (FV): component {c.name!r} has no groups for it "
                                  f"(Component.groups[{name!r}])")
            tc, w, vc = float(c.Tc), float(c.acentric_factor), float(c.Vc)
            z = 0.29056 - 0.08775 * w
            if np.isfinite(tc) and np.isfinite(vc) and vc > 0.0 and T_f < tc and np.isfinite(z) and z > 0.0:
                tau = 1.0 - T_f / tc
                e = tau ** (2.0 / 7.0)
                e1 = -(2.0 / 7.0) / tc * tau ** (-5.0 / 7.0)
                e2 = -(10.0 / 49.0) / (tc * tc) * tau ** (-12.0 / 7.0)
                lnz = math.log(z)
                v0 = vc * (z ** e)
                v1 = v0 * lnz * e1
                v2 = v0 * (lnz * e2 + (lnz * e1) ** 2)
            else:
                vj = _group_liquid_volume_jet(g, T_f, variant=p)
                if vj is None or not (np.isfinite(vj.v) and vj.v > 0.0):
                    raise UnifacError(
                        f"{name} (FV): cannot compute saturated liquid volume for {c.name!r} at T={T!r} K"
                    )
                v0, v1, v2 = float(vj.v), float(vj.d1), float(vj.d2)
            groups.append(g)
            v0_list.append(v0)
            v1_list.append(v1)
            v2_list.append(v2)
        x_arr = np.asarray(x, dtype=float)
        s = _setup(groups, p)
        _warn_if_aqueous_fv(groups, p)
        v_vdw = _VDW_UNIT * s.r
        v_fv = Jet2(np.array(v0_list) - v_vdw, np.array(v1_list), np.array(v2_list))
        bad = np.flatnonzero(v_fv.v <= 0.0)
        if len(bad):
            detail = ", ".join(
                f"component {i} (v={v0_list[i]:.4g} <= v_vdw={v_vdw[i]:.4g} m³/mol)" for i in bad
            )
            raise UnifacError(f"{name} (FV): non-positive free volume for {detail}")
        denom = (x_arr @ v_fv).as_float()
        V_fv = v_fv / denom
        ln_c = 1.0 - V_fv + jet_log(V_fv)
        r0, r1, r2 = _ln_gamma_residual_dT(s, T_f, x_arr)
        return ln_c.v + r0, ln_c.d1 + r1, ln_c.d2 + r2

    def model_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[Jet2, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        ln0, ln1, ln2 = model_ln_gamma_dT(T, x_arr, components, bip)
        return Jet2(float(x_arr @ ln0), float(x_arr @ ln1), float(x_arr @ ln2)), np.exp(ln0)

    model.__name__ = f"unifac_fv_{UNIFAC_VARIANTS.get(name, name)}"
    model.__doc__ = f"Entropic free-volume UNIFAC ({name}) activity model."
    model.variant = name
    model._dT = model_dT
    model._ln_gamma_dT = model_ln_gamma_dT
    return model


#: Entropic free-volume UNIFAC (original table) as an activity model.
unifac_fv = unifac_fv_model("UNIFAC")
