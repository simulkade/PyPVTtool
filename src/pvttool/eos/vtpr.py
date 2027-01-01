"""Volume-Translated Peng-Robinson (VTPR) group-contribution equation of state.

VTPR (Ahlers and Gmehling 2001, 2002; Schmid and Gmehling 2012, 2016) is the
Peng-Robinson (1978) equation of state with

* the Twu (1991) alpha function and Péneloux-type volume translation
  (Pina-Martinez, Privat and Jaubert 2019; :attr:`~pvttool.Component.twu_pr`
  and :attr:`~pvttool.Component.volume_translation`, looked up by CAS via
  :func:`twu_pr`); without them, PR78's Soave alpha function and Yamada-Gunn
  volume shift at ``0.7 Tc`` (when ``Vc`` is known);
* the VTPR mixing rule (``mixing_rule = 7``, ``q1 = -0.53087``) with the
  combining rule ``b_ij = ((b_i^(3/4) + b_j^(3/4)) / 2)^(4/3)``;
* the residual-only modified UNIFAC (VTPR) gE model (no combinatorial part,
  reading each component's ``unifac_groups["VTPR"]``).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

from pvttool._constants import R
from pvttool._jet import Jet2
from pvttool.activity.unifac import (
    UnifacError,
    UnifacParameters,
    _ln_gamma_residual,
    _ln_gamma_residual_dT,
    _setup,
    unifac_parameters,
)
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, coefficients, critical_constants, evaluate, polish
from pvttool.eos._roots import select_z_roots
from pvttool.eos.pure import _kappa, saturation_pressure
from pvttool.volume import saturated_liquid_volume

#: VTPR's universal mixing-rule constant.
Q1_VTPR = -0.53087
_VTPR = dataclasses.replace(PR, mhv1=(Q1_VTPR, 0.0))
_DATA = Path(__file__).parent.parent / "data" / "vtpr_twu.json"

#: Components of the database that do not get the table's Twu constants automatically. With them,
#: PR+Twu's vapour pressure at 0.6 Tc (or where the database's correlation starts, if higher) is more
#: than 20 % off the database's, and further off than with PR78's Soave alpha function.
#: tests/test_database.py recomputes the list.
POOR_TWU_PR = frozenset({
    "100-21-0",    # Terephthalic Acid, +63 %
    "100-63-0",    # Phenylhydrazine, +24 %
    "101-81-5",    # Diphenylmethane, +32 %
    "107-15-3",    # Ethylenediamine, -34 %
    "120-61-6",    # Dimethyl Terephthalate, +31 %
    "123-96-6",    # 2-Octanol, -37 %
    "137-32-6",    # 2-Methyl-1-butanol, +38 %
    "141-82-2",    # Malonic Acid, +106 %
    "156-59-2",    # Cis-1,2-Dichloroethene, +24 %
    "16747-50-5",  # 1-Ethyl-1-Methylcyclopentane, -20 %
    "1678-92-8",   # Propylcyclohexane, +23 %
    "1678-93-9",   # Butylcyclohexane, +50 %
    "542-18-7",    # Chlorocyclohexane, +179 %
    "57-55-6",     # 1,2-Propylene glycol, +330 %
    "628-71-7",    # 1-Heptyne, -27 %
    "629-05-0",    # 1-Octyne, -24 %
    "7058-01-7",   # Sec-Butylcyclohexane, -24 %
    "75-25-2",     # Bromoform, +20 %
    "75-35-4",     # Vinylidene Chloride, -23 %
    "76-01-7",     # Pentachloroethane, +46 %
    "92-06-8",     # m-Terphenyl, -29 %
    "98-06-6",     # Tert-Butylbenzene, +30 %
})


@functools.lru_cache(maxsize=1)
def _twu_table() -> dict:
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)["constants"]


def twu_pr(cas: str) -> tuple[float, float, float, float] | None:
    """Twu PR alpha-function constants and volume translation ``(L, M, N, c)`` for ``cas``.

    ``c`` is in ``m³/mol``.  Returns ``None`` if ``cas`` is not in the table.
    This is the table as it is; database components in :data:`POOR_TWU_PR` do not load it
    automatically.
    """
    v = _twu_table().get(cas)
    return None if v is None else tuple(float(x) for x in v)


def _ideal(T, x, components, bip=None):
    """The gE model of a single component: none."""
    return 0.0, np.ones(len(x))


def _ideal_dT(T, x, components, bip=None):
    return Jet2(0.0, 0.0, 0.0), np.ones(len(x))


_ideal._dT = _ideal_dT


def _vtpr_alpha(components, Tc: np.ndarray, omega: np.ndarray):
    """Per-component Twu (1991) alpha where ``Component.twu_pr`` is set, else PR78 Soave alpha."""
    m = _kappa("PR78", omega)
    twu = [c.twu_pr for c in components]

    def alpha(T):
        Tr = T / Tc
        out = (1.0 + m * (1.0 - np.sqrt(Tr))) ** 2
        for i, params in enumerate(twu):
            if params is not None:
                L, M, N = params
                tr = Tr[i]
                out[i] = tr ** (N * (M - 1.0)) * np.exp(L * (1.0 - tr ** (N * M)))
        return out

    def alpha_dT(T: float) -> Jet2:
        Tr = T / Tc
        r = np.sqrt(Tr)
        u = 1.0 + m * (1.0 - r)
        u1 = -m * r / (2.0 * T)
        u2 = m * r / (4.0 * T * T)
        a0 = u * u
        a1 = 2.0 * u * u1
        a2 = 2.0 * (u1 * u1 + u * u2)
        for i, params in enumerate(twu):
            if params is not None:
                L, M, N = params
                tr = Tr[i]
                p = N * (M - 1.0)
                q = N * M
                trq = tr ** q
                val = tr ** p * np.exp(L * (1.0 - trq))
                f1 = (p - L * q * trq) / T
                f2 = (-p - L * q * (q - 1.0) * trq) / (T * T)
                a0[i] = val
                a1[i] = val * f1
                a2[i] = val * (f1 * f1 + f2)
        return Jet2(a0, a1, a2)

    alpha._dT = alpha_dT
    return alpha


@functools.lru_cache(maxsize=1024)
def _yg_shift(Tc: float, Pc: float, omega: float, Vc: float, twu: tuple | None) -> float:
    """Fallback volume translation [m³/mol] at ``0.7 Tc`` from Yamada-Gunn."""
    T7 = 0.7 * Tc
    v_yg = float(saturated_liquid_volume(Tc, omega, T7, Vc))
    if not (math.isfinite(v_yg) and v_yg > 0.0):
        return 0.0
    if twu is None:
        p_sat = float(saturation_pressure(Tc, Pc, omega, T7, eos="PR78"))
        b_i = PR.omega_b * R * Tc / Pc
        m = float(_kappa("PR78", np.array([omega]))[0])
        a_i = PR.omega_a * (R * Tc) ** 2 / Pc * (1.0 + m * (1.0 - math.sqrt(0.7))) ** 2
        A, B = a_i * p_sat / (R * T7) ** 2, b_i * p_sat / (R * T7)
        coefs = coefficients(A, B, PR.u, PR.w)
        zl, zv = select_z_roots(np.roots([1.0, *coefs]), B)
        if zl < zv:
            z = float(polish(zl, *coefs))
            zl = z if B < z < zv else zl
        return float(zl * R * T7 / p_sat - v_yg)

    from pvttool.classes.component import Component
    from pvttool.eos.psrk import eos_vapor_pressure

    L, M, N = twu
    comp = Component.from_critical("_tmp", Tc, Pc, omega, Vc=Vc)
    tc_arr = np.array([Tc])

    def alpha(T):
        tr = T / tc_arr
        return tr ** (N * (M - 1.0)) * np.exp(L * (1.0 - tr ** (N * M)))

    def pure_eos(mix, th):
        return evaluate(mix, th, _VTPR, alpha)

    th_pure = ThermoModel(eos=pure_eos, phase=1, fugacity_switch=0, residual_switch=0)
    p_sat = eos_vapor_pressure(comp, T7, th_pure)
    zl = pure_eos(Mixture([comp], T7, p_sat), th_pure)[0]
    return float(zl * R * T7 / p_sat - v_yg)


def _component_shifts(components) -> np.ndarray:
    shifts = np.zeros(len(components), dtype=float)
    for i, c in enumerate(components):
        vt = c.volume_translation
        if vt is not None and math.isfinite(vt):
            shifts[i] = float(vt)
        elif math.isfinite(c.Vc) and c.Vc > 0.0:
            twu = None if c.twu_pr is None else tuple(float(x) for x in c.twu_pr)
            shifts[i] = _yg_shift(float(c.Tc), float(c.Pc), float(c.acentric_factor), float(c.Vc), twu)
    return shifts


def vtpr_model(variant: "str | UnifacParameters" = "VTPR"):
    """Build a VTPR equation-of-state function for the given UNIFAC ``variant``.

    Only the residual part of the UNIFAC table is used (VTPR's ``b_ij`` combining rule
    already accounts for molecular size asymmetry).

    Parameters
    ----------
    variant : str or UnifacParameters
        UNIFAC parameter table (default ``"VTPR"``).

    Returns
    -------
    Callable
        EOS function with signature ``(mixture, thermo) -> (z_liq, z_vap, fugacity, HR, props)``.
    """
    p = unifac_parameters(variant)
    name = p.variant

    def ge_model(T: float, x: np.ndarray, components: list, bip=None) -> tuple[float, np.ndarray]:
        groups = []
        for c in components:
            g = (getattr(c, "unifac_groups", None) or {}).get(name)
            if not g:
                raise UnifacError(f"VTPR ({name}): component {c.name!r} has no groups for it "
                                  f"(Component.unifac_groups[{name!r}])")
            groups.append(g)
        x_arr = np.asarray(x, dtype=float)
        ln_g = _ln_gamma_residual(_setup(groups, p), float(T), x_arr)
        return float(x_arr @ ln_g), np.exp(ln_g)

    def ge_model_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[Jet2, np.ndarray]:
        groups = []
        for c in components:
            g = (getattr(c, "unifac_groups", None) or {}).get(name)
            if not g:
                raise UnifacError(f"VTPR ({name}): component {c.name!r} has no groups for it "
                                  f"(Component.unifac_groups[{name!r}])")
            groups.append(g)
        x_arr = np.asarray(x, dtype=float)
        ln0, ln1, ln2 = _ln_gamma_residual_dT(_setup(groups, p), float(T), x_arr)
        return Jet2(float(x_arr @ ln0), float(x_arr @ ln1), float(x_arr @ ln2)), np.exp(ln0)

    ge_model._dT = ge_model_dT

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> tuple[float, float, np.ndarray, float, dict]:
        """The VTPR equation of state (Peng-Robinson 1978 with Twu alpha, volume translation,
        and residual-only UNIFAC)."""
        th = dataclasses.replace(
            thermo,
            mixing_rule=7,
            activity_model=ge_model if len(mixture.components) > 1 else _ideal,
        )
        Tc, _, omega = critical_constants(mixture)
        shifts = _component_shifts(mixture.components)
        return evaluate(mixture, th, _VTPR, _vtpr_alpha(mixture.components, Tc, omega), volume_shift=shifts)

    eos.__name__ = f"vtpr_{name.lower().replace(' ', '_').replace('.', '_').replace('-', '_')}"
    eos.__doc__ = f"VTPR equation of state using residual UNIFAC variant {name!r}."
    eos.variant = name
    return eos


#: VTPR equation of state using the VTPR residual UNIFAC parameter table.
vtpreos = vtpr_model("VTPR")
