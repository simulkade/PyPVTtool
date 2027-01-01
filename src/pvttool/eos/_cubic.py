"""The two-parameter cubic that PR, PR78, SRK and PSRK share.

``P = R T / (v - b) - a(T) / (v^2 + u b v + w b^2)``, with (u, w) = (2, -1) for Peng-Robinson and
(1, 0) for Soave-Redlich-Kwong.  An equation of state adds its critical constants, its alpha function
and the constants of its mixing rules; :func:`evaluate` does the rest.  The functions of ``Z``, ``A``
and ``B`` take numbers or arrays, and :mod:`pvttool.eos.pure` uses them too.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import numpy as np

from pvttool._constants import OMEGA_A_PR, OMEGA_A_SRK, OMEGA_B_PR, OMEGA_B_SRK, R
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._roots import select_z_roots
from pvttool.mixing_rules import mix_parameters

#: The keys of the residual properties. ``dP_dT`` is at constant volume, ``dP_dv`` at constant temperature.
PROPERTIES = ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv")

#: Temperature step [K] of the central differences of a(T).
_DT = 0.1


@dataclass(frozen=True)
class Cubic:
    """The constants of a cubic equation of state.

    ``mhv1`` and ``mhv2`` are the ``(q1, q2)`` of the modified Huron-Vidal mixing rules."""

    omega_a: float
    omega_b: float
    u: float
    w: float
    mhv1: tuple[float, float]
    mhv2: tuple[float, float]

    @property
    def s1(self) -> float:
        """The Huron-Vidal constant: :func:`attraction` at infinite pressure (v = b)."""
        return float(attraction(1.0, 1.0, self.u, self.w))


def attraction(Z, B, u, w):
    """``b`` times the integral of ``dv / (v^2 + u b v + w b^2)`` from v to infinity."""
    d = np.sqrt(u * u - 4.0 * w)
    return np.log((2.0 * Z + B * (u + d)) / (2.0 * Z + B * (u - d))) / d


PR = Cubic(OMEGA_A_PR, OMEGA_B_PR, 2.0, -1.0, mhv1=(-0.53, 0.0), mhv2=(-0.4347, -0.003654))
SRK = Cubic(OMEGA_A_SRK, OMEGA_B_SRK, 1.0, 0.0, mhv1=(-0.593, 0.0), mhv2=(-0.478, -0.0047))


def coefficients(A, B, u, w):
    """``c2, c1, c0`` of ``Z^3 + c2 Z^2 + c1 Z + c0 = 0``."""
    return (-(1.0 + B - u * B),
            A + w * B**2 - u * B - u * B**2,
            -(A * B + w * B**2 + w * B**3))


def polish(Z, c2, c1, c0):
    """A root improved by Newton's method.  At low reduced temperature the liquid root is of order
    B (1e-10 and smaller), which the eigenvalues give only to about 1e-16 absolute."""
    for _ in range(4):
        f = ((Z + c2) * Z + c1) * Z + c0
        df = (3.0 * Z + 2.0 * c2) * Z + c1
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = Z - np.where(df != 0, np.divide(f, df), 0.0)
    return Z


def ln_phi_pure(Z, A, B, u, w):
    """``ln phi`` of a pure fluid, which is also ``G_R / RT`` of a mixture."""
    return Z - 1.0 - np.log(Z - B) - A / B * attraction(Z, B, u, w)


def soave_alpha(m: np.ndarray, Tc: np.ndarray) -> Callable[[float], np.ndarray]:
    """Soave's alpha function, ``(1 + m (1 - sqrt(T / Tc)))^2``."""
    return lambda T: (1.0 + m * (1.0 - np.sqrt(T / Tc))) ** 2


def critical_constants(mixture: Mixture) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Tc`` [K], ``Pc`` [Pa] and acentric factor of each component."""
    return tuple(np.array([getattr(c, k) for c in mixture.components], dtype=float)
                 for k in ("Tc", "Pc", "acentric_factor"))


def evaluate(
    mixture: Mixture,
    thermo: ThermoModel,
    cubic: Cubic,
    alpha: Callable[[float], np.ndarray],
    kij: Callable[[float], np.ndarray] | None = None,
    volume_shift: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray, float, dict]:
    """Roots, fugacity coefficients and residual properties at the mixture's state.

    ``alpha(T)`` gives each component's ``a(T) / a(Tc)``.  The temperature derivatives of the
    mixture's ``a`` are central differences of the whole mixing rule, so they include ``kij(T)`` and
    any activity model.  ``kij(T)``, if given, takes the place of the ``kij`` of the mixture's ``bip``.
    ``volume_shift``, if given, is a per-component Péneloux translation ``c_i`` [m³/mol] subtracted
    from the molar volume (shifting ``Z``, ``ln phi_i`` by ``-c_i P / (R T)``, ``HR`` and ``GR`` by
    ``-c P``, and ``VR`` by ``-c``).
    The return value is that of :func:`pvttool.preos`.
    """
    T, p = mixture.temperature, mixture.pressure
    Tc, Pc, _ = critical_constants(mixture)
    u, w = cubic.u, cubic.w
    bi = cubic.omega_b * R * Tc / Pc
    ac = cubic.omega_a * (R * Tc) ** 2 / Pc
    Q = {3: cubic.mhv1, 4: cubic.mhv2, 6: cubic.mhv1, 7: cubic.mhv1}.get(thermo.mixing_rule, (0.0, 0.0))

    def mix(temperature):
        m = copy.copy(mixture)
        m.temperature = temperature
        return mix_parameters(m, thermo, ac * alpha(temperature), bi, cubic.s1, Q,
                              None if kij is None else kij(temperature))

    a, b, alpha_bar, b_bar = mix(T)
    A, B = a * p / (R * T) ** 2, b * p / (R * T)
    c = coefficients(A, B, u, w)
    z_liq, z_vap = select_z_roots(np.roots([1.0, *c]), B)
    if z_liq < z_vap:
        z = float(polish(z_liq, *c))
        z_liq = z if B < z < z_vap else z_liq
    Z = z_liq if thermo.phase == 1 else z_vap
    I = attraction(Z, B, u, w)

    if volume_shift is not None:
        ci = np.asarray(volume_shift, dtype=float)
        c_mix = float(np.asarray(mixture.mole_fraction, dtype=float) @ ci)
        dz = c_mix * p / (R * T)
        z_liq = z_liq - dz
        z_vap = z_vap - dz
    else:
        ci = None
        c_mix = 0.0

    fugacity = np.zeros(len(bi))
    if thermo.fugacity_switch == 1:
        fugacity = np.exp(b_bar / b * (Z - 1.0) - np.log(Z - B) - alpha_bar * I)
        if ci is not None:
            fugacity = fugacity * np.exp(-ci * p / (R * T))

    if thermo.residual_switch != 1:
        props = dict.fromkeys(PROPERTIES, float("nan"))
        return z_liq, z_vap, fugacity, props["HR"], props

    (a1, b1), (a2, b2) = mix(T + _DT)[:2], mix(T - _DT)[:2]
    da = (a1 - a2) / (2.0 * _DT)
    v = Z * R * T / p
    den = v**2 + u * b * v + w * b**2
    if b1 == b2 == b:
        d2a = (a1 - 2.0 * a + a2) / _DT**2
        HR = R * T * (Z - 1.0) + (T * da - a) / b * I
        SR = R * np.log(Z - B) + da / b * I
        Cv_R = T * d2a / b * I
        dPdT = R / (v - b) - da / den
    else:
        def ar_tv(temp, a_t, b_t):
            return -R * temp * np.log(1.0 - b_t / v) - (a_t / b_t) * attraction(v, b_t, u, w)

        ar0, ar1, ar2 = ar_tv(T, a, b), ar_tv(T + _DT, a1, b1), ar_tv(T - _DT, a2, b2)
        dar = (ar1 - ar2) / (2.0 * _DT)
        d2ar = (ar1 - 2.0 * ar0 + ar2) / _DT**2
        SR = -dar + R * np.log(Z)
        HR = ar0 - T * dar + R * T * (Z - 1.0)
        Cv_R = -T * d2ar
        db = (b1 - b2) / (2.0 * _DT)
        dPdT = (R / (v - b) + R * T * db / (v - b) ** 2
                - da / den + a * (u * v + 2.0 * w * b) * db / den**2)
    dPdv = -R * T / (v - b) ** 2 + a * (2.0 * v + u * b) / den**2
    VR = R * T * (Z - 1.0) / p
    if ci is not None:
        HR = HR - c_mix * p
        VR = VR - c_mix
    props = {"HR": HR, "SR": SR, "GR": HR - T * SR, "VR": VR,
             "Cp_R": Cv_R - T * dPdT**2 / dPdv - R, "Cv_R": Cv_R, "dP_dT": dPdT, "dP_dv": dPdv}
    return z_liq, z_vap, fugacity, HR, props
