"""A mixture's fugacity coefficients, as the stability, flash and saturation routines need them."""

from __future__ import annotations

import copy

import numpy as np

from pvttool._constants import R
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._roots import DensityRootError
from pvttool.eos.gamma_phi import VapourPressureError

LIQUID, VAPOR, STABLE = "liquid", "vapor", "stable"

#: Step of the central differences in ln n, ln T and ln P.
_H = 1e-5


class Fluid:
    """``ln phi`` of the components present in the feed, at any composition, T and P.

    Components with a mole fraction of zero are left out of every vector here; :meth:`full` puts
    them back.  A phase is ``LIQUID`` (the smallest root of the equation of state), ``VAPOR`` (the
    largest) or ``STABLE`` (the one with the lower Gibbs energy).
    """

    def __init__(self, mixture: Mixture, thermo: ThermoModel):
        z = np.asarray(mixture.mole_fraction, dtype=float)
        self.active = z > 0
        self.z = z[self.active] / z[self.active].sum()
        self.ln_z = np.log(self.z)
        self.n = len(self.z)
        self.T, self.P = float(mixture.temperature), float(mixture.pressure)
        self.mixture = copy.copy(mixture)
        self._thermo = {}
        for phase in (LIQUID, VAPOR):
            th = copy.copy(thermo)
            th.phase, th.compute_fugacity, th.compute_residuals = phase, True, False
            self._thermo[phase] = th
        comps = [c for c, a in zip(mixture.components, self.active) if a]
        self.components = comps
        self.Tc = np.array([c.Tc for c in comps], dtype=float)
        self.Pc = np.array([c.Pc for c in comps], dtype=float)
        self.wilson = 5.37 * (1.0 + np.array([c.acentric_factor for c in comps], dtype=float))
        self._eos = thermo.eos
        self._estimated_crit = np.zeros(self.n, dtype=bool)
        if hasattr(thermo.eos, "_estimate_critical"):
            for i, c in enumerate(comps):
                if not (np.isfinite(self.Tc[i]) and np.isfinite(self.Pc[i]) and np.isfinite(self.wilson[i])):
                    tc_e, pc_e, w_e = thermo.eos._estimate_critical(c)
                    self.Tc[i] = tc_e
                    self.Pc[i] = pc_e
                    self.wilson[i] = 5.37 * (1.0 + w_e)
                    self._estimated_crit[i] = True

    def full(self, values: np.ndarray) -> np.ndarray:
        """``values`` with zeros for the components that are absent."""
        out = np.zeros(len(self.active))
        out[self.active] = values
        return out

    def ln_k_wilson(self, T: float | None = None, P: float | None = None) -> np.ndarray:
        """Wilson's ``ln K``."""
        T, P = T or self.T, P or self.P
        ln_K = np.log(self.Pc / P) + self.wilson * (1.0 - self.Tc / T)
        if np.any(self._estimated_crit) and hasattr(self._eos, "_pure_vapor_pressure"):
            for i in np.flatnonzero(self._estimated_crit):
                try:
                    psat = self._eos._pure_vapor_pressure(self.components[i], T)
                    ln_K[i] = np.log(psat / P)
                except ValueError:
                    pass
        return ln_K

    def _call(self, n, phase, T, P):
        m = self.mixture
        m.temperature, m.pressure = T, P
        m.mole_fraction = self.full(n / n.sum())
        th = self._thermo[phase]
        # Far from a solution the state can overflow; the callers check for NaN
        with np.errstate(all="ignore"):
            try:
                res = th.eos(m, th)
                z_liq, z_vap, phi = res.z_liq, res.z_vap, res.fugacity
            except (np.linalg.LinAlgError, DensityRootError):
                return np.full(self.n, np.nan), np.nan, np.nan
            except VapourPressureError:
                # The model does not reach this temperature.  For a solver's trial temperature that is a
                # failed step; for the mixture's own, the user has to know.
                if T == self.T:
                    raise
                return np.full(self.n, np.nan), np.nan, np.nan
            ln_phi = np.log(phi[self.active])
        return np.where(np.isfinite(ln_phi), ln_phi, np.nan), z_liq, z_vap

    def ln_phi(self, n, phase, T=None, P=None) -> tuple[np.ndarray, float, str]:
        """``ln phi``, the compressibility factor and the phase (for ``STABLE``, the one chosen) of
        a phase with mole numbers ``n`` (of any sum)."""
        T, P = T or self.T, P or self.P
        ln_phi, z_liq, z_vap = self._call(n, LIQUID if phase == STABLE else phase, T, P)
        if phase != STABLE:
            return ln_phi, (z_liq if phase == LIQUID else z_vap), phase
        if z_liq == z_vap:
            return ln_phi, z_liq, (LIQUID if self.is_liquid(n, z_liq, T, P) else VAPOR)
        other = self._call(n, VAPOR, T, P)[0]
        if n @ other < n @ ln_phi:
            return other, z_vap, VAPOR
        return ln_phi, z_liq, LIQUID

    def is_liquid(self, n, Z, T, P) -> bool:
        """Whether a fluid with a single root counts as a liquid: whether its volume is below the
        pseudo-critical one, ``sum x_i Zc R Tc_i / Pc_i``, with Zc = 0.32, between the 0.307 of
        Peng-Robinson and the 1/3 of Soave-Redlich-Kwong.  Above the critical point the distinction
        is a convention."""
        return Z * R * T / P < 0.32 * R * float(n @ (self.Tc / self.Pc)) / n.sum()

    def derivatives(self, n, phase, T=None, P=None, composition=True):
        """The derivatives of ``ln phi`` of a phase (not ``STABLE``) with respect to ``ln n``
        (a matrix, or None without ``composition``), ``ln T`` and ``ln P``."""
        T, P = T or self.T, P or self.P
        up, down = np.exp(_H), np.exp(-_H)

        def difference(a, b):
            return (self._call(*a)[0] - self._call(*b)[0]) / (2.0 * _H)

        J = None
        if composition:
            J = np.zeros((self.n, self.n))
            if self.n > 1:
                for j in range(self.n):
                    a, b = n.copy(), n.copy()
                    a[j] *= up
                    b[j] *= down
                    J[:, j] = difference((a, phase, T, P), (b, phase, T, P))
        return (J, difference((n, phase, T * up, P), (n, phase, T * down, P)),
                difference((n, phase, T, P * up), (n, phase, T, P * down)))
