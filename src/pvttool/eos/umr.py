"""Universal Mixing Rule Peng-Robinson UNIFAC (UMR-PRU) equation of state.

UMR-PRU (Voutsas, Magoulas and Tassios 2004, Ind. Eng. Chem. Res. 43, 6238-6246)
combines the Peng-Robinson (1978) equation of state with

* the quadratic covolume ``b_ij = ((sqrt(b_i) + sqrt(b_j)) / 2)^2``;
* the Universal Mixing Rule (``mixing_rule = 6``, ``q1 = -0.53``);
* the Staverman-Guggenheim combinatorial part plus the UNIFAC residual part
  (no Flory-Huggins term, because the quadratic ``b_ij`` already accounts for size asymmetry).

The default :func:`umrprueos` uses the ``"PSRK"`` UNIFAC table (covering 460 database
components including gases).  :func:`umr_pru_model` builds one for any UNIFAC variant.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from pvttool._jet import Jet2
from pvttool.activity.unifac import (
    UnifacError,
    UnifacParameters,
    _ln_gamma_sg_res,
    _ln_gamma_sg_res_dT,
    _setup,
    unifac_parameters,
)
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.eos._cubic import PR, critical_constants, evaluate, soave_alpha
from pvttool.eos.pure import _kappa


def _ideal(T, x, components, bip=None):
    """The gE model of a single component: none."""
    return 0.0, np.ones(len(x))


def _ideal_dT(T, x, components, bip=None):
    return Jet2(0.0, 0.0, 0.0), np.ones(len(x))


_ideal._dT = _ideal_dT


def umr_pru_model(variant: "str | UnifacParameters" = "PSRK"):
    """Build a UMR-PRU equation-of-state function for the given UNIFAC ``variant``.

    Parameters
    ----------
    variant : str or UnifacParameters
        UNIFAC parameter table (default ``"PSRK"``).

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
                raise UnifacError(f"UMR-PRU ({name}): component {c.name!r} has no groups for it "
                                  f"(Component.unifac_groups[{name!r}])")
            groups.append(g)
        x_arr = np.asarray(x, dtype=float)
        ln_g = _ln_gamma_sg_res(_setup(groups, p), float(T), x_arr)
        return float(x_arr @ ln_g), np.exp(ln_g)

    def ge_model_dT(T: float, x: np.ndarray, components: list, bip=None) -> tuple[Jet2, np.ndarray]:
        groups = []
        for c in components:
            g = (getattr(c, "unifac_groups", None) or {}).get(name)
            if not g:
                raise UnifacError(f"UMR-PRU ({name}): component {c.name!r} has no groups for it "
                                  f"(Component.unifac_groups[{name!r}])")
            groups.append(g)
        x_arr = np.asarray(x, dtype=float)
        ln0, ln1, ln2 = _ln_gamma_sg_res_dT(_setup(groups, p), float(T), x_arr)
        return Jet2(float(x_arr @ ln0), float(x_arr @ ln1), float(x_arr @ ln2)), np.exp(ln0)

    ge_model._dT = ge_model_dT

    def eos(
        mixture: Mixture,
        thermo: ThermoModel,
    ) -> tuple[float, float, np.ndarray, float, dict]:
        """The UMR-PRU equation of state (Peng-Robinson 1978 with the Universal Mixing Rule)."""
        th = dataclasses.replace(
            thermo,
            mixing_rule=6,
            activity_model=ge_model if len(mixture.components) > 1 else _ideal,
        )
        Tc, _, omega = critical_constants(mixture)
        return evaluate(mixture, th, PR, soave_alpha(_kappa("PR78", omega), Tc))

    eos.__name__ = f"umr_pru_{name.lower().replace(' ', '_').replace('.', '_').replace('-', '_')}"
    eos.__doc__ = f"UMR-PRU equation of state using UNIFAC variant {name!r}."
    eos.variant = name
    return eos


#: UMR-PRU equation of state using the PSRK UNIFAC parameter table.
umrprueos = umr_pru_model("PSRK")
