"""PC(P)-SAFT and homosegmented GC-PC-SAFT equation of state.

Implements the Perturbed-Chain Polar Statistical Associating Fluid Theory
(PC(P)-SAFT) equation of state in pure NumPy/SciPy:

* Hard-sphere reference (Boublík 1970; Mansoori et al. 1971, BMCSL)
* Hard-chain contribution (Gross & Sadowski 2001)
* Dispersion contribution with symmetric ``k_ij(T)`` (Gross & Sadowski 2001)
* Wertheim association with Wolbach–Sandler cross-combining and the
  Michelsen (2006) modified-Newton solver (Gross & Sadowski 2002)
* Dipolar contribution (Gross & Vrabec 2006)
* Quadrupolar contribution (Gross 2005)
* Dipole–quadrupole cross contribution (Vrabec & Gross 2008, ``DQ35``/``DQ44``)
* Homosegmented group-contribution PC-SAFT from SMILES/groups
  (Sauer, Stavrou & Gross 2014; Rehner et al. 2023)

All residual thermodynamic properties and fugacity coefficients use exact
analytical / forward-mode automatic differentiation (no finite differences).
"""

from __future__ import annotations

from pvttool._jet import Jet2

from .core import (
    _Isotherm,
    _MixturePars,
    _eval_eta,
    _evaluate_pcsaft,
    _mixture_pars,
    _phi_nonassoc,
    _psi,
    _solve_roots_eta,
    gcpcsafteos,
    pcsaft_model,
    pcsaft_monomer_fraction,
    pcsafteos,
)
from .gc import (
    _compile_smarts_cached,
    _smiles_gc_groups,
    extend_gc_pcsaft,
    gc_pcsaft_bip,
    gc_pcsaft_component,
    gc_pcsaft_groups,
    gc_pcsaft_kij,
    gc_pcsaft_parameters,
)
from .parameters import (
    C_POL,
    GCPCSAFTParameters,
    K_B,
    N_A,
    PCSAFT_SCHEMES,
    PCSAFTParameters,
    _PI_6,
    _RHO_CONV,
    gc_pcsaft_table,
    pcsaft_parameters,
)
from .pure import _estimate_critical_from_params, _pure_vp_from_params

__all__ = [
    "N_A",
    "K_B",
    "C_POL",
    "PCSAFT_SCHEMES",
    "PCSAFTParameters",
    "GCPCSAFTParameters",
    "pcsaft_parameters",
    "gc_pcsaft_table",
    "extend_gc_pcsaft",
    "gc_pcsaft_groups",
    "gc_pcsaft_parameters",
    "gc_pcsaft_kij",
    "gc_pcsaft_bip",
    "gc_pcsaft_component",
    "pcsaft_model",
    "pcsafteos",
    "gcpcsafteos",
    "pcsaft_monomer_fraction",
]
