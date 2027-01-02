"""Heteronuclear SAFT-gamma-Mie group-contribution equation of state.

Implements Lafitte et al. (2013), Papaioannou et al. (2014), and Dufal et al. (2015)
in pure NumPy/SciPy with exact forward-mode derivatives and the shared Michelsen (2006)
Wertheim association solver.
"""

from __future__ import annotations

from .core import (
    _a_terms,
    _mixture_pars,
    saft_gamma_mie_model,
    saft_gamma_mie_monomer_fraction,
    saftgammamieeos,
)
from .gc import (
    extend_saft_gamma_mie,
    saft_gamma_mie_component,
    saft_gamma_mie_groups,
)
from .parameters import (
    SAFTGammaMieGroup,
    SAFTGammaMieParameters,
    saft_gamma_mie_parameters,
)

__all__ = [
    "SAFTGammaMieGroup",
    "SAFTGammaMieParameters",
    "saft_gamma_mie_parameters",
    "extend_saft_gamma_mie",
    "saft_gamma_mie_groups",
    "saft_gamma_mie_component",
    "saft_gamma_mie_model",
    "saftgammamieeos",
    "saft_gamma_mie_monomer_fraction",
]
