"""pvttool — PVT flash calculation library.

Mirrors the MATLAB PVTtool API with Python snake_case naming.

Quick-start example
-------------------
>>> from pvttool import add_components, add_mixture, add_thermo, vle_flash
>>> comps = add_components(["Methanol", "Water"])
>>> mix = add_mixture(comps, T=350.0, p=101325.0, mole_fraction=[0.5, 0.5])
>>> y, x, V = vle_flash(mix, add_thermo())
"""

from pvttool.classes.component import Component
from pvttool.classes.bip import BIP
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.classes.flash_options import FlashOptions

from pvttool.eos.pr import preos
from pvttool.eos.srk import srkeos
from pvttool.eos.pr78 import pr78eos
from pvttool.eos.ppr78 import ppr78_kij, ppr78eos
from pvttool.eos.gamma_phi import gamma_phi
from pvttool.eos.psrk import (
    psrkeos,
    eos_vapor_pressure,
    fugacity_coefficient_infinite_dilution,
    mathias_copeman,
)
from pvttool.eos.umr import umr_pru_model, umrprueos
from pvttool.eos.vtpr import twu_pr, vtpr_model, vtpreos
from pvttool.eos.cpa import (
    CPA_SCHEMES,
    CPAParameters,
    cpa_model,
    cpa_monomer_fraction,
    cpa_parameters,
    cpaeos,
)
from pvttool.eos.pcsaft import (
    PCSAFT_SCHEMES,
    PCSAFTParameters,
    gc_pcsaft_bip,
    gc_pcsaft_component,
    gc_pcsaft_groups,
    gc_pcsaft_kij,
    gc_pcsaft_parameters,
    gcpcsafteos,
    pcsaft_model,
    pcsaft_monomer_fraction,
    pcsaft_parameters,
    pcsafteos,
)

from pvttool.activity.nrtl import nrtl
from pvttool.activity.wilson import wilson
from pvttool.activity.uniquac import uniquac
from pvttool.activity.partition import air_water_partition, partition_coefficient
from pvttool.activity.lle import (
    ActivityLLEResult,
    SolidSolubility,
    activity_lle_flash,
    solid_solubility,
)
from pvttool.activity.solubility import (
    BinarySolubility,
    binary_solubility,
    solid_fugacity_ratio,
)
from pvttool.activity.unifac import (
    UNIFAC_VARIANTS,
    MissingInteraction,
    Subgroup,
    UnifacError,
    UnifacParameters,
    UnknownSubgroup,
    extend_parameters,
    unifac,
    unifac_dortmund,
    unifac_nist,
    unifac_fv,
    unifac_fv_gammas,
    unifac_fv_model,
    unifac_psrk,
    unifac_model,
    unifac_gammas,
    unifac_parameters,
    gamma_infinite,
    gamma_infinite_many,
    unifac_excess_enthalpy,
    excess_enthalpy_infinite,
    excess_enthalpy_infinite_many,
)
from pvttool.eos.pure import (
    saturation_pressure,
    vaporization_enthalpy,
    boiling_temperature,
)
from pvttool.volume import saturated_liquid_volume
from pvttool.properties import PhaseProperties, phase_properties, volume_shift

from pvttool.flash.vle import vle_flash, vle_flash_negative
from pvttool.flash.lle import lle_flash
from pvttool.flash.vlle import VLLEResult, vlle_flash
from pvttool.flash.saturation import (
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    dew_temperature,
)
from pvttool.flash.envelope import PhaseEnvelope, phase_envelope
from pvttool.flash.stability import stability_test, stability_lle_test

from pvttool.tools import add_components, add_mixture, add_thermo, zero_bip
from pvttool.auxiliary import wilson_correlation, normalize

__all__ = [
    # Classes
    "Component", "BIP", "Mixture", "ThermoModel", "FlashOptions",
    # EOS
    "preos", "srkeos", "pr78eos", "psrkeos", "umrprueos", "umr_pru_model",
    "vtpreos", "vtpr_model", "twu_pr", "ppr78eos", "ppr78_kij", "gamma_phi",
    "CPA_SCHEMES", "CPAParameters", "cpa_parameters", "cpa_model", "cpaeos",
    "cpa_monomer_fraction",
    "PCSAFT_SCHEMES", "PCSAFTParameters", "pcsaft_parameters", "pcsaft_model",
    "pcsafteos", "gcpcsafteos", "pcsaft_monomer_fraction",
    "gc_pcsaft_groups", "gc_pcsaft_parameters", "gc_pcsaft_kij", "gc_pcsaft_bip",
    "gc_pcsaft_component",
    "eos_vapor_pressure", "fugacity_coefficient_infinite_dilution", "mathias_copeman",
    # Activity models
    "nrtl", "wilson", "uniquac",
    "UNIFAC_VARIANTS", "unifac", "unifac_dortmund", "unifac_nist", "unifac_psrk", "unifac_model",
    "unifac_fv", "unifac_fv_gammas", "unifac_fv_model",
    "unifac_gammas", "unifac_parameters", "gamma_infinite", "gamma_infinite_many",
    "unifac_excess_enthalpy", "excess_enthalpy_infinite", "excess_enthalpy_infinite_many",
    "extend_parameters", "UnifacParameters", "Subgroup",
    "UnifacError", "UnknownSubgroup", "MissingInteraction",
    "binary_solubility", "BinarySolubility", "solid_fugacity_ratio",
    "activity_lle_flash", "ActivityLLEResult", "solid_solubility", "SolidSolubility",
    "partition_coefficient", "air_water_partition",
    # Pure-component cubic saturation (vectorised)
    "saturation_pressure", "vaporization_enthalpy", "boiling_temperature",
    "saturated_liquid_volume",
    # Total properties
    "phase_properties", "PhaseProperties", "volume_shift",
    # Flash
    "vle_flash", "vle_flash_negative", "lle_flash", "vlle_flash", "VLLEResult",
    "bubble_pressure", "bubble_temperature",
    "dew_pressure", "dew_temperature",
    "phase_envelope", "PhaseEnvelope",
    "stability_test", "stability_lle_test",
    # Tools
    "add_components", "add_mixture", "add_thermo", "zero_bip",
    # Utilities
    "wilson_correlation", "normalize",
]
