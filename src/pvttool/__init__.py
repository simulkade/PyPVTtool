"""pvttool — thermodynamic properties and phase equilibria library.

Quick-start example
-------------------
>>> from pvttool import Component, Mixture, ThermoModel, vle_flash
>>> comps = Component.from_database_array(["Methanol", "Water"])
>>> mix = Mixture(comps, temperature=350.0, pressure=101325.0, mole_fraction=[0.5, 0.5])
>>> res = vle_flash(mix, ThermoModel())
>>> res.state, res.beta_v
"""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("pvttool")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "1.0.1"

from pvttool import activity, classes, eos, flash, volume

from pvttool.classes import BIP, Component, FlashOptions, Mixture, ThermoModel

from pvttool.eos import (
    EOSResult,
    boiling_temperature,
    cpaeos,
    eos_vapor_pressure,
    fugacity_coefficient_infinite_dilution,
    gamma_phi,
    gcpcsafteos,
    pcsafteos,
    ppr78eos,
    pr78eos,
    preos,
    psrkeos,
    saftgammamieeos,
    saturation_pressure,
    srkeos,
    umrprueos,
    vaporization_enthalpy,
    vtpreos,
)

from pvttool.activity import (
    ActivityLLEResult,
    BinarySolubility,
    PartitionResult,
    SolidSolubility,
    UNIFAC_VARIANTS,
    activity_lle_flash,
    air_liquid_partition,
    air_water_partition,
    apparent_air_water_partition,
    apparent_partition,
    apparent_solubility,
    binary_solubility,
    gamma_infinite,
    gamma_infinite_many,
    henrys_constant,
    liquid_liquid_partition,
    neutral_fraction,
    nrtl,
    octanol_water_partition,
    partition_coefficient,
    salting_out,
    solid_fugacity_ratio,
    solid_solubility,
    solid_vapor_pressure,
    unifac,
    unifac_dortmund,
    unifac_fv,
    unifac_model,
    unifac_nist,
    unifac_psrk,
    uniquac,
    wilson,
)

from pvttool.volume import liquid_molar_volume, saturated_liquid_volume
from pvttool.properties import PhaseProperties, phase_properties, volume_shift

from pvttool.flash import (
    LLEResult,
    PhaseEnvelope,
    SaturationResult,
    VLEResult,
    VLLEResult,
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    dew_temperature,
    lle_flash,
    phase_envelope,
    stability_lle_test,
    stability_test,
    vle_flash,
    vle_flash_negative,
    vlle_flash,
)

from pvttool.auxiliary import normalize, wilson_correlation

__all__ = [
    "__version__",
    # Classes
    "Component", "BIP", "Mixture", "ThermoModel", "FlashOptions",
    # EOS & result
    "EOSResult",
    "preos", "srkeos", "pr78eos", "psrkeos", "umrprueos", "vtpreos", "ppr78eos",
    "gamma_phi", "cpaeos", "pcsafteos", "gcpcsafteos", "saftgammamieeos",
    "eos_vapor_pressure", "fugacity_coefficient_infinite_dilution",
    # Pure-component saturation, liquid volume & total properties
    "saturation_pressure", "vaporization_enthalpy", "boiling_temperature",
    "saturated_liquid_volume", "liquid_molar_volume",
    "phase_properties", "PhaseProperties", "volume_shift",
    # Activity, solubility, partitioning & speciation
    "nrtl", "wilson", "uniquac",
    "UNIFAC_VARIANTS", "unifac", "unifac_dortmund", "unifac_nist", "unifac_psrk",
    "unifac_model", "unifac_fv",
    "gamma_infinite", "gamma_infinite_many",
    "binary_solubility", "BinarySolubility", "solid_fugacity_ratio", "solid_vapor_pressure",
    "activity_lle_flash", "ActivityLLEResult", "solid_solubility", "SolidSolubility",
    "PartitionResult", "henrys_constant", "air_liquid_partition", "air_water_partition",
    "liquid_liquid_partition", "octanol_water_partition", "partition_coefficient",
    "neutral_fraction", "apparent_partition", "apparent_solubility",
    "apparent_air_water_partition", "salting_out",
    # Flash, saturation & stability
    "vle_flash", "vle_flash_negative", "VLEResult",
    "lle_flash", "LLEResult",
    "vlle_flash", "VLLEResult",
    "bubble_pressure", "bubble_temperature", "dew_pressure", "dew_temperature", "SaturationResult",
    "phase_envelope", "PhaseEnvelope",
    "stability_test", "stability_lle_test",
    # Utilities
    "wilson_correlation", "normalize",
]
