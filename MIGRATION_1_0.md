# Migrating to PyPVTtool 1.0.0

Version `1.0.0` is a clean-break modernization of PyPVTtool's public API. This guide covers every breaking change needed to update downstream code such as `qsproves` and `PyUSEtoxGraph`.

## 1. `ThermoModel` literals and booleans

Integer mixing rules, phase codes, and `*_switch` flags are replaced by validated string literals and booleans. Invalid values (including legacy integers) raise `ValueError`.

| Old (`0.x`) | New (`1.0.0`) |
|---|---|
| `mixing_rule=1` .. `7` | `"vdw"`, `"hv"`, `"mhv1"`, `"mhv2"`, `"ws"`, `"umr"`, `"vtpr"` |
| `phase=1` / `phase=2` | `phase="liquid"` / `phase="vapor"` |
| `fugacity_switch=1` / `0` | `compute_fugacity=True` / `False` |
| `residual_switch=1` / `0` | `compute_residuals=True` / `False` |

The same `"liquid"` / `"vapor"` phase literals apply to `phase_properties(mix, thermo, phase=...)` and to the monomer-fraction helpers (`cpa_monomer_fraction`, `pcsaft_monomer_fraction`, `saft_gamma_mie_monomer_fraction`).

```python
# Before (0.x)
thermo = ThermoModel(eos=psrkeos, mixing_rule=3, phase=1, fugacity_switch=1, residual_switch=0)
props = phase_properties(mix, thermo, phase=2)

# After (1.0.0)
thermo = ThermoModel(eos=psrkeos, mixing_rule="mhv1", phase="liquid",
                     compute_fugacity=True, compute_residuals=False)
props = phase_properties(mix, thermo, phase="vapor")
```

## 2. `EOSResult` replaces the 5-tuple

All EOS functions (`preos`, `srkeos`, `pr78eos`, `psrkeos`, `umrprueos`, `vtpreos`, `ppr78eos`, `cpaeos`, `pcsafteos`, `gcpcsafteos`, `saftgammamieeos`, `gamma_phi`) now return a frozen `EOSResult` dataclass.

```python
# Before (0.x)
z_liq, z_vap, fugacity, HR, props = preos(mix, thermo)
SR, Cp_R, dP_dT = props["SR"], props["Cp_R"], props["dP_dT"]

# After (1.0.0)
res = preos(mix, thermo)
z_liq, z_vap, Z, fugacity, HR = res.z_liq, res.z_vap, res.Z, res.fugacity, res.HR
SR, Cp_R, dP_dT = res.SR, res.Cp_R, res.dP_dT
```

Fields on `EOSResult`: `z_liq`, `z_vap`, `Z`, `fugacity`, `HR`, `SR`, `GR`, `VR`, `Cp_R`, `Cv_R`, `dP_dT`, `dP_dv`. Residual fields default to `nan` when `compute_residuals=False`.

## 3. Structured flash and saturation results

Two-phase flashes and saturation routines now return frozen dataclasses matching `VLLEResult` and `ActivityLLEResult`.

| Function | Old (`0.x`) | New (`1.0.0`) |
|---|---|---|
| `vle_flash`, `vle_flash_negative` | `(y, x, V)` | `VLEResult(y, x, beta_v, state, converged)` |
| `lle_flash` | `(y, x, V)` | `LLEResult(x1, x2, beta, split, converged)` |
| `bubble_pressure`, `bubble_temperature` | `(P_or_T, y, flag)` | `SaturationResult(T, P, incipient, converged)` |
| `dew_pressure`, `dew_temperature` | `(P_or_T, x, flag)` | `SaturationResult(T, P, incipient, converged)` |

> **Note on `lle_flash` ordering:** the legacy tuple `(y, x, V)` maps to `(res.x2, res.x1, res.beta)`. Mass balance satisfies `(1 - res.beta) * res.x1 + res.beta * res.x2 == z`, where `x2` is richer in the more volatile components.

```python
# Before (0.x)
y, x, V = vle_flash(mix, thermo, opts)
y_ll, x_ll, beta = lle_flash(mix, thermo, opts)
P_bub, y_bub, ok = bubble_pressure(mix, thermo, opts)

# After (1.0.0)
vle = vle_flash(mix, thermo, opts)          # vle.y, vle.x, vle.beta_v, vle.state, vle.converged
lle = lle_flash(mix, thermo, opts)          # lle.x1, lle.x2, lle.beta, lle.split, lle.converged
sat = bubble_pressure(mix, thermo, opts)    # sat.P, sat.incipient, sat.converged
```

`stability_test` and `stability_lle_test` return signatures are unchanged.

## 4. `Component` cleanup

| Old (`0.x`) | New (`1.0.0`) |
|---|---|
| `comp.unifac_groups` | `comp.groups` |
| `Component.from_critical(..., unifac_groups=...)` | `Component.from_critical(..., groups=...)` |
| `comp.uniquacR`, `comp.uniquacQ` | `comp.uniquac_r`, `comp.uniquac_q` |

`Component.from_smiles(..., estimate_psat=True)` now synthesizes Lee–Kesler `psat_coefs` when non-database `(Tc, Pc, acentric_factor)` are supplied (set `estimate_psat=False` to disable).

## 5. Removal of `pvttool.tools`

`src/pvttool/tools.py` has been deleted. Replace the convenience wrappers directly with the class constructors:

| Removed | Replacement |
|---|---|
| `add_components(names)` | `Component.from_database_array(names)` |
| `add_mixture(comps, T=..., p=..., mole_fraction=..., bip=...)` | `Mixture(comps, temperature=..., pressure=..., mole_fraction=..., bip=...)` |
| `add_thermo()` | `ThermoModel()` |
| `zero_bip(comps)` | `BIP(len(comps))` |

## 6. Module relocation

`eos_vapor_pressure` and `fugacity_coefficient_infinite_dilution` moved from `pvttool.eos.psrk` to `pvttool.eos.properties`. Both remain re-exported from `pvttool.eos` and top-level `pvttool`.

## 7. Curated top-level `pvttool.__all__`

Top-level `pvttool` now exports **79** core symbols. Specialist symbols remain available in their submodules:

| Submodule | Moved from top-level `pvttool` |
|---|---|
| `pvttool.eos` | `CPA_SCHEMES`, `CPAParameters`, `cpa_parameters`, `cpa_model`, `cpa_monomer_fraction`, `PCSAFT_SCHEMES`, `PCSAFTParameters`, `GCPCSAFTParameters`, `pcsaft_parameters`, `gc_pcsaft_table`, `extend_gc_pcsaft`, `pcsaft_model`, `pcsaft_monomer_fraction`, `gc_pcsaft_groups`, `gc_pcsaft_parameters`, `gc_pcsaft_kij`, `gc_pcsaft_bip`, `gc_pcsaft_component`, `SAFTGammaMieGroup`, `SAFTGammaMieParameters`, `saft_gamma_mie_parameters`, `extend_saft_gamma_mie`, `saft_gamma_mie_groups`, `saft_gamma_mie_component`, `saft_gamma_mie_model`, `saft_gamma_mie_monomer_fraction`, `mathias_copeman`, `twu_pr`, `ppr78_kij`, `umr_pru_model`, `vtpr_model`, `select_z_roots` |
| `pvttool.activity` | `unifac_parameters`, `unifac_gammas`, `unifac_fv_gammas`, `unifac_fv_model`, `unifac_excess_enthalpy`, `excess_enthalpy_infinite`, `excess_enthalpy_infinite_many`, `extend_parameters`, `Subgroup`, `UnifacParameters`, `UnifacError`, `UnknownSubgroup`, `MissingInteraction`, `transfer_enthalpy`, `air_liquid_transfer_enthalpy`, `solution_enthalpy`, `solubility_many`, `partition_many`, `mole_fraction_to_molar`, `molar_to_mole_fraction`, `molar_to_mass_conc`, `mass_conc_to_molar`, `mole_fraction_to_mass_conc`, `mass_conc_to_mole_fraction` |
| `pvttool.volume` | `costald_liquid_volume`, `group_liquid_volume` |
| `pvttool.groups` | `NoGroups`, `unifac_groups`, `estimate_component` (unchanged; optional `ugropy` extra) |
