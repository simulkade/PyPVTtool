# PyPVTtool

A Python toolbox for PVT (Pressure–Volume–Temperature) calculations using cubic equations of state. It supports vapor–liquid equilibrium (VLE), liquid–liquid equilibrium (LLE), phase-stability testing, saturation-point calculations, and thermodynamic properties for multicomponent mixtures. Predictive models (UNIFAC, PSRK, E-PPR78) work from the components' names alone.

PyPVTtool is a Python port of the MATLAB/Octave `PVTtool` toolbox, exposing the same functionality through an idiomatic, snake_case NumPy/SciPy API.

---

## Installation

The project uses [`uv`](https://github.com/astral-sh/uv) for dependency management, but any PEP 517 installer works.

```bash
# With uv
uv sync                      # create .venv and install dependencies
uv pip install -e ".[dev,groups]"   # editable install with what the tests need

# Or with pip
pip install -e ".[dev,groups]"
```

Requirements: Python ≥ 3.13, NumPy ≥ 1.26, SciPy ≥ 1.12. Optional extras:

| Extra | Adds | For |
|---|---|---|
| `groups` | ugropy | UNIFAC groups and estimated properties from a SMILES string (`pvttool.groups`) |
| `examples` | matplotlib | the plot of `examples/02_phase_envelope.py` |
| `dev` | pytest | the tests, which need `groups` as well |
| `data` | chemicals, thermo | the scripts that write the data files |

[CHANGELOG.md](CHANGELOG.md) lists the results that changed between versions, and
[ARCHITECTURE.md](ARCHITECTURE.md) describes how the code is organised.

---

## Getting Started

```python
from pvttool import (
    Component, Mixture, ThermoModel,
    stability_test, vle_flash, FlashOptions,
)

# 1. Load components from the built-in database (506 compounds)
comps = Component.from_database_array(["Methane", "Ethane", "n-Decane"])

# 2. Create a mixture at T = 300 K, P = 5 MPa
mix = Mixture(comps, temperature=300.0, pressure=5e6, mole_fraction=[0.6, 0.2, 0.2])

# 3. Configure the thermodynamic model (defaults: PR EOS, vdW mixing rule)
thermo = ThermoModel()

# 4. Run a phase-stability test
flag, SL, SV, result = stability_test(mix, thermo)
print(result["message"])          # -> 'Mixture is UNSTABLE...'

# 5. Run a VLE flash
res = vle_flash(mix, thermo, FlashOptions())
print(f"Vapor fraction: {res.beta_v:.4f}")
```

### Which model?

| Mixture | Model | You supply |
|---|---|---|
| Hydrocarbons, natural gas, CO2, N2, H2S, H2, water | `ThermoModel(eos=ppr78eos)` | nothing |
| Gases with polar liquids, any pressure | `ThermoModel(eos=psrkeos)` | nothing |
| Liquids up to a few bar, and two liquids | `ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund)` | nothing |
| The same, with fitted parameters | `ThermoModel(eos=gamma_phi, activity_model=nrtl)` | `BIP.from_database(comps, "NRTL")`, or your own |
| Anything, with your own kij | `preos`, `pr78eos`, `srkeos` | `BIP` |

```python
from pvttool import (Component, Mixture, ThermoModel, bubble_temperature, gamma_phi,
                     unifac_dortmund)

mix = Mixture(
    Component.from_database_array(["Ethanol", "Water"]),
    temperature=350.0,
    pressure=101325.0,
    mole_fraction=[0.9, 0.1],
)
sat = bubble_temperature(mix, ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund))
# sat.T ≈ 351.3 K, sat.converged == True, and sat.incipient ≈ x: the azeotrope
```

---

## Class Reference

All classes are importable directly from `pvttool`.

| Class | Purpose | Constructor |
|---|---|---|
| `Component` | Pure-component thermodynamic properties | `Component.from_database("Methane")`, `Component.from_smiles("CCO")`, or `Component.from_critical(name, Tc, Pc, acentric_factor)` for a compound that is not in the database |
| `BIP` | Binary interaction parameter matrices | `BIP(n)` — initialises all matrices to zero for `n` components |
| `Mixture` | Multicomponent mixture at T, P | `Mixture(components, temperature, pressure, mole_fraction=None, bip=None)` |
| `ThermoModel` | EOS + mixing rule + activity model selection | `ThermoModel()` — then override attributes |
| `FlashOptions` | Convergence settings for flash/stability | `FlashOptions()` — then override attributes |

`Mixture` raises a `ValueError` if the composition or the `BIP` does not fit the components, or if the
mole fractions are negative or do not sum to 1 (`normalize` scales them). By default a mixture is
equimolar. Values assigned to `mix.mole_fraction` later are not checked.

### `ThermoModel` attributes

| Attribute | Default | Options |
|---|---|---|
| `eos` | `preos` | `preos`, `srkeos`, `pr78eos`, `psrkeos`, `umrprueos`, `vtpreos`, `ppr78eos`, `cpaeos`, `pcsafteos`, `gcpcsafteos`, `saftgammamieeos`, `gamma_phi` (and factory helpers such as `umr_pru_model`, `vtpr_model`, `cpa_model`, `pcsaft_model`, `saft_gamma_mie_model` in `pvttool.eos`) |
| `activity_model` | `nrtl` | `nrtl`, `wilson`, `uniquac`, `unifac`, `unifac_dortmund`, `unifac_nist`, `unifac_psrk`, `unifac_fv`, `unifac_model(variant)` (plus `unifac_fv_model(variant)` in `pvttool.activity`) |
| `mixing_rule` | `"vdw"` | `"vdw"` (van der Waals), `"hv"` (Huron–Vidal), `"mhv1"`, `"mhv2"`, `"ws"` (Wong–Sandler), `"umr"`, `"vtpr"` |
| `phase` | `"liquid"` | `"liquid"`, `"vapor"` |
| `compute_fugacity` | `True` | `True` = compute fugacity, `False` = skip |
| `compute_residuals` | `True` | `True` = compute residual properties, `False` = skip (they are NaN); flashes skip them |

Invalid values for `mixing_rule`, `phase`, `compute_fugacity`, or `compute_residuals` raise `ValueError`.

### `FlashOptions` attributes

| Attribute | Default | Description |
|---|---|---|
| `accuracy` | `1e-7` | Convergence tolerance for the flashes, bubble and dew points: largest difference in ln f between the phases |
| `iteration` | `100` | Maximum flash iterations |
| `trivial_solution_max_error` | `1e-5` | Stability-test trivial-solution threshold |
| `convergence_max_error` | `1e-10` | Stability-test convergence threshold |
| `max_iteration` | `50` | Maximum stability-test iterations |

---

## Setting Binary Interaction Parameters

A `BIP(n)` has all its matrices set to zero. Set those the model needs, and give it to one or more mixtures (or change `mix.bip`, which every mixture has). The numbers here only show the form:

```python
import numpy as np
from pvttool import BIP, Component, Mixture

bip = BIP(2)

# EOS kij parameters (kij = eos_cons + eos_tdep*T)
bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])

# NRTL parameters  (A + B*T + C*T² + D/T + E*ln(T))
bip.nrtl_cons = np.array([[0.0, -1000.0], [3500.0, 0.0]])   # A [J/mol]
bip.nrtl_tdep = np.array([[0.0, 0.5], [-0.5, 0.0]])         # B [J/(mol·K)]
bip.nrtl_alfa = np.array([[0.0, 0.3], [0.3, 0.0]])          # non-randomness

comps = Component.from_database_array(["Methanol", "Water"])
mix = Mixture(comps, temperature=322.91, pressure=26131.0, mole_fraction=[0.35, 0.65], bip=bip)
```

Fitted parameters for many pairs come with the package, from ChemSep: kij of Peng and Robinson's equation for 178
pairs, NRTL for 321 and UNIQUAC for 255. A missing pair is an error, unless `missing="zero"`.

```python
from pvttool import BIP, Component

comps = Component.from_database_array(["Ethanol", "Water", "Acetone"])
bip = BIP.from_database(comps, "NRTL")      # or "UNIQUAC", or "PR"
```

They are fits of vapour-liquid data, at 1 atm for NRTL and UNIQUAC; do not expect good liquid-liquid equilibria from them.

Wilson's parameters are the dimensionless Λ_ij = `wilson_cons + wilson_tdep*T`, not energies. Λ_ii is
taken as 1; an ideal mixture has Λ_ij = 1, so the zeros of a new `BIP` do not describe a real one.

All BIP attributes: `eos_cons`, `eos_tdep`, `nrtl_cons`, `nrtl_tdep`, `nrtl_tdep2`, `nrtl_tdepm1`, `nrtl_tdeplog`, `nrtl_alfa`, `wilson_cons`, `wilson_tdep`, `uniquac_cons`, `uniquac_tdep`, `uniquac_r`, `uniquac_q`.

---

## API Reference

### Flash functions

| Function | Description |
|---|---|
| `vle_flash(mix, thermo, opts)` | VLE flash, vapor fraction ∈ [0, 1]; returns a frozen `VLEResult(y, x, beta_v, state, converged)`. Warns if it does not converge |
| `vle_flash_negative(mix, thermo, opts)` | VLE flash, vapor fraction also outside [0, 1]; returns `VLEResult` (NaN and a warning if there are no two phases) |
| `lle_flash(mix, thermo, opts)` | LLE flash (two liquid phases), started from the phases the stability test finds; returns a frozen `LLEResult(x1, x2, beta, split, converged)` with `(1 - beta) * x1 + beta * x2 == z` |
| `vlle_flash(mix, thermo, opts)` | Three-phase VLLE flash handling `"L"`, `"V"`, `"VL"`, `"LL"`, and `"VLL"`; returns a `VLLEResult`. At most two liquids: where a third would form, it warns and sets `converged=False` |
| `bubble_pressure(mix, thermo, opts)` | Bubble-point pressure at fixed T; returns `SaturationResult(T, P, incipient, converged)` |
| `bubble_temperature(mix, thermo, opts)` | Bubble-point temperature at fixed P; returns `SaturationResult(T, P, incipient, converged)` |
| `dew_pressure(mix, thermo, opts)` | Dew-point pressure at fixed T; returns `SaturationResult(T, P, incipient, converged)` |
| `dew_temperature(mix, thermo, opts)` | Dew-point temperature at fixed P; returns `SaturationResult(T, P, incipient, converged)` |
| `phase_envelope(mix, thermo)` | The whole saturation curve, with the critical point, cricondenbar and cricondentherm; returns a `PhaseEnvelope` |

Where there is no bubble or dew point (above the critical temperature or the cricondentherm, for example), `converged` is `False` and the values are NaN.

### Stability tests

| Function | Description |
|---|---|
| `stability_test(mix, thermo)` | Michelsen VLE stability test; returns `(flag, SL, SV, result)` |
| `stability_lle_test(mix, thermo)` | Michelsen LLE stability test; returns `(flag, SL, SV, result)` |

Per-test `flag` values: `1` = stable, `2` = unstable (a trial phase with S > 1), `3` = inconclusive.
`result["overall"]`: `'stable'` | `'unstable'` | `'inconclusive'`, with a human-readable `result["message"]`.

### EOS functions

Signature: `res = eos(mixture, thermo)`, where `res` is a frozen `EOSResult` dataclass
with attributes `z_liq`, `z_vap`, `Z`, `fugacity`, and residual properties `HR`, `SR`, `GR`, `VR`,
`Cp_R`, `Cv_R`, `dP_dT`, `dP_dv`.

| Function | Description |
|---|---|
| `preos` | Peng–Robinson (1976) |
| `srkeos` | Soave–Redlich–Kwong (1972) |
| `pr78eos` | Peng–Robinson with 1978 alpha correction (better for ω > 0.491) |
| `psrkeos` | PSRK: SRK + Mathias–Copeman alpha + MHV1 (q1 = −0.64663) + UNIFAC (PSRK table) |
| `umrprueos` | UMR-PRU: PR78 + quadratic covolume + Universal Mixing Rule + SG/UNIFAC residual (`pvttool.eos.umr_pru_model(variant)` for other tables) |
| `vtpreos` | VTPR: PR78 + Twu alpha + volume translation + residual UNIFAC (`pvttool.eos.vtpr_model(variant)` for other tables) |
| `ppr78eos` | E-PPR78: `pr78eos` with kij(T) predicted from groups; `pvttool.eos.ppr78_kij(comps, T)` gives the kij |
| `cpaeos` | sCPA: SRK + Wertheim hydrogen-bonding association (`pvttool.eos.cpa_model(combining_rule=..., cross_assoc=...)`) |
| `pcsafteos`, `gcpcsafteos` | PC(P)-SAFT and homosegmented GC-PC-SAFT (Sauer et al. 2014; Rehner et al. 2023; `pvttool.eos.pcsaft_model(...)`) |
| `saftgammamieeos` | Heteronuclear SAFT-γ-Mie group-contribution EOS (`pvttool.eos.saft_gamma_mie_model(...)`) |
| `gamma_phi` | Not an equation of state, but used as one: `thermo.activity_model` for the liquid, an ideal gas for the vapor |

`gcpcsafteos` finds the groups from `Component.smiles` with RDKit (`pip install 'pvttool[groups]'`). A component that the
groups do not cover (methanol, methane, carbon dioxide, acetic acid) takes its own PC-SAFT parameters, with a
`RuntimeWarning`. Water has a group of its own, `H2O`, but no fitted interactions with the other groups: their kij
is 0, without a warning.

`saftgammamieeos` also finds its groups from `Component.smiles`, or takes them from `Component.groups["SAFT-gamma-Mie"]`.
It raises a `ValueError` for a compound that its groups do not describe: amides, carbamates, anhydrides, N–N, N–O
and O–O bonds, pyrrole and imidazole rings, ring ethers on an aromatic carbon, and halogen and sulfur compounds, among
others. A `RuntimeWarning` names the pairs of groups in a mixture without fitted parameters. Calculated vapour pressures,
as the factor by which they are off in either direction:

| Compared with | Compounds | Median | Above 1.25 | Above 2 | Above 10 |
|---|---|---|---|---|---|
| The database, largest of Tr 0.6, 0.7 and 0.8 | 262 | 1.09 | 73 | 20 | 3 |
| 1 atm at the normal boiling point (CRC Handbook) | 1945 | 1.26 | 993 | 364 | 30 |

Poor are acetals and cyclic diethers (1,4-dioxane, paraldehyde), three-membered rings, compounds with neighbouring
carbonyl groups (2,3-butanedione, p-benzoquinone), unsaturated esters, rings with substituents on neighbouring carbons, and polyfunctional
acids. Check the model against data before using it for these.

`gamma_phi` is for low pressure, and for components below their critical temperatures (else a `ValueError`). Its ideal
gas is wrong for carboxylic acids. `ppr78eos` raises a `ValueError` for a component without groups, or a pair of groups without
published parameters.

`psrkeos` takes the Mathias–Copeman constants from `Component.mathias_copeman`, which is filled in
for database components (`pvttool.eos.mathias_copeman(cas)` looks up ChemSep's PSRK table, 350 components);
without them it uses SRK's alpha function. The table's constants are poor for 18 components (such as
acrylic acid and nitroethane); these are left out, and use SRK's. Two helpers work with any of the equations of state
(defined in `pvttool.eos.properties`, re-exported from `pvttool.eos` and `pvttool`):

| Function | Description |
|---|---|
| `eos_vapor_pressure(component, T, thermo=None)` | A pure component's vapour pressure (PSRK by default) |
| `fugacity_coefficient_infinite_dilution(solute, solvent, x_solvent, T, P)` | A solute's fugacity coefficient at infinite dilution in a liquid |

**Many pure components at once** (`pvttool.eos.pure`): these take arrays of critical constants, and
`eos="PR"`, `"PR78"` or `"SRK"`. A component that has no solution gets NaN.

| Function | Description |
|---|---|
| `saturation_pressure(Tc, Pc, omega, T, eos="PR")` | Vapour pressure [Pa] |
| `vaporization_enthalpy(Tc, Pc, omega, T, eos="PR")` | Enthalpy of vaporisation [J/mol] |
| `boiling_temperature(Tc, Pc, omega, P=101325, eos="PR")` | Boiling temperature [K] |

```python
from pvttool import saturation_pressure

saturation_pressure([562.05, 647.1], [4.895e6, 22.064e6], [0.2103, 0.3443], 350.0)  # benzene, water
```

**Liquid volume:** `saturated_liquid_volume(Tc, omega, T, v_ref, T_ref=None)` gives the molar volume of
the saturated liquid [m³/mol] by Yamada and Gunn's equation, from the critical volume or, better, from one known
volume at `T_ref`. From the critical volume, half of 290 components are within 2.6 % of the measured volume at
298 K and nine in ten within 9 %.

```python
from pvttool import Component, saturated_liquid_volume

c = Component.from_database("Benzene")
saturated_liquid_volume(c.Tc, c.acentric_factor, 320.0, c.Vc)               # from the critical volume
saturated_liquid_volume(c.Tc, c.acentric_factor, 320.0, 89.4e-6, 298.15)    # from the volume at 298.15 K
```

### Properties of a phase

`phase_properties(mix, thermo, phase=None, volume_shift=None, formation=False)` gives a `PhaseProperties` with `Z`,
`molar_volume`, `molar_mass`, `density`, `H`, `S`, `G`, `U`, `Cp`, `Cv`, `speed_of_sound`, `joule_thomson`,
`thermal_expansion` and `compressibility`, all in SI units and per mole. `phase` is `"liquid"` or `"vapor"`. H and S
are zero for each component as an ideal gas at 298.15 K and 1 bar, or with `formation=True` its enthalpy of formation and
standard entropy.

```python
from pvttool import Component, Mixture, ThermoModel, phase_properties, ppr78eos, vle_flash, volume_shift

thermo = ThermoModel(eos=ppr78eos)
comps = Component.from_database_array(["Methane", "Propane", "Carbon dioxide"])
res = vle_flash(Mixture(comps, 250.0, 3e6, [0.6, 0.3, 0.1]), thermo)
shift = volume_shift(comps, thermo)
liquid = phase_properties(Mixture(comps, 250.0, 3e6, res.x), thermo, "liquid", volume_shift=shift)
vapor = phase_properties(Mixture(comps, 250.0, 3e6, res.y), thermo, "vapor", volume_shift=shift)
liquid.density, vapor.density, vapor.H - liquid.H       # kg/m³, kg/m³, J/mol
```

`volume_shift` corrects the liquid's density (Péneloux) without changing the phase equilibrium. At 298 K the median error of
287 liquids falls from 4.5 to 2.5 % for `preos` and from 15 to 3.2 % for `srkeos`. Heat capacities of gases are within a few
percent, but the speed of sound in liquids is 10 to 20 % low for hydrocarbons and useless for water.

**Residual properties** (attributes of `EOSResult`):

| Attribute | Units | Description |
|---|---|---|
| `res.HR` | J/mol | Residual enthalpy |
| `res.SR` | J/(mol·K) | Residual entropy |
| `res.GR` | J/mol | Residual Gibbs energy |
| `res.VR` | m³/mol | Residual molar volume = RT(Z−1)/P |
| `res.Cp_R` | J/(mol·K) | Residual isobaric heat capacity |
| `res.Cv_R` | J/(mol·K) | Residual isochoric heat capacity |
| `res.dP_dT`, `res.dP_dv` | Pa/K, Pa·mol/m³ | Derivatives of the pressure, at constant volume and at constant temperature |

### Activity models

All share the signature `g_ert, gamma = model(T, x, components, bip)`.

| Function | Description |
|---|---|
| `nrtl` | Non-Random Two-Liquid |
| `wilson` | Wilson model |
| `uniquac` | Universal Quasi-Chemical |
| `unifac`, `unifac_dortmund`, `unifac_psrk`, `unifac_model(variant)` | UNIFAC group contribution: reads `Component.groups[variant]` |
| `unifac_fv` | Entropic free-volume UNIFAC (Elbro et al. 1990) for size-asymmetric mixtures (`unifac_fv_gammas`, `unifac_fv_model(variant)` live in `pvttool.activity`); with `"UNIFAC"`, `"UNIFAC-LLE"`, `"UNIFAC 2.0"` and `"PSRK"` only |

**UNIFAC** (`pvttool.activity.unifac`) has eight parameter tables (`UNIFAC_VARIANTS`),
each with its references (`pvttool.activity.unifac_parameters(variant).references`): `"UNIFAC"`
(original, VLE), `"UNIFAC-LLE"` (Magnussen et al. 1981), `"UNIFAC 2.0"` (matrix
completed by machine learning, Hayer et al. 2025), `"Dortmund"` (modified UNIFAC,
2016 public matrix), `"Dortmund 2.0"`, `"NIST"`, `"VTPR"`, and `"PSRK"`. The tables are those the
`thermo` package ships, written to `src/pvttool/data/unifac/` by
`scripts/convert_unifac.py`. `pvttool.activity.unifac_gammas(T, x, groups, variant)` and
`gamma_infinite(T, solute, solvent, x_solvent, variant)` take the groups directly;
`gamma_infinite_many` does many solutes in several compositions of one solvent in one call.

Wherever a function takes a `variant`, it also takes a `UnifacParameters`, such as the result of
`pvttool.activity.extend_parameters(base, subgroups, main_groups, interactions)`: a table with more `Subgroup`s, main
groups or interactions. A mixture that a table cannot describe raises `UnknownSubgroup` or
`MissingInteraction`, both of them `UnifacError` (a `ValueError`).

Components of the database have their groups (`Component.groups`) where the tables cover them.
`pvttool.groups.unifac_groups(smiles, variant)` finds those of any molecule with
ugropy (optional: `pip install 'pvttool[groups]'`).

```python
from pvttool import gamma_infinite
from pvttool.groups import unifac_groups

gamma_infinite(298.15, unifac_groups("c1ccccc1"), [unifac_groups("O")])  # 2413
```

**Excess enthalpies** come from the exact temperature derivative of UNIFAC's ln γ [J/mol]:

| Function | Description |
|---|---|
| `unifac_excess_enthalpy(T, x, groups, variant)` | Enthalpy of mixing and the partial molar excess enthalpies; returns `(h, h_partial)` |
| `excess_enthalpy_infinite(T, solute, solvent, x_solvent, variant)` | A liquid solute's enthalpy of solution at infinite dilution |
| `excess_enthalpy_infinite_many(T, solutes, solvent, x_solvent, variant)` | The same for many solutes and compositions, as `gamma_infinite_many` |

The enthalpy of transfer between two solvents is the difference of the two values. Use `"Dortmund"` or
`"Dortmund 2.0"`, whose interactions depend on temperature: the other tables can give the wrong sign, and
in water Dortmund's values can be well off too (ethanol: −3.7 kJ/mol, measured about −10).

### Molecules that are not in the database

`pvttool.groups.estimate_component(smiles, name=None, Tb=None)` estimates a `Component` by Joback and Reid's group
contributions: critical constants, vapour pressure, enthalpy of vaporisation, ideal-gas heat capacity, formation data
and UNIFAC groups. Give a measured boiling point if you can: the median error of the vapour pressure at 298 K is
5 % with it and 35 % without. The docstring has the other errors.

```python
from pvttool.groups import estimate_component

c = estimate_component("CCCOCCO", "2-propoxyethanol", Tb=424.5)
```

### Solubility

`binary_solubility(T, solute, solvent, variant="UNIFAC", ln_f=0.0, bip=None)` gives the solubility of a solute
in a solvent, from a UNIFAC table and components or subgroups, or from any activity model and components. For a solid,
`ln_f` < 0 is ln of its solid/liquid fugacity ratio at T, which `solid_fugacity_ratio(T, Tm, dH_fus, dCp=0)`
gives; for a liquid it is 0. The result is a `BinarySolubility`:

| Field | Description |
|---|---|
| `x1` | The solute's mole fraction in the solvent-rich phase (NaN if miscible) |
| `x1_rich` | Its mole fraction in the solute-rich liquid (`lle` only) |
| `state` | `"sle"` (a solid dissolves), `"lle"` (two liquids), `"miscible"`, or `"fail"` |

```python
from pvttool import binary_solubility, solid_fugacity_ratio

water, octanol = {16: 1}, {1: 1, 2: 7, 14: 1}            # UNIFAC subgroups
binary_solubility(298.15, octanol, water, "UNIFAC 2.0")  # state "lle"

naphthalene = {9: 8, 10: 2}
ln_f = solid_fugacity_ratio(298.15, 353.4, 19010.0)         # ln(f_S/f_L) = -1.20
binary_solubility(298.15, naphthalene, octanol, ln_f=ln_f)  # state "sle"
```

With an activity model, the solute is component 1 of the `BIP` and the solvent component 2. The numbers
here only show the form:

```python
import numpy as np
from pvttool import BIP, Component, binary_solubility, nrtl

bip = BIP(2)
bip.nrtl_cons = np.array([[0.0, 1200.0], [8700.0, 0.0]])    # J/mol
bip.nrtl_alfa = np.array([[0.0, 0.2], [0.2, 0.0]])
butanol, water = Component.from_database_array(["1-Butanol", "Water"])
binary_solubility(298.15, butanol, water, nrtl, bip=bip)    # state "lle"
```

If a model predicts three liquids (NRTL with a large α can), the result is the gap nearest to the pure
solvent. For database components, `Component.Tm` and `Component.dH_fus` are given where known (184 of the 487 `dH_fus` are estimates), and
`Component.solid_fugacity_ratio(T)` computes `ln_f`. For multicomponent liquid–liquid equilibrium, use
`activity_lle_flash(T, z, components, model, bip)`. It solves for two liquids; where a third would form, it warns and
returns `converged=False`.

`solid_solubility(T, solute, solvents, x_solvent, model=...)` gives the solubility in a mixed solvent: the solute's
mole fraction `x1` where, as it is added, the solid (`state` `"sle"`) or a second liquid (`"lle"`) first appears. If
the solvents do not mix with each other (`"slle"`), `x1` is the overall fraction at which both liquids are saturated.

### Partition coefficients

| Function | Description |
|---|---|
| `partition_coefficient(gamma_a, v_a, gamma_b, v_b)` | c_a/c_b of a solute between two liquids, = γ∞_b v_b / (γ∞_a v_a) |
| `air_water_partition(T, gamma_water, v_water, p_liquid)` | c_air/c_water, = γ∞ v p_L / (R T); `p_liquid` is the vapour pressure of the (subcooled) liquid solute |

They take activity coefficients at infinite dilution from any model, and the liquids' molar volumes. The
composition and volume of wet octanol are yours to choose: there are no defaults.

```python
from pvttool import air_water_partition, gamma_infinite_many, partition_coefficient

water, octanol, benzene = {16: 1}, {1: 1, 2: 7, 14: 1}, {9: 6}
v_w, v_o = 18.07e-6, 120e-6                                 # m³/mol; wet octanol per mole of mixture
gamma, _ = gamma_infinite_many(298.15, [benzene], [water, octanol], [[1, 0], [0.27, 0.73]], "UNIFAC 2.0")
g_w, g_o = gamma[0]
K_ow = partition_coefficient(g_o, v_o, g_w, v_w)
K_aw = air_water_partition(298.15, g_w, v_w, 12690.0)
K_oa = 1 / air_water_partition(298.15, g_o, v_o, 12690.0)   # K_ow = K_oa K_aw
```

### Mixing rules

| Value | Name | Notes |
|---|---|---|
| `"vdw"` | van der Waals | No activity model needed |
| `"hv"` | Huron–Vidal (HV) | Requires activity model |
| `"mhv1"` | Modified HV-1 (MHV1) | Requires activity model (PSRK: its own q1) |
| `"mhv2"` | Modified HV-2 (MHV2) | Requires activity model |
| `"ws"` | Wong–Sandler (WS) | Requires activity model and `kij`; matches quadratic second virial coefficient |
| `"umr"` | Universal Mixing Rule (UMR) | Requires activity model; uses quadratic covolume `b_ij` |
| `"vtpr"` | Volume-Translated PR (VTPR) | Requires residual activity model; uses quadratic covolume `b_ij` |

### Submodule exports

The top-level `pvttool` namespace exposes the curated 79-symbol core API. Specialist helpers live in submodules:

* `pvttool.eos` — EOS model factories (`cpa_model`, `pcsaft_model`, `saft_gamma_mie_model`, `umr_pru_model`, `vtpr_model`), parameter tables and loaders, `mathias_copeman`, `twu_pr`, `ppr78_kij`, monomer-fraction helpers, `select_z_roots`.
* `pvttool.activity` — `unifac_parameters`, `unifac_gammas`, `unifac_fv_gammas`, `unifac_fv_model`, `unifac_excess_enthalpy`, `excess_enthalpy_infinite*`, `extend_parameters`, `Subgroup`, `UnifacParameters`, exceptions, transfer/solution enthalpies, batch helpers, and concentration unit conversions.
* `pvttool.volume` — `costald_liquid_volume`, `group_liquid_volume` (plus `saturated_liquid_volume`, `liquid_molar_volume`).
* `pvttool.groups` — `NoGroups`, `unifac_groups`, `estimate_component` (optional `ugropy` extra).

### Convenience functions

| Function | Description |
|---|---|
| `normalize(v)` | Scale a vector to sum to 1 |
| `wilson_correlation(mix)` | Wilson's estimate of the K-values |

---

## Examples

Runnable scripts live in the `examples/` folder:

| File | System | Calculation |
|---|---|---|
| `01_vle_flash_methanol_water.py` | Methanol + Water at 322.91 K | VLE flash vs. experimental data |
| `02_phase_envelope.py` | Methane + Propane binary | Phase envelope through the critical point; bubble and dew pressures |
| `03_stability_and_flash.py` | Multicomponent | Stability test followed by conditional VLE flash |
| `04_residual_properties.py` | — | Residual enthalpy/entropy/heat capacity |
| `05_multicomponent_natural_gas.py` | Natural gas | Multi-component VLE |
| `06_from_names_only.py` | Ethanol + water, CO2 + water, natural gas, a new molecule | Predictions without parameters |

Run one with:

```bash
uv run python examples/01_vle_flash_methanol_water.py
```

---

## Component database

Pure-component data lives in `src/pvttool/data/puredata.json` (506 compounds) and
is loaded lazily by `Component.from_database`, which takes a name, a CAS number, a
formula or another common name, in this order. `Component.search("propyl")` lists the names that match. A formula that several compounds share (`C8H16`) raises a
`ValueError` that lists them. The CAS number and the Mathias–Copeman constants for PSRK
(unless they are poor), the SMILES string and the groups are filled in; formation and combustion data that are not known are NaN. Each record
carries critical properties plus the coefficients for four temperature-dependent
correlations:

| Property | Equation form |
|---|---|
| Vapor pressure | Extended Antoine / DIPPR-101: `exp(C1 + C2/T + C3·lnT + C4·T^C5)` |
| Enthalpy of vaporization | Watson / DIPPR-106 |
| Ideal-gas Cp | polynomial in T (eq 2) or DIPPR-107 hyperbolic (eq 1) |
| Liquid Cp | DIPPR-100 polynomial in T (eq 1) or DIPPR-114 (eq 2) |

### Adding more chemicals

`scripts/add_chemicals.py` extends the database from the
[`chemicals`](https://chemicals.readthedocs.io) package:

```bash
uv pip install chemicals          # build-time only; not a runtime dependency
python scripts/add_chemicals.py --dry-run   # preview what would be added
python scripts/add_chemicals.py             # append to puredata.json
```

`scripts/repair_puredata.py` corrects the builtin records, which come from a MATLAB file
that is no longer available, and documents every correction. It has been applied; running it
again changes nothing.

A chemical is added if it has real vapor-pressure data plus plausible critical
properties and a parseable formula. Each correlation is taken from the **best
available source**, preferring real fitted data and falling back to estimation
only for gaps:

| Property | Preference order (real data → estimation) |
|---|---|
| Vapor pressure | Perry DIPPR-101 (exact) → Wagner / VDI (fit) → Ambrose-Walton (est.) |
| Enthalpy of vaporization | Perry DIPPR-106 (exact) → VDI PPDS (fit) → MK CSP (est.) |
| Ideal-gas Cp | Poling (exact) → TRC (fit) → Lastovka-Shaw (est.) |
| Liquid Cp | Perry DIPPR-100/114 (exact) → Zabransky (fit) → Rowlinson-Poling (est.) |
| Melting temperature | CRC → calorimetric triple point → median of other sources; none if only an estimate exists |
| Enthalpy of fusion | CRC → Joback (est.; median error 24 %) |

When a source is not already in the toolbox's equation form, its correlation is
sampled and least-squares fitted to that form (polynomials for Cp; log-linear for
Psat and Watson dHvap), and the fit is rejected if it exceeds a few-percent
tolerance. Critical properties use the best quality-ranked method (`IUPAC`,
`MATTHEWS`, `CRC`, then `PSRK`, `PD`, `YAWS`, `WEBBOOK`, `HEOS`), skipping any
value that fails a plausibility check (this recovers, e.g., phenanthrene, whose
default source reports a mis-scaled `Tc = 0.869 K`). If the sources of Tc and Pc
disagree or Zc is implausible, Tc, Pc and Vc come from one source instead. The acentric
factor is replaced by that of the vapor-pressure curve if they differ by more than 0.08.

Provenance is recorded per record: `data_source` (`builtin` vs `chemicals`),
`critical_source` (method per critical property) and `thermal_source` (source per
correlation). The script is idempotent — re-running it refreshes the imported
rows in place, never touching the original builtin components.

The runtime library has **no dependency** on `chemicals` — the script only runs
at build time to regenerate the JSON data file.

---

## Tests

Run the test suite from the project root:

```bash
uv run pytest            # or: pytest
```

The suite covers the classes, the equations of state and activity models, residual properties, VLE and LLE flashes, stability tests, bubble and dew points, phase envelopes, solubility and every row of the database. It also runs the examples and the Python code in this file.

---

## Licence

MIT, see [LICENSE](LICENSE).
