# PyPVTtool

A Python toolbox for PVT (Pressure–Volume–Temperature) calculations using cubic equations of state. It supports vapor–liquid equilibrium (VLE), liquid–liquid equilibrium (LLE), phase-stability testing, saturation-point calculations, and residual thermodynamic properties for multicomponent mixtures.

PyPVTtool is a Python port of the MATLAB/Octave `PVTtool` toolbox, exposing the same functionality through an idiomatic, snake_case NumPy/SciPy API.

---

## Installation

The project uses [`uv`](https://github.com/astral-sh/uv) for dependency management, but any PEP 517 installer works.

```bash
# With uv
uv sync                      # create .venv and install dependencies
uv pip install -e ".[dev]"   # editable install with test extras

# Or with pip
pip install -e ".[dev]"
```

Requirements: Python ≥ 3.12, NumPy ≥ 1.26, SciPy ≥ 1.12, Matplotlib ≥ 3.10.

---

## Getting Started

```python
import numpy as np
from pvttool import (
    add_components, add_mixture, add_thermo,
    stability_test, vle_flash, FlashOptions,
)

# 1. Load components from the built-in database (506 compounds)
comps = add_components(["Methane", "Ethane", "n-Decane"])

# 2. Create a mixture at T = 300 K, P = 5 MPa
mix = add_mixture(comps, T=300.0, p=5e6)
mix.mole_fraction = np.array([0.6, 0.2, 0.2])

# 3. Configure the thermodynamic model (defaults: PR EOS, vdW mixing rule)
thermo = add_thermo()

# 4. Run a phase-stability test
flag, SL, SV, result = stability_test(mix, thermo)
print(result["message"])          # -> 'Mixture is UNSTABLE...'

# 5. Run a VLE flash
y, x, V = vle_flash(mix, thermo, FlashOptions())
print(f"Vapor fraction: {V:.4f}")
```

---

## Class Reference

All classes are importable directly from `pvttool`.

| Class | Purpose | Constructor |
|---|---|---|
| `Component` | Pure-component thermodynamic properties | `Component(...)` or `Component.from_database("Methane")` |
| `BIP` | Binary interaction parameter matrices | `BIP(n)` — initialises all matrices to zero for `n` components |
| `Mixture` | Multicomponent mixture at T, P | `Mixture(components, temperature, pressure)` |
| `ThermoModel` | EOS + mixing rule + activity model selection | `ThermoModel()` — then override attributes |
| `FlashOptions` | Convergence settings for flash/stability | `FlashOptions()` — then override attributes |

### `ThermoModel` attributes

| Attribute | Default | Options |
|---|---|---|
| `eos` | `preos` | `preos`, `srkeos`, `pr78eos` |
| `activity_model` | `nrtl` | `nrtl`, `wilson`, `uniquac` |
| `mixing_rule` | `1` | 1 = van der Waals, 2 = Huron–Vidal, 3 = MHV1, 4 = MHV2 |
| `phase` | `1` | 1 = liquid Z-root, 2 = vapor Z-root |
| `fugacity_switch` | `1` | 1 = compute fugacity, 0 = skip |
| `residual_switch` | `1` | 1 = compute residual properties, 0 = skip (they are NaN); flashes skip them |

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

`add_mixture` (and the `Mixture` constructor) creates a fully-initialised `BIP` object with all matrices set to zero. Set non-zero parameters by assigning individual attributes:

```python
mix = add_mixture(comps, T, p)

# EOS kij parameters
mix.bip.eos_cons = np.array([[0.0, -0.05], [-0.05, 0.0]])

# NRTL parameters  (A + B*T + C*T² + D/T + E*ln(T))
mix.bip.nrtl_cons = np.array([[0.0, A12], [A21, 0.0]])   # [J/mol]
mix.bip.nrtl_tdep = np.array([[0.0, B12], [B21, 0.0]])
mix.bip.nrtl_alfa = np.array([[0.0, 0.3], [0.3, 0.0]])   # non-randomness
```

All BIP attributes: `eos_cons`, `eos_tdep`, `nrtl_cons`, `nrtl_tdep`, `nrtl_tdep2`, `nrtl_tdepm1`, `nrtl_tdeplog`, `nrtl_alfa`, `wilson_cons`, `wilson_tdep`, `uniquac_cons`, `uniquac_tdep`, `uniquac_r`, `uniquac_q`.

---

## API Reference

### Flash functions

| Function | Description |
|---|---|
| `vle_flash(mix, thermo, opts)` | VLE flash, vapor fraction ∈ [0, 1]; a single phase gives 0 (liquid) or 1 (vapor). Warns if it does not converge |
| `vle_flash_negative(mix, thermo, opts)` | VLE flash, vapor fraction also outside [0, 1]; NaN and a warning if there are no two phases |
| `lle_flash(mix, thermo, opts)` | LLE flash (two liquid phases), started from the phases the stability test finds |
| `bubble_pressure(mix, thermo, opts)` | Bubble-point pressure at fixed T; returns `(P_bub, y, flag)` |
| `bubble_temperature(mix, thermo, opts)` | Bubble-point temperature at fixed P; returns `(T_bub, y, flag)` |
| `dew_pressure(mix, thermo, opts)` | Dew-point pressure at fixed T; returns `(P_dew, x, flag)` |
| `dew_temperature(mix, thermo, opts)` | Dew-point temperature at fixed P; returns `(T_dew, x, flag)` |
| `phase_envelope(mix, thermo)` | The whole saturation curve, with the critical point, cricondenbar and cricondentherm; returns a `PhaseEnvelope` |

Where there is no bubble or dew point (above the critical temperature or the cricondentherm, for example), `flag` is `False` and the values are NaN.

### Stability tests

| Function | Description |
|---|---|
| `stability_test(mix, thermo)` | Michelsen VLE stability test; returns `(flag, SL, SV, result)` |
| `stability_lle_test(mix, thermo)` | Michelsen LLE stability test; returns `(flag, SL, SV, result)` |

Per-test `flag` values: `1` = stable, `2` = unstable (a trial phase with S > 1), `3` = inconclusive.
`result["overall"]`: `'stable'` | `'unstable'` | `'inconclusive'`, with a human-readable `result["message"]`.

### EOS functions

Signature: `z_liq, z_vap, fugacity, HR, props = eos(mixture, thermo)`, where `props`
is a dict of residual properties.

| Function | Description |
|---|---|
| `preos` | Peng–Robinson (1976) |
| `srkeos` | Soave–Redlich–Kwong (1972) |
| `pr78eos` | Peng–Robinson with 1978 alpha correction (better for ω > 0.491) |
| `psrkeos` | PSRK: SRK + Mathias–Copeman alpha + MHV1 (q1 = −0.64663) + UNIFAC (PSRK table) |

`psrkeos` takes the Mathias–Copeman constants from `Component.mathias_copeman`
(`mathias_copeman(cas)` looks up ChemSep's PSRK table, 350 components); without
them it is SRK. Two helpers work with any of the equations of state:

| Function | Description |
|---|---|
| `eos_vapor_pressure(component, T, thermo=None)` | A pure component's vapour pressure (PSRK by default) |
| `fugacity_coefficient_infinite_dilution(solute, solvent, x_solvent, T, P)` | A solute's fugacity coefficient at infinite dilution in a liquid |

**Residual properties** (keys of the `props` dict):

| Key | Units | Description |
|---|---|---|
| `props["HR"]` | J/mol | Residual enthalpy |
| `props["SR"]` | J/(mol·K) | Residual entropy |
| `props["GR"]` | J/mol | Residual Gibbs energy |
| `props["VR"]` | m³/mol | Residual molar volume = RT(Z−1)/P |
| `props["Cp_R"]` | J/(mol·K) | Residual isobaric heat capacity |
| `props["Cv_R"]` | J/(mol·K) | Residual isochoric heat capacity |

### Activity models

All share the signature `g_ert, gamma = model(T, x, components, bip)`.

| Function | Description |
|---|---|
| `nrtl` | Non-Random Two-Liquid |
| `wilson` | Wilson model |
| `uniquac` | Universal Quasi-Chemical |
| `unifac`, `unifac_dortmund`, `unifac_psrk`, `unifac_model(variant)` | UNIFAC group contribution: reads `Component.unifac_groups[variant]` |

**UNIFAC** (`pvttool.activity.unifac`) has six parameter tables (`UNIFAC_VARIANTS`),
each with its references (`unifac_parameters(variant).references`): `"UNIFAC"`
(original, VLE), `"UNIFAC-LLE"` (Magnussen et al. 1981), `"UNIFAC 2.0"` (matrix
completed by machine learning, Hayer et al. 2025), `"Dortmund"` (modified UNIFAC,
2016 public matrix), `"Dortmund 2.0"` and `"PSRK"`. The tables are those the
`thermo` package ships, written to `src/pvttool/data/unifac/` by
`scripts/convert_unifac.py`. `unifac_gammas(T, x, groups, variant)` and
`gamma_infinite(T, solute, solvent, x_solvent, variant)` take the groups directly.

`pvttool.groups.unifac_groups(smiles, variant)` finds a molecule's subgroups with
ugropy (optional: `pip install 'pvttool[groups]'`).

```python
from pvttool import gamma_infinite
from pvttool.groups import unifac_groups

gamma_infinite(298.15, unifac_groups("c1ccccc1"), [unifac_groups("O")])  # 2413
```

### Mixing rules

| Number | Name | Notes |
|---|---|---|
| 1 | van der Waals | No activity model needed |
| 2 | Huron–Vidal (HV) | Requires activity model |
| 3 | Modified HV-1 (MHV1) | Requires activity model (PSRK: its own q1) |
| 4 | Modified HV-2 (MHV2) | Requires activity model |

### Convenience functions

| Function | Description |
|---|---|
| `add_components(names)` | Load a list of `Component` objects from the database |
| `add_mixture(comp, T, p)` | Create a `Mixture` (equimolar, zero BIP) |
| `add_thermo()` | Create a `ThermoModel` with defaults |
| `zero_bip(comp)` | Create a zero `BIP` |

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

Run one with:

```bash
uv run python examples/01_vle_flash_methanol_water.py
```

---

## Component database

Pure-component data lives in `src/pvttool/data/puredata.json` (506 compounds) and
is loaded lazily by `Component.from_database`, which takes a name, a CAS number or a
formula, in this order. A formula that several compounds share (`C8H16`) raises a
`ValueError` that lists them. The CAS number and the Mathias–Copeman constants for PSRK
are filled in; formation and combustion data that are not known are NaN. Each record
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

The suite covers the classes, the equations of state and activity models, residual properties, VLE and LLE flashes, stability tests, bubble and dew points, and phase envelopes.

---

## Licence

MIT, see [LICENSE](LICENSE).
