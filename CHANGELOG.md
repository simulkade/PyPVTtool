# Changelog

## 1.1.0 (2027-01-02)

### Changed: SAFT-γ-Mie (H3 of the fifth audit)

* **Compounds that the groups do not describe are rejected** with a `ValueError`; they gave wrong results without a warning.
  The patterns took amides, carbamates and lactams for ketones or esters with an amine, and anhydrides and cyclic
  carbonates for ketones with an ether. Also rejected: N–N, N–O and O–O bonds, pyrrole and imidazole rings, N-alkylated
  aromatic nitrogen, lactones that are unsaturated or on an aromatic ring, and ring oxygen on an aromatic carbon. Of 2058 compounds with a boiling point in
  the CRC Handbook, 113 are affected; their vapour pressures were off by a factor of 4.4 (median; 1.26 for the others). Of the database,
  these are acetamide, N-methylacetamide, acetic anhydride, phthalic anhydride and hydrazine. No other compound's groups change.
  Groups given in `Component.groups` are used as before.
* **A `RuntimeWarning` names the pairs of groups without fitted parameters**: those that use the combining rule, and
  hydrogen-bond donors and acceptors that do not bond in the table, such as methyl ketones in water. Results do not change.
* The README gives the accuracy of calculated vapour pressures.

## 1.0.1 (2027-01-02)

Corrections from the fifth audit (`H1`, `M1`, ... are its findings). Several change results.

### Fixed: SAFT-γ-Mie

* **Carboxylic acids** (H2): `COOH` now bonds to itself between its two `H` sites, as in Haslam et al. (2020), which
  allows dimers only. Vapour pressures were 4 to 500 times too low; straight-chain acids from C4 to C10 are now within 16 %
  between Tr 0.6 and 0.8. Acetic acid (+70 to +90 %) and propionic acid (+20 %) remain poor, a limit of the model.
* **Tertiary amines** (H5): the seven fitted energies of the group `N` and its association with water, missing from
  Clapeyron.jl's table, were added from the same paper, as was the energy between the two glycol-ether groups.
* **Components without critical constants** (H1), such as those from `saft_gamma_mie_component`: flashes, bubble and dew
  points and envelopes raised `TypeError: unhashable type`. `SAFTGammaMieParameters` is now compared and hashed by identity.
* **Strongly associating compounds** (H6): vapour pressures and critical points, water's among them, no longer fail with
  `math domain error`.
* The molar mass of `[CH3][OCH2]` and `[CH2][OCH2]` is that of the ether oxygen alone (L9).

### Fixed: partitioning and solubility

* **A vapour is no longer taken for a liquid** (H4). With an equation of state, `gamma_infinite_many` and
  `solution_enthalpy` refer to the pure liquid solute at its vapour pressure where that is above `P`. Gamma at infinite
  dilution of CO₂ in water at 25 °C and 1 atm (PSRK) was 1841 and is 41.8. These two, `henrys_constant`, `transfer_enthalpy` and
  `liquid_liquid_partition` raise a `ValueError` (the batch functions: report an error) if a solvent is no liquid at `T` and `P`.
* `liquid_liquid_partition` and `octanol_water_partition` with one composition given use that composition's volume (M1); K_ow
  was about 30 % too high with dry octanol. Invalid compositions raise a `ValueError`.
* `partition_many` with one `BIP` per solute uses their solvent parameters in the solvents' equilibrium (M3), and raises a
  `ValueError` if they differ and `bip_solvents` is not given.
* `solubility_many` reports an error for a solute without melting data, where it assumed a liquid (M4). Give `ln_f=0` for
  a liquid. `solid_solubility` and `solubility_many` no longer need `dH_fus` above the melting point.
* `neutral_fraction` rejects an ampholyte mapping with a `base` value above an `acid` value, as it does for a tuple (M2). It left
  out the zwitterion. The documentation now says which constants are meant.
* `transfer_enthalpy` with `gamma_phi` does not need the solute's vapour pressure (L1).

### Fixed: other

* Results that hold arrays (`EOSResult`, `VLEResult`, `LLEResult`, `PartitionResult`, ...) are compared by identity; `==`
  raised a `ValueError` (L2).
* `scripts/build_cpa.py` can be imported again, and rebuilds the entries it added before (M5).
* The README said that the GC-PC-SAFT groups do not cover water (L6).

## 1.0.0 (2027-01-02)

Clean-break API modernization. See [MIGRATION_1_0.md](MIGRATION_1_0.md) for complete before/after migration guidance.

### Breaking changes

* **`ThermoModel` literals and booleans**: replaced integer `mixing_rule` (1–7) with `"vdw"`, `"hv"`, `"mhv1"`, `"mhv2"`, `"ws"`, `"umr"`, `"vtpr"`; integer `phase` (1/2) with `"liquid"` / `"vapor"` (also in `phase_properties` and monomer-fraction helpers); and `fugacity_switch` / `residual_switch` with boolean `compute_fugacity` / `compute_residuals`, all validated in `__post_init__`.
* **`EOSResult` replaces the 5-tuple**: every EOS function now returns a frozen `EOSResult(z_liq, z_vap, Z, fugacity, HR, SR, GR, VR, Cp_R, Cv_R, dP_dT, dP_dv)`.
* **Structured flash and saturation results**: `vle_flash` / `vle_flash_negative` return frozen `VLEResult(y, x, beta_v, state, converged)`; `lle_flash` returns frozen `LLEResult(x1, x2, beta, split, converged)` with `(1 - beta) * x1 + beta * x2 == z`; `bubble_pressure`, `bubble_temperature`, `dew_pressure`, and `dew_temperature` return frozen `SaturationResult(T, P, incipient, converged)`.
* **`Component` cleanup**: renamed `unifac_groups` → `groups` (and `from_critical(..., groups=)`), `uniquacR` / `uniquacQ` → `uniquac_r` / `uniquac_q`.
* **Removed `pvttool.tools`**: deleted `add_components`, `add_mixture`, `add_thermo`, and `zero_bip` in favor of `Component.from_database_array`, `Mixture`, `ThermoModel`, and `BIP`.
* **Curated top-level `pvttool.__all__`** (79 symbols): specialist EOS, activity/UNIFAC, enthalpy, batch, unit-conversion, and volume helpers remain exported from `pvttool.eos`, `pvttool.activity`, and `pvttool.volume`.
* **Module relocation**: moved `eos_vapor_pressure` and `fugacity_coefficient_infinite_dilution` from `pvttool.eos.psrk` to `pvttool.eos.properties` (re-exported from `pvttool.eos` and `pvttool`).

### Added

* `Component.from_smiles(..., estimate_psat=True)` synthesizes Lee–Kesler `psat_coefs` when non-database `(Tc, Pc, acentric_factor)` are supplied.
* `MIGRATION_1_0.md` migration guide for downstream repositories.

### Fixed

* Regenerated `tests/data/baseline.json` via `tests/make_baseline.py` to incorporate the `v0.5.0` `identifiers.json` group updates (`NIST`/`VTPR` tables, `2-Hexanone` `CH3CO` group, and `1-Hexanal` `UNIFAC-LLE` groups); all other entries match to machine precision.
* Fixed truthiness bug in `pvttool.flash._fluid.ln_phi` when mapping `STABLE` to `LIQUID`.

## 0.8.0 (2027-01-02)

### Added

* **Heteronuclear SAFT-γ-Mie group-contribution EOS (`pvttool.eos.saft_gamma_mie`)**:
  * Pure-Python NumPy/SciPy implementation of Lafitte et al. (2013), Papaioannou et al. (2014), and
    Dufal et al. (2015) with Barker–Henderson Mie effective diameters, exact forward-mode derivatives
    (no finite differences), and the shared Michelsen (2006) modified-Newton association solver.
  * Neutral organic and small-molecule parameter table (`src/pvttool/data/saft_gamma_mie.json`, built
    reproducibly by `scripts/build_saft_gamma_mie.py` from Clapeyron.jl / GCIdentifier.jl MIT tables):
    59 groups (45 with RDKit SMARTS), 588 unlike pairs, 268 association pairs, covering 267/505 database
    compounds with 0 MW mismatches (ionic groups excluded).
  * Public API: `SAFTGammaMieGroup`, `SAFTGammaMieParameters`, `saft_gamma_mie_parameters`,
    `extend_saft_gamma_mie`, `saft_gamma_mie_groups`, `saft_gamma_mie_component`,
    `saft_gamma_mie_model`, `saftgammamieeos`, and `saft_gamma_mie_monomer_fraction`.
  * Full `_pure_vapor_pressure` and `_estimate_critical` hooks for seamless integration with flashes,
    saturation curves, `phase_properties`, and `pvttool.activity.partition`.
* **Extensible GC-PC-SAFT (`GCPCSAFTParameters`, `gc_pcsaft_table`, `extend_gc_pcsaft`)**:
  * Custom and fitted functional groups, binary `k_ab` overrides, and SMARTS priority orders can now
    be passed to `pcsaft_model(..., gc_table=...)`, `pcsaft_monomer_fraction`, and GC helper functions
    without mutating the built-in table.
* **Expanded pure PC(P)-SAFT, GC-PC-SAFT, and sCPA parameter databases**:
  * `src/pvttool/data/pcsaft.json` expanded from **105 to 457** pure components by incorporating FeOs's
    `esper2023.json` (Esper et al. 2023) beneath the classical Gross (2001–2006) entries (all 105
    original sets preserved verbatim; all 457 entries validated against `puredata.json` vapor pressures
    and liquid densities). General `(na, nb, nc)` association site tuples are now preserved under `"sites"`.
  * `src/pvttool/data/gc_pcsaft.json` upgraded to `rehner2023_homo.json` (Rehner, Bauer & Gross 2023
    induced cross-association acceptor sites on `CH=O`, `>C=O`, `OCH3`, `OCH2`, `HCOO`, `COO`) plus
    `H2O` (Gross & Sadowski 2002), bringing GC-PC-SAFT to 23 groups.
  * `src/pvttool/data/cpa.json` expanded from **14 to 22** associating sCPA parameter sets via
    reproducible `scripts/build_cpa.py` (Clapeyron.jl MIT tables): added `Hydrogen sulfide`,
    `Formic acid`, `1,2-Propylene glycol`, `Methylamine`, `Ethylamine`, `Diethylamine`,
    `2-Methyl-2-propanol`, and `Phenol` (all `< 8.1%` max vapor-pressure error; non-associating
    hydrocarbons intentionally excluded so `cpaeos` reduces identically to `srkeos`).
* **`volume_shift` guard** extended to reject `pvttool.eos.pcsaft*` and `pvttool.eos.saft_gamma_mie*`.

### Changed

* Refactored `src/pvttool/eos/pcsaft.py` (1,705 LOC) into the modular `src/pvttool/eos/pcsaft/`
  subpackage (`parameters.py`, `polar.py`, `gc.py`, `pure.py`, `core.py`, `__init__.py`), preserving
  full backwards compatibility for all public and test-internal symbols.
* Note on **Oishi–Prausnitz UNIFAC-FV**: intentionally omitted after quantitative verification showed
  that Oishi–Prausnitz Eq. 11 violates Gibbs–Duhem on non-polymer mixtures and every free-volume UNIFAC
  variant (Elbro, Oishi–Prausnitz, Flory-FV, Kontogeorgis GK-FV) degrades aqueous mixtures due to
  water's small reduced volume (`v_tilde ≈ 1.015`). Elbro entropic-FV (`unifac_fv`) remains the sole
  free-volume UNIFAC variant with its aqueous `RuntimeWarning`.

## 0.7.0 (2027-01-02)

### Added

* **Improved liquid molar volumes (`pvttool.volume`)**:
  * `costald_liquid_volume` (Hankinson–Thomson 1979) and `method="costald"` option on `saturated_liquid_volume`.
  * `group_liquid_volume` estimating liquid molar volumes from original-form Bondi UNIFAC subgroup volumes
    (no RDKit / ugropy required at runtime).
  * `liquid_molar_volume` with fallback order: corresponding states from `Vc` → Bondi group volume →
    `R Tc z_RA / Pc`.
  * `gamma_phi` and `unifac_fv_model` now fall back to `group_liquid_volume` when `Vc` is missing
    (including exact temperature derivatives for `unifac_fv_model`).
* **Solid-state thermodynamics (`pvttool.activity.solubility`, `Component`)**:
  * `dCp="entropy"` (Yalkowsky / Walden `dCp = dH_fus / Tm`) option on `solid_fugacity_ratio`,
    `Component.solid_fugacity_ratio`, and `solid_solubility`, guaranteeing `ln(f_S / f_L) <= 0` for all `T < Tm`.
  * `solid_vapor_pressure` and `Component.solid_vapor_pressure` for sublimation vapor pressures.
* **Lightweight ionizable organics (`pvttool.activity.speciation`)**:
  * `neutral_fraction`, `apparent_partition` (with optional `delta_log_K_ion`), `apparent_solubility`,
    and `apparent_air_water_partition` using overflow-safe log-space Henderson–Hasselbalch speciation for
    monoprotic/polyprotic acids and bases and ampholytes/zwitterions.
  * `salting_out` for Setschenow ionic-strength corrections (`"solubility"`, `"partition"`, `"activity"`).
* **Exact per-component `_ln_gamma_dT` hooks** on `nrtl`, `uniquac`, `wilson`, `unifac_model`, and `unifac_fv_model`.
* **Unified partitioning, Henry's law, transfer enthalpies, batch screening & unit conversions (`pvttool.activity.partition`)**:
  * `PartitionResult`, `henrys_constant` (`"concentration"` / `"mole_fraction"`), and `air_liquid_partition`
    supporting activity models, `gamma_phi`, and any EOS (no separate `Psat` required for EOS).
  * `liquid_liquid_partition` and `octanol_water_partition` with self-consistent mutual-solubility LLE,
    EOS support, and optional `compute_enthalpy=True`.
  * `transfer_enthalpy`, `air_liquid_transfer_enthalpy`, and `solution_enthalpy` (liquid and solid).
  * Generalized `gamma_infinite_many` (accepting `Component`s, UNIFAC tables, callable activity models, and
    EOS `ThermoModel`s), plus `solubility_many` and `partition_many`.
  * Vectorized concentration conversion helpers: `mole_fraction_to_molar`, `molar_to_mole_fraction`,
    `molar_to_mass_conc`, `mass_conc_to_molar`, `mole_fraction_to_mass_conc`, `mass_conc_to_mole_fraction`.

## 0.6.1 (2027-01-02)

### Fixed

* **PC-SAFT solvation and induced cross-association** (`PCSAFTParameters.resolved_sites`, `_MixturePars._set_sites`):
  sites with zero `epsilon_k_ab` or `kappa_ab` are no longer dropped before cross-association combining or
  `cross_assoc` overrides are applied. Pairs without an override still yield zero bonding when either parameter is zero.
* **UNIFAC-FV documentation and aqueous warning**: clarified that Elbro entropic UNIFAC-FV replaces the entire
  Staverman-Guggenheim combinatorial term and is intended for non-aqueous asymmetric / hydrocarbon / polymer mixtures
  (not aqueous partitioning). Added a `RuntimeWarning` when water (`H2O` subgroup, variant-aware) is present in a
  mixture.
* **Repaired critical volumes (`Vc` / `Zc`) in `puredata.json`** via `scripts/repair_puredata.py` for Chloroethane,
  Cyanogen, Formamide, n-Octadecane, n-Eicosane, Phenol, p-Cresol, o-Cresol, and N,N-Dimethylaniline against consensus
  IUPAC/CRC/PSRK values and experimental liquid molar volumes.
* **CPA and PC-SAFT low-pressure vapor root tolerances**: lowered the initial `xi` clamp in CPA to `1e-30`, scaled
  `tol_f` with `P_spec` (for `P_spec > 0`), and switched bracket/step tolerances to purely relative checks (`1e-12`),
  fixing CPA vapor root collapse at `P <= 1e-11 Pa` (e.g., SVOCs such as acetic acid and water).
* **Monomer-fraction option forwarding**: `pcsaft_monomer_fraction` now inherits and forwards `use_gc_kij` from
  `thermo.eos` (with default `None`); `cpa_monomer_fraction` now defaults `combining_rule` to `None` so an explicit
  `"CR1"` is never silently overridden by `"ECR"`.
* **Near-azeotropic `phase_envelope` stall on `gcpcsafteos`** (`n-Hexane/Acetone`): critical-point mirror jump now
  tries fixing `ln K_main` when fixing `ln P` fails.
* **`_in_two_liquids` underflow guard** (`pvttool.activity.lle`): evaluates solute activity in whichever equilibrium
  phase has the larger `x[0]`, preventing `math.log(0.0)` domain errors for ultra-hydrophobic solids.
* **`volume_shift` and `phase_properties(..., volume_shift=...)` guard**: now reject `vtpreos`, `cpaeos`, `pcsafteos`,
  and `gcpcsafteos` (in addition to `gamma_phi`) to prevent double-shifting or shifting non-cubic EOS volumes.
* **PC-SAFT vapour densities at low pressure** (packing fraction below about 1e-4) had a relative error of up to 1.5e-8,
  and small residual properties one of up to 0.7 %: the search for the density stopped at an absolute tolerance.
* **PC-SAFT and CPA where only an absent component bonds**: at `x = 0` exactly, a donor in a solvent that is only an
  acceptor lost its association term (φ∞ 12 times too high in an example). No shipped parameter set is affected.
* **`Component.from_smiles` with a given `Tc`, `Pc` or `acentric_factor`** for an estimated compound kept the vapour
  pressure of the estimated constants, which could exceed `Pc`. The given values now replace the estimates throughout;
  without `acentric_factor`, it follows from the boiling point. For a database compound the measured correlations stay,
  with their range cut at the new `Tc`. A `Tb` that is not used gives a `UserWarning`.
* **Association scheme `"3B"`** had two donors and one acceptor; it now has one donor and two acceptors, as in an alcohol.
  This matters only for cross-association with the one-sided schemes (`"1N"`, `"2N"`, `"1P"`). No shipped set uses it.
* A state without a density root in CPA or PC-SAFT no longer stops a flash with a `ValueError`; it counts as a failed
  trial (`DensityRootError`, a `ValueError`, from the equation itself).

### Added

* **`pvttool.__version__`** exposed via `importlib.metadata` (with package fallback).
* **`cpaeos` warns** (`RuntimeWarning`) about a compound with an OH or NH group that has no CPA parameters, and is
  therefore taken for one without hydrogen bonds (phenol, for example).
* **`phase_envelope` warns** (`RuntimeWarning`) where the curve does not close. For methane-rich mixtures with n-butane
  and n-decane, UMR-PRU, VTPR and PSRK predict that the liquid splits in two at low temperature, and the curve ends
  there.
* `estimate_component` takes measured `Tc`, `Pc`, `acentric_factor` and `Vc`.

### Changed

* **PC-SAFT is 15 to 40 times faster**: one evaluation of ethanol/water takes 0.47 ms instead of 6.9, of acetone/CO2
  0.25 ms instead of 9.7, and a flash of ethanol/water 0.11 s instead of 1.7. All that depends on temperature and
  composition is computed once per call, and the derivatives with respect to density and composition are in closed
  form. Donor and acceptor sites that are equally bonded by symmetry are solved as one, and the parameters of a
  mixture are cached. Apart from the fix above, results agree with the previous ones to 2e-12 in ln φ and Z.
* CPA is about 2.5 to 3 times faster for associating mixtures, by the same solver for the association equations.
* Marked heavy sweep, envelope, and VLLE tests as `@pytest.mark.slow` so `pytest -m "not slow"` finishes quickly.
* The tests run without the optional packages; those that need RDKit or ugropy are skipped.

## 0.6.0 (2027-01-02)

### Added

* **Three-phase VLLE flash (`vlle_flash`, `VLLEResult`)** in `pvttool.flash.vlle` (Phase C item 4):
  sequential Michelsen (1982) stability testing and Gibbs-monotone multiphase splitting handling
  all five phase states (`"L"`, `"V"`, `"VL"`, `"LL"`, and `"VLL"`). Uses a log-space active-set
  damped Newton multiphase Rachford–Rice solver (`_solve_rr3`), scaled modified-Newton Gibbs-energy
  minimization, dominant-eigenvalue acceleration, tight near-pure corner starts, and canonical liquid
  phase ordering. Works with any EOS including `gamma_phi`, `psrkeos`, `umrprueos`, `vtpreos`,
  `cpaeos`, `pcsafteos`, and `gcpcsafteos`. Added an optional backward-compatible `refs` parameter
  to `stability.run_trial` for testing 2-phase equilibria against a third phase.

* **Fast pure-cubic saturation initializers (`pvttool.eos.pure`)** (Phase C item 4): replaced
  `np.linalg.eigvals` companion-matrix root finding with a cancellation-free closed-form
  shifted-variable (`y = Z - B > 0`) Cardano/trigonometric root solver using Vieta deflation (avoiding
  tiny-`B` discriminant cancellation while preserving overflowed-row isolation), and replaced the
  Wilson initial guess with a universal 2-piece degree-16 Chebyshev superancillary in
  `theta = b R T / a(T)` (max error `2.7e-8` for `PR`/`PR78`, `5.3e-8` for `SRK`), keeping `_solve`
  and `_roots` signatures unchanged and giving an about 10× speedup on large pure-component batches.

* **PC(P)-SAFT and homosegmented GC-PC-SAFT equation of state (`pcsafteos`, `gcpcsafteos`,
  `pcsaft_model`, `PCSAFTParameters`, `PCSAFT_SCHEMES`, `pcsaft_parameters`,
  `pcsaft_monomer_fraction`, `gc_pcsaft_groups`, `gc_pcsaft_parameters`, `gc_pcsaft_kij`,
  `gc_pcsaft_bip`, `gc_pcsaft_component`, `Component.from_pcsaft`)** in `pvttool.eos.pcsaft`
  (Phase C item 3): pure-Python NumPy/SciPy implementation of BMCSL hard-sphere (with removable
  singularity series for low density), hard-chain, dispersion (with symmetric `k_ij(T)`),
  Wertheim association (reusing the Michelsen 2006 solver from `cpa.py`), dipolar (Gross &
  Vrabec 2006), quadrupolar (Gross 2005), and dipole–quadrupole (`DQ35`/`DQ44`, Vrabec & Gross
  2008) contributions with exact forward-mode/hyper-dual derivatives (including infinite-dilution
  limits). Ships 105 published pure-component parameter sets in `data/pcsaft.json` (auto-loaded
  onto `Component.pcsaft`), plus 22 homosegmented Sauer, Stavrou & Gross (2014) groups with
  lazy-RDKit SMARTS fragmentation and 134 Rehner et al. (2023) binary group `k_ij` pairs in
  `data/gc_pcsaft.json`. Built-in `eos_vapor_pressure`, `Fluid`, and `saturation` hooks estimate
  EOS critical constants and pure vapor pressures so critical-constant-free GC-PC-SAFT
  components work across all flash and phase-envelope routines.

* **Simplified CPA equation of state (`cpaeos`, `cpa_model`, `CPAParameters`, `CPA_SCHEMES`,
  `cpa_parameters`, `cpa_monomer_fraction`)** in `pvttool.eos.cpa` (Phase C item 2):
  SRK physical term combined with Wertheim's association term using the simplified radial
  distribution function (`g = 1 / (1 - 1.9 eta)`), Michelsen & Hendriks (2001) / Michelsen (2006)
  modified-Newton association solver, safeguarded volume root solver in `xi = b / v`, CR-1 and ECR
  combining rules with optional `cross_assoc` overrides, exact analytical/Taylor-jet temperature
  derivatives, and 14 published pure-component sCPA parameter sets in `data/cpa.json` (water,
  C1–C6/C8/C10 alcohols, ethylene glycol, acetic acid, propionic acid, and CO₂), auto-loaded onto
  `Component.cpa` (non-associating components fall back to SRK).

### Fixed

* **Wong–Sandler (`mixing_rule = 5`) where a component has `x = 0`**: the fugacity coefficient of the absent component
  was that of a pure fluid, without its activity coefficient. `fugacity_coefficient_infinite_dilution` was therefore
  wrong by a factor of 5 to 18 (acetone in water at 350 K: 0.53 instead of 9.4).
* **`solid_solubility` could return a solute-rich liquid instead of the solubility**, up to 180 times too high
  (n-octadecane in methanol at 300 K: 0.895 instead of 0.0050). It now gives the first composition, from the solvent's
  side, at which the solid or a second liquid appears.
* **CPA parameters of 2-propanol, 1-hexanol, 1-octanol and 1-decanol** were not those of a published table. They are now
  from Folas (PhD thesis, DTU, 2006, Table 1.4: 2-propanol, 1-octanol) and Oliveira et al. (Fluid Phase Equilib. 267
  (2008) 83, Table 2: 1-hexanol, 1-decanol), with the `Tc` used in each fit. The largest vapour-pressure error for
  1-hexanol falls from 12.5 % to 2.5 %, and for 2-propanol from 8.1 % to 0.3 % (Tr 0.55–0.85).
* **`gcpcsafteos` without RDKit** used the pure-component PC-SAFT parameters without saying so. It now raises an
  `ImportError`, unless the components have `unifac_groups["GC-PC-SAFT"]`. With RDKit, a component that the groups do
  not cover (water, acetic acid) still takes its `Component.pcsaft`, now with a `RuntimeWarning`; so do its pairs that
  are left at `k_ij = 0`, also in `gc_pcsaft_bip`. `pcsafteos` does not need RDKit for a component with its own
  parameters.
* **Methanol in GC-PC-SAFT** was taken for an ether's OCH3 group, without a hydrogen bond (in n-hexane at 320 K, x = 0.5:
  φ = 40.7 instead of about 0.6). The groups no longer cover it. `gc_pcsaft_groups` also compares the mass of the groups
  with that of the molecule, and raises a `ValueError` where they differ.
* **`Component.from_smiles` with given critical constants** set `MW` to the mass of the lightest isotopes instead of the
  average molar mass (DDT: 351.91 instead of 354.49 g/mol).
* **UNIFAC-FV with the Dortmund, Dortmund 2.0 and NIST tables** gave wrong free volumes, because their `R` are fitted and
  not van der Waals volumes. `unifac_fv_model` and `unifac_fv_gammas` now raise a `UnifacError` for them.
* **`activity_lle_flash` and `vlle_flash` where three liquids form** (nitromethane, n-hexane and water, for example)
  returned two of them with `converged = True`. Neither solves for three liquids; both now test the two against a third,
  and return them with a `RuntimeWarning` and `converged = False`.
* **`vlle_flash` reported some correct two-phase results as not converged**: it took one of the two phases, which are
  equal in fugacity only to `FlashOptions.accuracy`, for a third one. The test now allows for the error of the split.
* **Melting data.** `Tm` came from the first source at hand, often an unchecked collection, and some values were impossible:
  vinylacetylene 476 K (its `Tc` is 454 K), 2-heptanol 354 K, hydrogen chloride 204 K instead of 159 K. It now comes from
  the CRC Handbook or a calorimetric triple point where there is one; 40 compounds change by more than 3 K
  (3-methylpentane: 155 to 110 K, oxalic acid: 375 to 463 K, perfluorohexane: 226 to 187 K). **17 compounds now have no
  `Tm`**, so their `solid_fugacity_ratio` is NaN at every temperature: for 11 it was Joback's estimate, for 5
  (vinylacetylene, ethyl isopropyl ether, ethyl isopropyl ketone, 2-heptanol, terephthalic acid) no source is credible,
  and helium is not solid at 1 atm.
* **Estimated enthalpies of fusion are marked.** 184 of the 487 `dH_fus` are Joback's estimates (median error 24 %, one in
  five over 50 %), which was not stated. The `thermal_source` column now gives the source of each `Tm` and `dH_fus`
  (`Hfus:Joback(est)`).

### Changed

* **Python 3.13** or newer is required.
* **`solid_solubility` states.** `"lle"` is now also the result for a solid, where a second liquid appears before the
  solid does; `lle` then holds both liquids at that point (`beta = 0`). `"slle"` is only for a mixed solvent that is
  itself two liquids, and `x1` is then the overall composition at which both are saturated with the solid. `"fail"`
  (with a `RuntimeWarning`) is new: no solution was found, or a liquid solute was given with solvents that do not mix.
  For a liquid solute `x1` is the composition at which the liquid splits, not that of an equimolar feed's lean phase.
  One solvent is solved by `binary_solubility`.
* `binary_solubility` takes `Component` objects with a UNIFAC table, as well as subgroups.
* `activity_lle_flash` solves the split once from each distinct trial phase: 3 times faster on average, with the same
  results.
* **Exact analytical / Taylor-jet derivatives in `_cubic.py` and `gamma_phi`** (Phase C item 1):
  retired the `_DT = 0.1 K` and `_DT = 0.5 K` finite-difference steps in favor of a pure-NumPy
  2nd-order scalar Taylor jet (`pvttool._jet.Jet2`) and exact `._dT` hooks across:
  - all built-in activity models (`nrtl`, `wilson`, `uniquac`, all 8 `UNIFAC` variants, `unifac_fv`,
    and the `UMR-PRU` / `VTPR` `gE` models);
  - all cubic alpha functions (`soave_alpha`, Mathias–Copeman in `psrk.py`, Twu 1991 in `vtpr.py`),
    eliminating the Mathias–Copeman $T = T_c$ finite-difference straddling kink;
  - `ppr78._kij` (also avoiding 3× redundant `|kij| > 1` warnings per `ppr78eos` evaluation);
  - all 7 mixing rules via `mix_parameters_dT` (including Wong–Sandler `b(T)` via Helmholtz $A^R$);
  - extended-Antoine `ln Psat` derivatives in `gamma_phi`.
  Custom user-supplied `activity_model`, `alpha`, `kij`, or overridden `vapor_pressure` callables
  without `._dT` remain supported via an adaptive central-difference fallback.

## 0.5.0 (2027-01-01)

Predictive cubic-gE and free-volume activity models, SMILES-first lookup, melting data, and multicomponent
activity LLE / co-solvent solid solubility.

### Added

* **Wong–Sandler mixing rule (`mixing_rule = 5`)** in `pvttool.mixing_rules`: combines exact quadratic
  low-pressure second-virial composition dependence with high-pressure `gE` matching. `mix_parameters` now
  returns `(a, b, alpha_bar, b_bar)` and `eos._cubic.evaluate` handles non-linear and temperature-dependent
  `b(T, x)` via the Helmholtz residual energy `A^R(T, V)`.
* **UMR-PRU equation of state (`umrprueos`, `umr_pru_model`)** in `pvttool.eos.umr`: Peng–Robinson (1978)
  with the Universal Mixing Rule (`mixing_rule = 6`, `q1 = -0.53`), quadratic covolume `b_ij`, and
  Staverman–Guggenheim + UNIFAC residual `gE` (default table `"PSRK"`).
* **VTPR equation of state (`vtpreos`, `vtpr_model`, `twu_pr`)** in `pvttool.eos.vtpr`: Volume-Translated
  Peng–Robinson with the Twu (1991) alpha function and Péneloux-type volume translation (`vtpr_twu.json`,
  Pina-Martinez et al. 2019; 22 poor rows excluded via `POOR_TWU_PR`, falling back to PR78 Soave and
  Yamada–Gunn shift), the VTPR mixing rule (`mixing_rule = 7`, `q1 = -0.53087`, `b_ij = ((b_i^3/4 + b_j^3/4)/2)^4/3`),
  and the residual-only `"VTPR"` UNIFAC table (`form="residual"`). Added optional `volume_shift` support to
  `eos._cubic.evaluate` and `twu_pr` / `volume_translation` fields to `Component`.
* **Modified UNIFAC (NIST) (`"NIST"`, `unifac_nist`)**: added the 2015 NIST-evaluated modified UNIFAC table
  (`data/unifac/nist.json`, fixing `thermo`'s main-group collisions for `CCl4` -> 24 and `ACCl` -> 25),
  group assignments in `identifiers.json` (413 components; 348 for `"VTPR"` including gases), and SMILES
  mapping in `pvttool.groups`.
* **Entropic free-volume UNIFAC (`unifac_fv`, `unifac_fv_gammas`, `unifac_fv_model`)** in
  `pvttool.activity.unifac`: Elbro–Fredenslund–Rasmussen free-volume combinatorial correction using
  `v_i - 15.17e-6 * r_i` and `saturated_liquid_volume`.
* **Melting data in `puredata.json`**: added `Tm` (505 components) and `dH_fus` (487 components) via
  `scripts/repair_puredata.py` and `scripts/add_chemicals.py`. Added `Component.Tm`, `Component.dH_fus`,
  and `Component.solid_fugacity_ratio(T, dCp=0.0)`.
* **SMILES-first component resolution (`Component.from_smiles`)**: checks `identifiers.json` by exact
  SMILES (and RDKit canonical SMILES when `rdkit` is installed), supports overrides and externally supplied
  `(Tc, Pc, acentric_factor, Vc, Tm, dH_fus, MW)`, and falls back to `estimate_component`. Extended
  `Component.from_critical` (`Vc`, `Tm`, `dH_fus`, `smiles`) and `estimate_component` (`Tm`, `dH_fus`).
* **Multicomponent `activity_lle_flash` and co-solvent `solid_solubility`** in `pvttool.activity.lle`:
  Michelsen TPD stability testing and Gibbs-monotone two-phase split for arbitrary activity models or UNIFAC
  tables, reporting infinite-dilution `gamma1`/`gamma2` for trace (`z_i = 0`) components, plus co-solvent SLE
  with SLLE detection.

## 0.4.1 (2027-01-01)

Correctness, validation and hygiene fixes from Round-2 auditing.

### Fixed

* **`estimate_component` (`pvttool.groups`)**: validates that `Tb` (if supplied) is positive and finite
  (`ValueError`), rejects molecules past the parabolic turnaround of Joback's `Tc` formula (`sum(dT) > 0.4825`)
  as well as implausible `Tc`, `Pc`, `Zc` (when `Vc` is finite) and Lee–Kesler `omega` (`NoGroups`), and warns
  near the upper size limit (`omega > 1.0` or `sum(dT) > 0.40`).
* **`TieBreak` and MILP caching (`pvttool.groups`)**: `TieBreak.solve_one_problem` now enforces
  `not_valid_solutions` exclusion constraints (preventing an infinite loop when `search_multiple_solutions=True`).
  Raw ugropy fragmentations are now cached by `(smiles, model_name)` so `UNIFAC`, `UNIFAC 2.0`, `UNIFAC-LLE`
  share one solve and `Dortmund` / `Dortmund 2.0` share one solve.
* **`ppr78eos` / `ppr78_kij`**: validates `T > 0` and finite, guards `A == 0` in the interaction table, and emits
  a `RuntimeWarning` when predicted `|kij| > 1.0` (e.g. alkyne/alkene pairs extrapolated far from 298.15 K).
* **`gamma_phi`**: uses a narrowed central or backward temperature difference near `Tc` so liquid residual
  properties no longer raise `VapourPressureError` at `T = Tc - 0.1 K`; documents the low-`Tr` assumption for
  liquid `HR` and `Cp_R`.
* **`phase_envelope` and `volume_shift`**: raise a clear `ValueError` for `gamma_phi`, and `volume_shift`
  raises `ValueError` when a component lacks a positive finite `Vc`.
* **Core edge cases**: `wilson` accepts Python lists for `x`; `unifac` rejects empty/negative groups,
  non-positive `r` or `q`, and non-positive/non-finite `T` (including in `gamma_infinite_many` and
  `excess_enthalpy_infinite_many`); `_cp_ig_1` guards `c2 = 0`, `c4 = 0` and overflow; DIPPR-114 `_cp_liq_2`
  returns `NaN` at or above `Tc`; `solid_fugacity_ratio` warns when constant-`dCp` extrapolation gives
  `ln(f_S / f_L) > 0` below `Tm`.
* **Database metadata**: removed formula-clashing synonyms (including shadowed `c3h6` and `c6h15n`) from
  `identifiers.json`, and removed the faulty `Diisopropyl Ether / Water` NRTL row (`108-20-3 7732-18-5`) from
  `interactions.json`. Updated `scripts/build_identifiers.py` to keep both filtered.
* **Tests**: added `@pytest.mark.slow` marker for wide sweeps and full-database/example tests, plus regression
  tests for all fixes above.

## 0.4.0 (2027-01-01)

The models work from the components' names, and give total properties. One correction changes results: see below.

### What changes

* **`unifac_groups` gives the published groups where several decompositions are equally small.** It took
  whichever ugropy found first. Methyl ketones, methyl ethers, methyl sulfides and some amines and ring ethers
  change: 2-butanone was 2 CH3 + CH2CO and is CH3 + CH2 + CH3CO, and its activity coefficient at infinite dilution in water
  goes from 55 to 32 (original UNIFAC). Of 1478 random molecules, 99.7 % now agree with DDBST's assignment
  (before: 92.6 %), and 96.9 % for Dortmund (91.1 %); none of those that agreed before changed. Groups you stored from
  an earlier version should be computed again.
* `Component.unifac_groups`, `uniquacR` and `uniquacQ` are filled in for database components; they were empty.
* `uniquac` raises a `ValueError` if a component has no r or q; it returned NaN.
* The critical volume of hydrazine is 96.1 cm³/mol (it was 158).

### Added

* **Groups in the database**: UNIFAC for 429 components, Dortmund for 416, PSRK for 460 (with the gases), UNIFAC-LLE for 311 and
  E-PPR78 for 198. `psrkeos` and the UNIFAC models need names only. Also `Component.smiles`.
* **Names**: components are also found by other names ("isopropanol", "MTBE", "butane"), `Component.search` finds
  them by a part of a name, and an unknown name's error suggests similar ones.
* **`gamma_phi`**: an activity model with an ideal gas, in the form of an equation of state, so every flash, bubble and dew
  point and stability test works with it.
* **`ppr78eos`** and `ppr78_kij`: the predictive E-PPR78 equation of state.
* **`BIP.from_database`**: fitted kij for Peng-Robinson, and NRTL and UNIQUAC parameters, from ChemSep.
* **`phase_properties`**: density, H, S, G, U, Cp, Cv, speed of sound, Joule-Thomson coefficient, expansivity and
  compressibility of a phase; and **`volume_shift`**, which brings the median error of liquid volumes at 298 K from 4.5 to 2.5 % for
  Peng-Robinson and from 15 to 3.2 % for SRK (287 components).
* **`pvttool.groups.estimate_component`**: a component from its SMILES string, by Joback and Reid's method.
* The equations of state return `dP_dT` and `dP_dv` with the residual properties.

### Known problems

* The cubics' speed of sound in liquids is 10 to 20 % low for hydrocarbons, and far off for water.
* `BIP.from_database`: where NRTL and UNIQUAC both have diisopropyl ether and water, they disagree (gE/RT of 0.32 and 0.87 for the
  equimolar mixture); the NRTL row looks wrong.

## 0.3.0 (2027-01-01)

New functions for solubility and partitioning. No result of 0.2.0 changes.

### Added

* `unifac_excess_enthalpy`, `excess_enthalpy_infinite` and `excess_enthalpy_infinite_many`: enthalpies of mixing and
  of solution from the exact temperature derivative of UNIFAC's ln γ. They replace finite differences of
  `gamma_infinite`.
* `binary_solubility` takes any activity model in place of a UNIFAC table, with components and a `BIP` in place of
  subgroups. A model that predicts three liquids gives the gap nearest to the pure solvent.
* `solid_fugacity_ratio(T, Tm, dH_fus, dCp=0)`: the `ln_f` of a solid for `binary_solubility`. It returns the
  logarithm.
* `partition_coefficient` and `air_water_partition`, from activity coefficients and molar volumes.
* `saturated_liquid_volume`: Yamada and Gunn's equation, from the critical volume or from one known volume.

### Known problems

* The enthalpies of solution in water are only as good as the table. For ethanol at 298 K, Dortmund gives −3.7 kJ/mol and
  the tables without temperature-dependent interactions a positive value; measured is about −10 kJ/mol.
* The critical volume of hydrazine in the database (158 cm³/mol, Zc = 0.43) is doubtful.

## 0.2.0 (2027-01-01)

Corrections to the models, the phase-equilibrium routines and the component database. **Many results
change**; they are listed below, compared with commit `9138e6b`, the last state of 0.1.0.

Changed by less than 1e-4, through the gas constant and the critical constants: the fugacity coefficients of `preos`,
`pr78eos` and `srkeos` (with a symmetric kij), and binary NRTL, Wilson and UNIQUAC. Not changed: UNIFAC with
given groups, and `binary_solubility` where its answer was right (to 1e-11).

### What you may have to change

* **Python 3.12** or newer is required.
* **A formula shared by several components raises `ValueError`.** There are 75 of them; `C8H16` used to
  give 1-octene without a word. Use the component's name or its CAS number
  (`Component.from_database("111-66-0")`); the message lists the candidates.
* **`Pentanal` and `Atomic Bromine` are no longer in the database.** Use `1-Pentanal` (110-62-3). Atomic bromine
  is a radical; `Bromine` is still there.
* **Unknown formation and combustion data are NaN**, not 0. `dh_vap` above Tc is NaN, not a complex number.
* **Bubble and dew points that do not exist are NaN with `flag = False`.** They used to be returned as
  converged, with equal compositions in both phases. `vle_flash_negative` gives NaN and a warning if there
  are no two phases, and the flashes warn if they do not converge.
* **`binary_solubility` raises `ValueError` for `ln_f > 0`** or not finite. Above its melting point the solute
  is a liquid: `ln_f = 0`.
* **`UnifacParameters.subgroup_by_name("CHO")` raises `UnifacError`**: it is the name of two subgroups.
* **matplotlib is not installed any more.** Install `pvttool[examples]` for the plot of example 02.

### Results that changed

**Activity models**
* `nrtl`, `wilson` and `uniquac` with three or more components: ln γ was wrong, by 0.3 to 2.5 in the cases tested. Binary
  results change only by the gas constant (8.314 → 8.31446261815324).

**Equations of state**
* `Cv_R` had the wrong sign, which also made `Cp_R` wrong, in all four equations. Liquid propane at 250 K and
  1 MPa: `Cp_R` was 7.50, now 36.12 J/(mol K).
* `HR`, `SR`, `Cp_R` and `Cv_R` of mixtures now include the temperature dependence of kij and of the activity
  model. `HR` was off by about 2 % with a kij, and by 11 to 17 % with mixing rules 2 to 4.
* An asymmetric `kij` acts by its symmetric part, also in the fugacity coefficients.
* R and the critical constants Ω are exact. ln φ moves by up to about 7e-5.
* `psrkeos` uses the Mathias–Copeman constants of database components, which had to be set by hand before. This
  applies to 246 of the 506 components. Vapour pressures at 0.6 Tc change by 2.2 % (median). The table's constants
  for 18 more components are poor and are not used; see *Known problems*.
* `saturation_pressure`, `boiling_temperature` and `eos_vapor_pressure` converge up to Tr = 0.9999; some of
  these values were NaN or an error.

**Stability and flashes**
* `stability_test` called many stable single phases unstable, for example water or benzene/toluene at 298 K and
  1 atm.
* `vle_flash` could stop before it converged. In rare cases the result was far off (45 %).
* `lle_flash` and `stability_lle_test` now find the split of metastable feeds too. Phase 2 of `lle_flash` is always
  the one richer in volatile components.

**Bubble and dew points**
* Near and above the critical temperature, trivial solutions were returned as converged. Bubble pressure of
  30 % methane in propane at 300 K: was 63.4 bar, now 57.1 bar; at 340 K: was 130.8 bar, now 68.0 bar; at 400 K:
  was 250.9 bar, now NaN.
* The floors of 100 Pa and 50 K are gone. 1-Octanol at 298.15 K: was 100 Pa (not converged), now 36.15 Pa.
* Where there are two dew pressures (retrograde condensation), `dew_pressure` gives the lower one.

**UNIFAC groups and solubility**
* `unifac_groups(smiles, "UNIFAC-LLE")`: secondary ethers were read as aldehydes; aldehydes and THF-type rings were
  rejected.
* `binary_solubility` gives a value for very insoluble solids (it gave `"fail"` or an `IndexError`), for narrow gaps
  near the consolute point, and for water in waxes.

**Mixtures**
* `dataclasses.replace(mixture, ...)` keeps the composition and the BIP. It went back to equimolar and zero.

### Database components that changed

Every component with a change of more than 1 %, and its size. The correlations are compared at 0.5, 0.6, 0.7 and
0.8 Tc; the largest change is given. The enthalpy of vaporisation of 55 builtin components (ethylamine to
bromine) was that of another component.

#### Builtin components

* **Vapour pressure** (7): Methyl ethyl ether +71 %; 1-Nonanal +2 %; Bromine +2 %; Isopropylamine -2 %;
  Hydrogen sulfide +1 %; Hydrogen chloride +1 %; Formaldehyde +1 %.
* **Enthalpy of vaporisation** (57): 2-Chloropropane +31064 %; 1-Chloropropane +3261 %; 1,1-Dichloropropane
  +1840 %; 1,2-Dichloropropane +431 %; Bromoethane +362 %; Vinyl chloride +256 %; Helium-4 -100 %; Hydrogen
  -97 %; Formamide +97 %; Neon -96 %; Air -81 %; Fluorine -81 %; Argon -79 %; Fluorobenzene +64 %; Acetamide
  +62 %; sec-Butyl mercaptan +59 %; Chlorine -59 %; N-Methylacetamide +59 %; N,N-Dimethylaniline +50 %;
  Pyridine +49 %; Isopropylamine -47 %; Fluoroethane -45 %; Tetrachloromethane +43 %; Bromine -41 %;
  Bromobenzene +41 %; Ethylamine -39 %; Isobutyl mercaptan +39 %; Methyl mercaptan +39 %;
  N,N-Dimethylformamide +39 %; Chloroethane -36 %; Chloromethane -36 %; Fluoromethane -36 %; Benzonitrile
  +35 %; Thiophene -30 %; Furan -29 %; Bromomethane -27 %; Chlorobenzene +27 %; n-Butyronitrile +27 %; Ethyl
  mercaptan +27 %; Ethylene oxide -24 %; Propionitrile +23 %; Triethylamine +23 %; Diisopropylamine -23 %;
  Diethylamine +22 %; Diethyl sulfide +21 %; Acetaldehyde +19 %; Aniline -17 %; Methyl ethyl sulfide +12 %;
  n-Butyl mercaptan +12 %; Trichloromethane -10 %; Dimethyl sulfide +9 %; di-n-Propylamine +9 %;
  N-Methylaniline -8 %; n-Propylamine -4 %; n-Propyl mercaptan +3 %; Acetonitrile -3 %; Propylbenzene +3 %;
  Ethylene (was 0).
* **Liquid heat capacity** (16): Nitric oxide +244 %; Neon +133 %; Carbon dioxide +88 %; Cyanogen -67 %;
  Helium-4 +17 %; Fluorine +8 %; Nitrogen +6 %; Ethylene +6 %; Fluorobenzene +3 %; Chlorobenzene +3 %;
  2-Methyl-2-propanol +3 %; Water -3 %; Dimethylamine +2 %; 2-Methylpropane -1 %; Oxygen -1 %;
  Tetrachloromethane -1 %; 1-Propanol (was meaningless).
* **Ideal-gas heat capacity** (3): 1-Propanol (was meaningless); Neon and Argon (were errors, now 20.79 J/(mol
  K)).
* **Formation, entropy and combustion data** (1): 1-Propanol.

#### Imported components (`data_source` = `chemicals`)

* **Tc** (13): Diphenylamine -12 %; Isobutyraldehyde -6 %; Succinic Acid -5 %; Dibromomethane +5 %; Methyl
  Methacrylate +4 %; 1,2-Dichlorobenzene -4 %; Dimethyl Sulfoxide +3 %; Methacrylic Acid +3 %;
  Cyclohexanethiol -3 %; Paraldehyde +3 %; Aziridine +2 %; Tetrachloroethylene +1 %; Dimethyl Disulfide -1 %.
* **Pc** (9): Diphenylamine -61 %; Methyl Methacrylate +24 %; Dimethyl Sulfoxide +23 %; Butyl Ether -20 %;
  Isobutyraldehyde -19 %; Aziridine -11 %; Butyl Methyl Sulfide -11 %; Dibromomethane +10 %; Methacrylic Acid
  +2 %.
* **Vc** (9): Aziridine +15 %; Paraldehyde -11 %; Dimethyl Sulfoxide +7 %; Dibromomethane +6 %; Methacrylic
  Acid +4 %; Diphenylamine +4 %; Isobutyraldehyde -3 %; Butyl Methyl Sulfide -3 %; Succinic Acid +3 %.
* **Acentric factor** (16): 3,3-Dimethyl-1-Butene +95 %; Diphenylamine +74 %; Methyl Methacrylate -45 %;
  Isopropylcyclohexane +40 %; Aziridine -36 %; Ethylenediamine -34 %; Tert-Butylbenzene +34 %; Dibromomethane
  -31 %; Methacrylic Acid -29 %; Phenyl Isocyanate +28 %; 2-Furaldehyde -21 %;
  1,3,5-Trichloro-2,4,6-Trifluorobenzene -19 %; Hexanoic Acid +18 %; Valeric Acid +18 %; 3-Octanone -17 %;
  Decanoic Acid -11 %.
* **Vapour pressure** (77): Diphenylamine +514 %; Ethanolamine +400 %; 2-Octanol +243 %; 2-Ethylhexanol
  +235 %; Isobutyraldehyde +123 %; Chlorocyclohexane -83 %; Carbon Suboxide +57 %; 1,3-Propanediol +46 %;
  O-Toluidine +45 %; Paraldehyde -40 %; Vinylidene Chloride +37 %; 3,3-Dimethyl-1-Butene -30 %;
  Phenylhydrazine -29 %; Tert-Butylbenzene -27 %; Isopropylcyclohexane -25 %; Propionic Anhydride +24 %;
  Isobutylcyclohexane -23 %; Pentylcyclopentane -22 %; Bromoform -22 %; Propylcyclohexane -21 %;
  Tert-Butylcyclohexane -21 %; 1-Chlorobutane -17 %; Trans-Piperylene -16 %; 1,2,3,4-Tetramethylbenzene +15 %;
  1,1,2,2-Tetrachloroethane -15 %; Nitrobenzene +15 %; 1,1,1-Trichloroethane +14 %; Tetrachloroethylene -14 %;
  Trichloroacetic Acid -14 %; Perfluoro(Methylcyclohexane) +14 %; Pentylbenzene -13 %; 4-Nitrotoluene -12 %;
  2-Nitrotoluene +12 %; 1-Chloropentane +10 %; 3-Nitrotoluene +10 %; 2,3-Dimethyl-2-Butene -10 %;
  Dodecafluorocyclohexane +9 %; 1-Phenylhexane -9 %; 4-Ethyltoluene -9 %; 3-Methyl-1-Butene +9 %;
  3-Ethyltoluene +8 %; Butylcyclohexane -8 %; 1-Ethylnaphthalene +7 %; Hexamethylbenzene +7 %;
  Trans-1,2-Dichloroethylene -6 %; Carbonyl Sulfide -5 %; Hexadecafluoroheptane +5 %; Isodurene +5 %; Propyl
  Propionate +5 %; Tetrachlorosilane -4 %; Cis-2-Pentene -4 %; 1,4-Pentadiene -4 %; 4-Methylpyridine -4 %;
  2-Methylnaphthalene +4 %; 2-Methyl-2-Butanol +4 %; Propylene Oxide +4 %; Hexylcyclohexane +3 %; Acetyl
  Chloride +3 %; 1,5-Hexadiene +3 %; Tetrafluoroethene +3 %; Isobutylbenzene +3 %; 4-Heptanone -3 %;
  2-Ethyltoluene -3 %; 2,2,5-Trimethylhexane -3 %; 2-Furaldehyde +2 %; 1,2-Pentadiene +2 %;
  Cis-1,2-Dichloroethene +2 %; Trichlorofluoromethane -2 %; 3-Chlorotoluene +2 %; 2-Ethylnaphthalene +2 %;
  Piperidine +2 %; Pentachloroethane -2 %; Perfluorohexane +1 %; Trichloroethylene +1 %;
  1,1,2-Trichlorotrifluoroethane -1 %; M-Toluidine -1 %; Benzaldehyde -1 %.
* **Enthalpy of vaporisation** (49): Diphenylamine -23 %; 3,3-Dimethyl-1-Butene +16 %; Isobutyraldehyde -13 %;
  Isopropylcyclohexane +11 %; Tert-Butylbenzene +10 %; Methyl Methacrylate +10 %;
  1,3,5-Trichloro-2,4,6-Trifluorobenzene -9 %; Dibromomethane +8 %; Paraldehyde +8 %; Succinic Acid -7 %;
  Butylcyclohexane +7 %; Bromoform +6 %; Dimethyl Sulfoxide +6 %; 1,2-Dichlorobenzene -5 %; Ethylenediamine
  -5 %; Pentylcyclopentane +5 %; Tetrachloroethylene +4 %; Cyclohexanethiol -4 %; Propylcyclohexane +4 %;
  Vinylidene Chloride -4 %; Cyclopentane, Propyl- -3 %; Aziridine +3 %; 1,4-Dichlorobenzene +3 %;
  3-Nitrotoluene +3 %; Methacrylic Acid +3 %; Phenylhydrazine +3 %; 1,2,3,4-Tetramethylbenzene -3 %;
  4-Nitrotoluene +3 %; Carbon Suboxide -3 %; Carbonyl Sulfide +3 %; Nitrobenzene +3 %; 1,1,1-Trichloroethane
  -2 %; Trans-Piperylene +2 %; 1,1,2,2-Tetrachloroethane -2 %; 1,1-Dimethylallene -2 %; Pentylbenzene +2 %;
  1,2-Pentadiene -2 %; 2-Propanethiol +2 %; 1-Chlorobutane +2 %; Benzyl Mercaptan +1 %; Benzyl Alcohol +1 %;
  Hexanoic Acid +1 %; 1-Phenylhexane +1 %; Trichloroacetic Acid +1 %; 1-Chloropentane -1 %; 2-Pentanethiol
  +1 %; Propionic Anhydride -1 %; Dimethyl Terephthalate +1 %; Acrylonitrile -1 %.
* **Liquid heat capacity** (5): 3,3-Dimethyl-1-Butene +10 %; Diphenylamine +8 %;
  1,3,5-Trichloro-2,4,6-Trifluorobenzene -5 %; Isopropylcyclohexane +5 %; Isobutyraldehyde +2 %.

Critical compressibility factors are now Pc Vc / (R Tc) and change by more than 1 % for 33 imported components.

### Added

* `Mixture` and `add_mixture` take `mole_fraction` and `bip`, and check them.
* `phase_envelope`: the whole saturation curve of a mixture, with its critical point, cricondenbar and
  cricondentherm.
* Components are found by CAS number too, and have `cas` and `mathias_copeman` filled in (the latter unless it is poor).
* `ThermoModel.residual_switch = 0` skips the residual properties. The flashes use it, and `vle_flash` is about 2.6
  times faster.
* `binary_solubility`, `BinarySolubility`, `extend_parameters`, `UnifacParameters`, `Subgroup`, `UnifacError`,
  `UnknownSubgroup` and `MissingInteraction` can be imported from `pvttool`.
* `unifac_model` takes a table made by `extend_parameters`; this raised `TypeError`.
* `normalize` takes lists.
* An MIT licence, `ARCHITECTURE.md` and this file.

### Fixed

* Changing a component's coefficients changed the database for the rest of the session.
* The documentation of `BIP` gave Wilson's parameters in J/mol. They are the dimensionless Λ_ij, as before.

### Known problems

* **Some Mathias–Copeman constants in the PSRK table are poor.** For 18 components they give a vapour pressure at
  0.6 Tc that is more than 20 % off the database's, and worse than SRK's alpha function does: acrylic acid (+193 %),
  nitroethane (−80 %), acetic anhydride (−78 %), methyl methacrylate (−61 %), vinyl acetate (−53 %) and 13 others
  (`pvttool.eos.psrk.POOR_MATHIAS_COPEMAN`). These components use SRK's alpha function, which is within 11 %
  (methacrylic acid 24 %, acrylic acid 16 %). The function `mathias_copeman(cas)` still returns the table's values.
  For the 264 components in the table, the median deviation is now 1.1 %, against 2.1 % with SRK's alpha function throughout.
* `vle_flash` does not test its phases for a further split, so next to a liquid-liquid region its result can be
  metastable.
* Chlorocyclohexane has no good vapour pressure: 1.36 atm at its normal boiling point.

## 0.1.0

The port of the MATLAB toolbox PVTtool, and up to commit `9138e6b`: 508 components, UNIFAC with six tables, groups from SMILES,
PSRK, `pvttool.eos.pure` and `binary_solubility`. `bug_from_qsproves.md` records the corrections made in
that time, among them Peng–Robinson's κ constant (0.37646 → 0.37464).
