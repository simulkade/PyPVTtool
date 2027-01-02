# Architecture

PyPVTtool began as a port of the MATLAB/Octave toolbox PVTtool. Names follow it in snake_case
(`vleflash` → `vle_flash`, `fromDatabase` → `from_database`). The original plan of the port is in the
git history (`PLAN.md`, before version 0.2.0).

## Layout

```
src/pvttool/
├── __init__.py          the public names; everything in __all__ is the public API
├── classes/             Component, BIP, Mixture, ThermoModel, FlashOptions
├── eos/
│   ├── result.py        frozen EOSResult dataclass returned by all EOS functions
│   ├── properties.py    eos_vapor_pressure and fugacity_coefficient_infinite_dilution
│   ├── _cubic.py        the one generic cubic: roots, fugacities, residual properties
│   ├── pr, pr78, srk    only their constants and alpha functions
│   ├── psrk.py          PSRK and Mathias-Copeman alpha constants
│   ├── umr.py           UMR-PRU: PR78 with the Universal Mixing Rule and UNIFAC
│   ├── vtpr.py          VTPR: PR78 with Twu alpha, volume translation and residual UNIFAC
│   ├── ppr78.py         E-PPR78: PR78 with kij(T) from groups
│   ├── _association.py  what CPA, PC-SAFT and SAFT-γ-Mie share: site schemes, Wertheim's equations, H-bond donors
│   ├── cpa.py           sCPA: SRK with Wertheim hydrogen-bonding association (Kontogeorgis et al.)
│   ├── pcsaft/          PC(P)-SAFT and homosegmented GC-PC-SAFT (parameters, polar, gc, pure, core)
│   ├── saft_gamma_mie/  heteronuclear SAFT-γ-Mie group-contribution EOS
│   ├── gamma_phi.py     an activity model and an ideal gas, in the form of an equation of state
│   └── pure.py          saturation of many pure components at once (arrays, no Component)
├── mixing_rules.py      a, b, alpha_bar and b_bar of a mixture ("vdw", "hv", "mhv1", "mhv2", "ws", "umr", "vtpr")
├── activity/            nrtl, wilson, uniquac; unifac (eight tables + FV); lle; solubility; speciation; partition
├── volume.py            saturated liquid volume, COSTALD, Bondi group volume, liquid_molar_volume
├── properties.py        total properties of a phase; volume shift
├── groups.py            UNIFAC groups and estimated components from SMILES (needs ugropy)
├── flash/
│   ├── _fluid.py        ln phi and its derivatives, for all routines below
│   ├── stability.py     Michelsen's tangent-plane test, VLE and LLE
│   ├── _split.py        the two-phase split behind vle.py and lle.py
│   ├── vle.py           two-phase VLE flash returning VLEResult
│   ├── lle.py           two-phase LLE flash returning LLEResult
│   ├── vlle.py          three-phase VLLE flash (sequential Michelsen + log-space RR3) returning VLLEResult
│   ├── _rachford_rice.py
│   ├── _curve.py        the saturation equations and their continuation
│   ├── saturation.py    bubble and dew points returning SaturationResult
│   └── envelope.py      phase_envelope returning PhaseEnvelope
├── auxiliary.py         short helpers (normalize, wilson_correlation)
├── _constants.py        R and the cubics' critical constants
├── _jet.py              2nd-order scalar Taylor jets for exact temperature derivatives
└── data/                puredata.json, identifiers.json (names, SMILES, groups), interactions.json,
                         ppr78.json, cpa.json, pcsaft.json, gc_pcsaft.json, saft_gamma_mie.json,
                         the UNIFAC tables, Mathias-Copeman and Twu PR constants
scripts/                 write the data files; not needed at run time
```

## Conventions

* **Units** are SI with moles: K, Pa, J/mol, m³/mol, kg/mol.
* **An equation of state** is a function `eos(mixture, thermo) -> EOSResult`, and
  **an activity model** is `model(T, x, components, bip) -> (g_ert, gamma)`. `ThermoModel` holds one of
  each plus validated string literals (`mixing_rule`, `phase`) and booleans (`compute_fugacity`,
  `compute_residuals`), so a user's own function works wherever a built-in one does.
* **Structured results.** Flash and saturation routines return frozen dataclasses (`VLEResult`,
  `LLEResult`, `VLLEResult`, `SaturationResult`, `PhaseEnvelope`); component group decompositions live
  on `Component.groups`.
* **One implementation per formula.** A new cubic is a `Cubic` (Ω values, u, w, mixing constants) and
  an alpha function; its fugacities and residual properties come from `_cubic.py`.
* **Residual properties** propagate exact 1st and 2nd temperature derivatives via 2nd-order Taylor
  jets (`_jet.py`) and analytical `._dT` hooks across all built-in alpha functions, mixing rules,
  E-PPR78 `kij(T)`, activity models and extended-Antoine vapour pressures (falling back to central
  differences only for custom user-supplied callables without `._dT`). The flashes skip them
  (`compute_residuals=False`).
* **Failure is never a plausible number.** A function that reports a flag gives NaN with it, one
  that cannot warns, and invalid input raises `ValueError` (`KeyError` for an unknown name).
* **An out-of-range temperature in a solver's trial step is a failed step**, but an error at the mixture's own
  temperature (`_fluid.py`, for `gamma_phi` above a critical temperature).
* **A mole fraction of zero is valid** in every model. This is how infinite dilution is computed.
* `Mixture` copies its composition but not its `BIP`, which several mixtures can share.

## Solution methods

| Problem | Method |
|---|---|
| Stability | Tangent-plane distance from the feed's lowest-Gibbs root; starts from Wilson's K, 1/K and each near-pure corner (LLE: corners only) |
| Two-phase flash | Successive substitution with Rachford–Rice solved at each step; accelerated and Newton steps are taken only if they do not raise the Gibbs energy |
| Three-phase VLLE flash | Sequential Michelsen stability testing (`refs` against existing phases), log-space active-set damped Newton Rachford–Rice (`_solve_rr3`), DEM acceleration and scaled modified-Newton Gibbs minimization |
| Bubble and dew points | Newton's method from Wilson's K; if it fails, the saturation curve is followed to the given T or P |
| Phase envelope | Continuation in ln K, ln T, ln P through the critical point (Michelsen 1980) |
| Pure-component saturation | Universal 2-piece degree-16 Chebyshev superancillary initializer in `theta = b R T / a(T)` with closed-form shifted-`y` (`y = Z - B`) cubic roots, Newton's method on ln P between the spinodals, and bisection outside them |
| Solubility | A scan of the composition for instability, then SLE in ln x or LLE in the two phases' logits; a split must pass the tangent-plane test on the scan, else the convex hull gives the gap |
| UNIFAC's excess enthalpy | The analytic derivative of ln γ: only Ψ depends on temperature |

## Data

`puredata.json` stores one list per column. `scripts/repair_puredata.py` corrects the builtin rows and
`scripts/add_chemicals.py` adds the others; run them in this order. Both take the
melting data from `scripts/melting.py`, and both can be run again. Sources are in
the columns `data_source`, `critical_source` and `thermal_source`. Change the scripts, not the JSON.

`scripts/build_identifiers.py` writes `identifiers.json`, `interactions.json` and `ppr78.json`, all by CAS number.
Run it after adding components. It leaves out what the sources have wrong: ChemSep rows with impossible
parameters (it prints them), and the zeros that `thermo` has for E-PPR78 pairs without published parameters.

## Tests

Tests check identities (Gibbs–Duhem, equal fugacities, `HR` from d(G/RT)/dT, Clapeyron) where there is
one. `tests/data/baseline.json` holds the values that qsproves and PyUSEtoxGraph depend on; regenerate it with
`tests/make_baseline.py` only for an intended change, and say so in `CHANGELOG.md`.
