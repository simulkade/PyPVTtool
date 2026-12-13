# Bugs found from qsproves

Found while building qsproves' thermodynamic platform (qsproves `thermo_plan.md` T0,
`findings.md` F175). Fixed here directly; each entry says what changed.

## 2026-12-10

1. **Peng–Robinson's kappa constant was 0.37646; the published value is 0.37464**
   (Peng & Robinson 1976, Ind. Eng. Chem. Fundam. 15, 59; `eos/pr.py`, `eos/pr78.py`).
   0.37646 is a transposition that some textbooks carry. It changes the saturation
   pressure by about 0.7 % (benzene at 298 K: 13 505 → 13 594 Pa). Fixed in both files.
2. **PR's fugacity coefficient used rounded constants** 2.828, 2.414 and 0.414 for 2√2 and
   1 ± √2 (`eos/pr.py`, `_fugacity_pr`, vdW mixing rule; the MATLAB port's figures). For a
   liquid, Z is of order B, and the rounding moves P_sat by about 0.05 %. Fixed to the exact
   values. The HV/MHV branches already used `np.sqrt(2.0)`.

## Added at the same time (features qsproves needs, kept here per its plan's Q1)

* `pvttool.eos.pure`: vectorised pure-component saturation pressure, enthalpy of
  vaporisation (residual enthalpies at saturation) and boiling temperature for PR, PR78 and
  SRK, taking arrays of (Tc, Pc, ω). The liquid root is Newton-polished, so Tr ≈ 0.3 still
  converges. Tested against `eos_vapor_pressure` (`tests/test_pure.py`).
* `pvttool.activity.unifac.gamma_infinite_many`: γ∞ of many solutes in several
  compositions of one solvent (water, wet and dry octanol in one call), NaN with a reason
  where a table cannot describe the solute.

## 2026-12-11 (added, no bug: qsproves T4, findings F178)

* `pvttool.activity.unifac.extend_parameters(base, subgroups, main_groups, interactions)`:
  a table extended by subgroups, main groups and interactions the base lacks. Every
  function that takes a `variant` now also takes a `UnifacParameters` (`unifac_parameters`
  passes one through). qsproves uses it for its pseudo-subgroups: atom-centred groups in an
  existing main group, which need no new interaction (option a), or new main groups whose
  interactions with CH2, OH and H2O are fitted (option b).
* Error messages name the table by `p.variant`, not the argument, so an extended table
  reads as its name.
* Tests: `test_extend_parameters_adds_subgroups_and_main_groups`, and
  `test_splitting_a_subgroup_within_its_main_group_changes_nothing`. The second checks
  that two subgroups of one main group with additive R and Q give exactly the γ of the
  unsplit group, which the atom-centred design relies on.

## 2026-12-11 (added, no bug: qsproves T6, findings F180)

* `pvttool.activity.solubility.binary_solubility(T, solute, solvent, variant, ln_f)`: a
  solute's solubility in a solvent from a UNIFAC table. A solid saturates at
  x γ(x) = F (SLE); a liquid that splits does so at equal activities of both components in
  both phases (LLE); a liquid that does not split is miscible (no value). A solid whose
  lean binodal activity is below F oils out first, and its solubility is the LLE's.
  The binary is scanned on a grid log-spaced at both dilute ends, so the instability
  region is found before the LLE is solved (successive substitution from the dilute
  limits, then Newton on the logits).
* Tests (`tests/test_solubility.py`): water/1-octanol in UNIFAC 2.0 gives x_o 1.39e-4 in
  water and x_w 0.263 in octanol (qsproves' T5.4 value) with equal activities; sparingly
  soluble liquids sit at 1/γ∞; ethanol and acetone are miscible; naphthalene's activity
  at saturation is F; butanol at F ≈ 1 oils out.

## 2026-12-13 (bug: qsproves T2, findings F183 §1)

* `eos.pure._roots` raised `LinAlgError` ("Array must not contain infs or NaNs") for a
  whole batch when one row's cubic coefficients overflowed. qsproves' effective-PR fit
  hit it: `boiling_temperature` at T/Tc ≈ 0.25 with an extreme trial ω let `_solve`'s
  pressure iterate diverge, so A, B ≈ 10¹⁰³ and B³ overflowed. Rows with non-finite
  coefficients now get NaN roots (no real root), which `_solve`, `saturation_pressure`,
  `vaporization_enthalpy` and `boiling_temperature` already report as NaN; the rest of
  the batch is solved as before.
* Test: `test_an_overflowed_row_does_not_stop_the_batch` (tests/test_pure.py).
