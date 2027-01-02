"""Example 4: Residual thermodynamic properties.

Demonstrates:
    - Computing HR, SR, GR, VR, Cp_R, Cv_R from all three EOS
    - Comparing PR, SRK, and PR78 residual enthalpy for propane
    - Scanning temperature at fixed pressure to show the liquid-to-vapor
      transition in residual properties
    - Physical interpretation of sign conventions

System: pure propane (C3H8) scanned from 200 K (liquid) to 380 K (vapor)
        at P = 5 bar.  Critical point: Tc = 369.83 K, Pc = 42.48 bar.
"""

from pvttool import (
    Component,
    Mixture,
    ThermoModel,
    pr78eos,
    preos,
    srkeos,
)

comps = Component.from_database_array(["Propane"])
P = 5e5  # 5 bar

# ---------------------------------------------------------------------------
# 1. Residual properties vs temperature (liquid and vapor branches)
# ---------------------------------------------------------------------------
print("=" * 70)
print("Residual properties of propane at P = 5 bar (PR EOS)")
print("=" * 70)
print(f"{'T [K]':>6}  {'Phase':>6}  {'HR [J/mol]':>12}  {'SR [J/molK]':>12}  "
      f"{'GR [J/mol]':>12}  {'VR [m3/mol]':>13}")
print("-" * 70)

thermo_liq = ThermoModel(phase="liquid", compute_fugacity=False)
thermo_vap = ThermoModel(phase="vapor", compute_fugacity=False)

for T in [200, 230, 260, 290, 320, 350, 380]:
    mix = Mixture(comps, temperature=float(T), pressure=P)

    # Below Tc (369.83 K): show liquid Z-root; above: vapor Z-root
    thermo = thermo_liq if T < 369.83 else thermo_vap
    phase_label = "liquid" if T < 369.83 else "vapor"

    res = preos(mix, thermo)
    print(f"{T:>6d}  {phase_label:>6}  {res.HR:>12.1f}  {res.SR:>12.4f}  "
          f"{res.GR:>12.1f}  {res.VR:>13.2e}")

# ---------------------------------------------------------------------------
# 2. EOS comparison: residual enthalpy at 250 K, 10 bar (liquid propane)
# ---------------------------------------------------------------------------
print()
print("=" * 50)
print("EOS comparison: liquid propane at 250 K, 10 bar")
print("=" * 50)

mix_cmp = Mixture(comps, temperature=250.0, pressure=10e5)

for eos_fn, label in [(preos, "PR  "), (srkeos, "SRK "), (pr78eos, "PR78")]:
    t = ThermoModel(eos=eos_fn, phase="liquid", compute_fugacity=False)
    res = eos_fn(mix_cmp, t)
    print(f"  {label}:  HR = {res.HR:>9.2f} J/mol   "
          f"SR = {res.SR:>8.4f} J/(mol·K)   "
          f"VR = {res.VR:>10.3e} m³/mol")

# ---------------------------------------------------------------------------
# 3. Cp_R and Cv_R for liquid propane
# ---------------------------------------------------------------------------
print()
print("=" * 50)
print("Heat-capacity departures at 250 K, 10 bar (liquid, PR EOS)")
print("=" * 50)
mix_cp = Mixture(comps, temperature=250.0, pressure=10e5)
t_cp = ThermoModel(phase="liquid", compute_fugacity=False)
res = preos(mix_cp, t_cp)
print(f"  Cp_R = {res.Cp_R:>8.3f} J/(mol·K)")
print(f"  Cv_R = {res.Cv_R:>8.3f} J/(mol·K)")
print(f"  GR   = {res.GR:>8.1f} J/mol  (should equal HR - T*SR)")
GR_check = res.HR - 250.0 * res.SR
print(f"  HR - T·SR check: {GR_check:.1f} J/mol  (diff: {abs(GR_check - res.GR):.2e})")
