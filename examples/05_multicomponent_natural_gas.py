"""Example 5: Multi-component natural gas VLE.

Demonstrates:
    - A 6-component natural gas mixture (typical North Sea composition)
    - Running a stability test to confirm two-phase behaviour
    - VLE flash with custom FlashOptions
    - Bubble and dew point pressures at reservoir temperature
    - Comparing how K-values change from Wilson correlation to EOS values

Mixture (mole fractions):
    CH4   0.70
    C2H6  0.10
    C3H8  0.08
    n-C4  0.05
    n-C5  0.04
    n-C10 0.03
"""

import numpy as np

from pvttool import (
    Component,
    FlashOptions,
    Mixture,
    ThermoModel,
    bubble_pressure,
    dew_pressure,
    stability_test,
    vle_flash,
    wilson_correlation,
)

# ---------------------------------------------------------------------------
# Mixture definition
# ---------------------------------------------------------------------------
names = ["Methane", "Ethane", "Propane", "n-Butane", "n-Pentane", "n-Decane"]
z     = np.array([0.70, 0.10, 0.08, 0.05, 0.04, 0.03])

comps  = Component.from_database_array(names)
thermo = ThermoModel()
opts   = FlashOptions(accuracy=1e-7, iteration=200)

print("=" * 65)
print("Natural gas VLE — 6-component mixture")
print("=" * 65)
print("Composition (mol%): " + "  ".join(f"{n}: {zi*100:.0f}" for n, zi in zip(names, z)))

# ---------------------------------------------------------------------------
# 1. Reservoir conditions: 380 K, 15 MPa
# ---------------------------------------------------------------------------
T_res, P_res = 380.0, 15e6
mix = Mixture(comps, temperature=T_res, pressure=P_res, mole_fraction=z)

print(f"\n--- Reservoir conditions: T = {T_res} K, P = {P_res/1e6:.0f} MPa ---")

_, _, _, result = stability_test(mix, thermo, opts)
print(f"Stability: {result['overall']}")

if result["overall"] == "unstable":
    vle = vle_flash(mix, thermo, opts)
    print(f"\nVLE Flash result:")
    print(f"  Vapor fraction V = {vle.beta_v:.4f}")
    print(f"\n  {'Component':<12} {'z':>6}  {'y (vapor)':>10}  {'x (liquid)':>10}  {'K = y/x':>10}")
    print("  " + "-" * 52)
    for i, name in enumerate(names):
        Ki = vle.y[i] / vle.x[i] if vle.x[i] > 1e-10 else float("inf")
        print(f"  {name:<12} {z[i]:>6.3f}  {vle.y[i]:>10.4f}  {vle.x[i]:>10.4f}  {Ki:>10.4f}")
else:
    print("Single-phase at reservoir conditions.")

# ---------------------------------------------------------------------------
# 2. Separator conditions: 310 K, 3 MPa
# ---------------------------------------------------------------------------
T_sep, P_sep = 310.0, 3e6
mix_sep = Mixture(comps, temperature=T_sep, pressure=P_sep, mole_fraction=z)

print(f"\n--- Separator conditions: T = {T_sep} K, P = {P_sep/1e6:.0f} MPa ---")

_, _, _, result_sep = stability_test(mix_sep, thermo, opts)
print(f"Stability: {result_sep['overall']}")

if result_sep["overall"] == "unstable":
    sep_vle = vle_flash(mix_sep, thermo, opts)
    print(f"  Vapor fraction V = {sep_vle.beta_v:.4f}")

# ---------------------------------------------------------------------------
# 3. Phase envelope: bubble and dew pressure at 310 K
# ---------------------------------------------------------------------------
T_scan = 310.0
mix_scan = Mixture(comps, temperature=T_scan, pressure=3e6, mole_fraction=z)

bub = bubble_pressure(mix_scan, thermo, opts)
dew = dew_pressure(mix_scan, thermo, opts)

print(f"\n--- Saturation pressures at T = {T_scan} K ---")
if bub.converged:
    print(f"  Bubble-point pressure : {bub.P/1e6:.4f} MPa")
    print(f"  Incipient vapor       : " + "  ".join(f"{yi:.4f}" for yi in bub.incipient))
else:
    # The critical temperature of this mixture is 309.3 K (see phase_envelope)
    print("  Bubble-point: none (the temperature is above the critical one)")
if dew.converged:
    print(f"  Dew-point pressure    : {dew.P/1e6:.4f} MPa")
    print(f"  Incipient liquid      : " + "  ".join(f"{xi:.4f}" for xi in dew.incipient))
else:
    print("  Dew-point: none")

# ---------------------------------------------------------------------------
# 4. Wilson vs EOS K-values at separator conditions
# ---------------------------------------------------------------------------
print(f"\n--- K-value comparison at {T_sep} K, {P_sep/1e6:.0f} MPa ---")
mix_k = Mixture(comps, temperature=T_sep, pressure=P_sep)

K_wilson = wilson_correlation(mix_k)

if result_sep["overall"] == "unstable":
    K_eos = sep_vle.y / np.where(sep_vle.x > 1e-10, sep_vle.x, 1e-10)
    print(f"\n  {'Component':<12} {'K_Wilson':>10}  {'K_EOS':>10}")
    print("  " + "-" * 35)
    for i, name in enumerate(names):
        print(f"  {name:<12} {K_wilson[i]:>10.4f}  {K_eos[i]:>10.4f}")
else:
    print(f"\n  {'Component':<12} {'K_Wilson':>10}")
    for i, name in enumerate(names):
        print(f"  {name:<12} {K_wilson[i]:>10.4f}")
