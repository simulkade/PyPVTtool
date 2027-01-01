"""Example 2: Phase envelope — methane + propane binary.

Demonstrates:
    - Tracing the whole saturation curve of a mixture with phase_envelope,
      through the critical point
    - The critical point, cricondenbar and cricondentherm
    - Bubble and dew pressures at a given temperature, including the
      retrograde region between the critical temperature and the cricondentherm

If matplotlib is installed (pip install "pvttool[examples]") a P-T plot is also produced.
"""

import numpy as np

from pvttool import (
    add_components,
    add_mixture,
    add_thermo,
    bubble_pressure,
    dew_pressure,
    phase_envelope,
)

# ---------------------------------------------------------------------------
# System: 30 mol% methane + 70 mol% propane
# ---------------------------------------------------------------------------
comps = add_components(["Methane", "Propane"])
thermo = add_thermo()
# T and P are not used by phase_envelope
mix = add_mixture(comps, T=300.0, p=1e6, mole_fraction=[0.30, 0.70])

env = phase_envelope(mix, thermo)
bubble = env.is_bubble

print("=" * 60)
print("Phase Envelope: 30% CH4 / 70% C3H8  (PR EOS, vdW mixing)")
print("=" * 60)
print(f"{'T [K]':>8}  {'P [bar]':>10}  {'type':>6}  {'CH4 in incipient phase':>23}")
print("-" * 60)
for i in range(0, len(env.pressure), 3):
    kind = "bubble" if bubble[i] else "dew"
    print(f"{env.temperature[i]:>8.2f}  {env.pressure[i] / 1e5:>10.3f}  {kind:>6}  {env.incipient[i, 0]:>23.4f}")

print()
for name, (T, P) in (("Critical point", env.critical_point),
                     ("Cricondenbar", env.cricondenbar),
                     ("Cricondentherm", env.cricondentherm)):
    print(f"{name:<15}: T = {T:.2f} K, P = {P / 1e5:.2f} bar")

# ---------------------------------------------------------------------------
# Bubble and dew pressures at given temperatures
# ---------------------------------------------------------------------------
print()
print(f"{'T [K]':>8}  {'P_bub [bar]':>12}  {'P_dew [bar]':>12}")
for T in (250.0, 300.0, 340.0, 348.0, 350.0):
    mix.temperature = T
    P_bub, _, ok_bub = bubble_pressure(mix, thermo)
    P_dew, _, ok_dew = dew_pressure(mix, thermo)
    cells = [f"{P / 1e5:.3f}" if ok else "none" for P, ok in ((P_bub, ok_bub), (P_dew, ok_dew))]
    print(f"{T:>8.1f}  {cells[0]:>12}  {cells[1]:>12}")
print("At 348 K there is no bubble point, and a second (retrograde) dew point at higher pressure.")

# ---------------------------------------------------------------------------
# Optional matplotlib plot
# ---------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    Tc, Pc = env.critical_point
    # Both curves end at the critical point
    ax.plot(np.append(Tc, env.temperature[bubble]), np.append(Pc, env.pressure[bubble]) / 1e5,
            "b-", label="Bubble curve")
    ax.plot(np.append(env.temperature[~bubble], Tc), np.append(env.pressure[~bubble], Pc) / 1e5,
            "r-", label="Dew curve")
    for point, marker, label in ((env.critical_point, "ko", "Critical point"),
                                 (env.cricondenbar, "k^", "Cricondenbar"),
                                 (env.cricondentherm, "k>", "Cricondentherm")):
        ax.plot(point[0], point[1] / 1e5, marker, label=label)
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel("Pressure [bar]")
    ax.set_title("Phase Envelope: 30% CH₄ / 70% C₃H₈  (PR EOS)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("phase_envelope_ch4_c3h8.png", dpi=150)
    print("\nPlot saved to phase_envelope_ch4_c3h8.png")
    plt.show()
except ImportError:
    print("\n(Install matplotlib to generate the P-T plot)")
