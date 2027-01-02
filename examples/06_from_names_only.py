"""Phase equilibria and properties from component names alone.

Four routes to the same kind of answer, none of which needs parameters from you:

1. gamma-phi with UNIFAC, for liquid mixtures at low pressure: the ethanol-water azeotrope;
2. PSRK, for gases in polar liquids: CO2 in water;
3. E-PPR78, for natural gas and petroleum fluids: the phase envelope, and the properties of both phases;
4. a molecule that is not in the database, from its SMILES string (needs ugropy; skipped without it).
"""

import numpy as np

from pvttool import (
    Component, Mixture, ThermoModel, bubble_pressure, bubble_temperature, gamma_phi, phase_envelope,
    phase_properties, ppr78eos, psrkeos, unifac_dortmund, vle_flash, volume_shift,
)

low_pressure = ThermoModel(eos=gamma_phi, activity_model=unifac_dortmund)

print("1. Ethanol-water at 1 atm, modified UNIFAC (measured azeotrope: x = 0.894, 351.3 K)")
pair = Component.from_database_array(["Ethanol", "Water"])
for x in (0.1, 0.5, 0.8, 0.9, 0.95):
    bub = bubble_temperature(Mixture(pair, 350.0, 101325.0, [x, 1 - x]), low_pressure)
    print(f"   x = {x:.2f}   T = {bub.T:.2f} K   y = {bub.incipient[0]:.3f}")

print("\n2. CO2 in water at 300 K, PSRK")
for x in (0.002, 0.005, 0.01):
    bub = bubble_pressure(Mixture(Component.from_database_array(["CO2", "Water"]), 300.0, 1e5, [x, 1 - x]),
                          ThermoModel(eos=psrkeos))
    print(f"   x = {x:.3f}   P = {bub.P / 1e5:.1f} bar")

print("\n3. A natural gas, E-PPR78")
gas = Component.from_database_array(["Methane", "Ethane", "Propane", "n-Butane", "Nitrogen", "Carbon dioxide"])
z = [0.80, 0.08, 0.05, 0.03, 0.02, 0.02]
predictive = ThermoModel(eos=ppr78eos)
envelope = phase_envelope(Mixture(gas, 250.0, 5e6, z), predictive)
for name in ("critical_point", "cricondenbar", "cricondentherm"):
    T, P = getattr(envelope, name)
    print(f"   {name:15s} {T:.1f} K, {P / 1e5:.1f} bar")
vle = vle_flash(Mixture(gas, 230.0, 4e6, z), predictive)
shift = volume_shift(gas, predictive)
print(f"   at 230 K and 40 bar: vapour fraction {vle.beta_v:.3f}")
for name, w, phase in (("vapour", vle.y, "vapor"), ("liquid", vle.x, "liquid")):
    q = phase_properties(Mixture(gas, 230.0, 4e6, w / w.sum()), predictive, phase, volume_shift=shift)
    print(f"   {name}: {q.density:6.1f} kg/m3, Cp = {q.Cp:5.1f} J/(mol K), H = {q.H / 1e3:6.2f} kJ/mol, "
          f"speed of sound {q.speed_of_sound:.0f} m/s")

print("\n4. 2-Propoxyethanol in water at 350 K, from its SMILES string and boiling point")
try:
    from pvttool.groups import estimate_component
    solvent = estimate_component("CCCOCCO", "2-propoxyethanol", Tb=424.5)
except ImportError as e:
    print("   skipped:", e)
else:
    print(f"   Tc = {solvent.Tc:.1f} K, Pc = {solvent.Pc / 1e5:.1f} bar, omega = {solvent.acentric_factor:.3f}")
    mix = Mixture([solvent, pair[1]], 350.0, 1e5, np.array([0.1, 0.9]))
    bub = bubble_pressure(mix, low_pressure)
    print(f"   bubble pressure of a 10 mol-% solution: {bub.P / 1e3:.1f} kPa, with {100 * bub.incipient[0]:.1f} % in the vapour")
