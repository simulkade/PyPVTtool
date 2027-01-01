"""Physical constants and the critical constants of the cubic equations of state."""

from __future__ import annotations

#: Gas constant [J/(mol K)], exact in the SI since 2019 (CODATA 2018).
R = 8.31446261815324

# A cubic's Omega_a and Omega_b follow from its critical point, where the three roots are equal.
_eta = 1.0 / (1.0 + (4.0 - 8.0**0.5) ** (1.0 / 3.0) + (4.0 + 8.0**0.5) ** (1.0 / 3.0))
OMEGA_A_PR = (8.0 + 40.0 * _eta) / (49.0 - 37.0 * _eta)         # 0.4572355289
OMEGA_B_PR = _eta / (3.0 + _eta)                                # 0.0777960739
OMEGA_A_SRK = 1.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))          # 0.4274802335
OMEGA_B_SRK = (2.0 ** (1.0 / 3.0) - 1.0) / 3.0                  # 0.0866403500
