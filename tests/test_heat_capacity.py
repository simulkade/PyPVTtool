"""Tests for liquid/ideal-gas heat capacity correlations.

Regression coverage for the DIPPR-100 (equation 1) and DIPPR-114 (equation 2)
liquid heat-capacity forms, and a smoke test for components imported from the
`chemicals` package via scripts/add_chemicals.py.
"""

import pytest

from pvttool import add_components, Component


# Liquid Cp at 298.15 K, J/(mol*K), from standard references (DIPPR / NIST).
LIQUID_CP_298 = {
    "Water": 75.3,
    "Methanol": 81.1,
    "Ethanol": 112.0,
    "Benzene": 136.0,
    "Toluene": 157.0,
    "n-Hexane": 195.6,
}


@pytest.mark.parametrize("name,expected", LIQUID_CP_298.items())
def test_liquid_cp_dippr100(name, expected):
    """Equation-1 (DIPPR-100) liquid Cp must match literature within ~3%."""
    comp = add_components([name])[0]
    assert comp.cp_liq_eq_num == 1
    assert comp.cp_liq(298.15) == pytest.approx(expected, rel=0.03)


def test_liquid_cp_dippr114_real_and_reasonable():
    """Equation-2 (DIPPR-114) must return a real, physical value below Tc."""
    comp = add_components(["n-Heptane"])[0]
    assert comp.cp_liq_eq_num == 2
    cp = comp.cp_liq(298.15)
    assert isinstance(cp, float)  # not complex
    assert cp == pytest.approx(224.6, rel=0.03)


# --- newly imported chemicals ---

# Phenanthrene is included as a regression: `chemicals`' default (IUPAC) reports a
# mis-scaled Tc = 0.869 K; the quality-ranked lookup must recover Tc ~ 873 K.
NEW_CHEMICALS = [
    "Tetrahydrofuran",
    "1,4-Dioxane",
    "Dichloromethane",
    "1-Octanol",
    "Phenanthrene",
]


@pytest.mark.parametrize("name", NEW_CHEMICALS)
def test_imported_chemical_loads_with_sane_properties(name):
    comp = add_components([name])[0]
    assert isinstance(comp, Component)
    assert 250.0 < comp.Tc < 1000.0
    assert 1e5 < comp.Pc < 1e8
    assert 0.1 < comp.Zc < 0.5
    assert comp.vapor_pressure(300.0) > 0.0
    assert 0.0 < comp.cp_liq(300.0) < 1000.0
    assert 0.0 < comp.cp_ig(300.0) < 1000.0
    assert comp.dh_vap(300.0) > 0.0
