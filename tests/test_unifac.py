"""UNIFAC activity coefficients (pvttool.activity.unifac) and groups from
SMILES (pvttool.groups)."""

import numpy as np
import pytest

from pvttool.activity.unifac import (
    UNIFAC_VARIANTS,
    MissingInteraction,
    UnknownSubgroup,
    gamma_infinite,
    unifac_gammas,
    unifac_model,
    unifac_parameters,
)
from pvttool.classes.component import Component

# Ethanol, water, benzene in each variant's numbering.
_GROUPS = {v: [{1: 1, 2: 1, 14: 1}, {16: 1}, {9: 6}] for v in UNIFAC_VARIANTS}
_GROUPS["UNIFAC-LLE"] = [{1: 1, 2: 1, 14: 1}, {17: 1}, {9: 6}]

# The same mixture (x = 0.2, 0.7, 0.1 at 313.15 K) by the `thermo` package's
# independent implementation (thermo 0.6.1, UNIFAC.from_subgroups).
_REFERENCE = {
    "UNIFAC": [1.22683706182, 1.43313731415, 30.5483211702],
    "Dortmund": [1.34076695128, 1.38344512323, 27.6668038322],
    "PSRK": [1.22683706182, 1.43313731415, 30.5483211702],
    "UNIFAC 2.0": [1.19664725963, 1.43227338121, 29.1836080311],
    "Dortmund 2.0": [1.18177457233, 1.38260009477, 29.8222675053],
    "UNIFAC-LLE": [0.979603393288, 1.43691837051, 24.3289498969],
}


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_against_thermo(variant):
    x = [0.2, 0.7, 0.1]
    g_ert, gamma = unifac_gammas(313.15, x, _GROUPS[variant], variant)
    np.testing.assert_allclose(gamma, _REFERENCE[variant], rtol=1e-10)
    assert g_ert == pytest.approx(float(np.dot(x, np.log(gamma))), rel=1e-12)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_every_table_has_its_references(variant):
    p = unifac_parameters(variant)
    assert p.references and p.subgroups and p.interactions
    assert p.form in ("original", "dortmund")
    assert p.form == ("dortmund" if variant.startswith("Dortmund") else "original")


def test_pure_component_is_ideal():
    _, g = unifac_gammas(298.15, [1.0], [{9: 6}])
    assert g[0] == pytest.approx(1.0, abs=1e-14)


def test_infinite_dilution_is_the_limit():
    """A mole fraction of 0 is the limit of small ones."""
    benzene, water = {9: 6}, {16: 1}
    g0 = gamma_infinite(298.15, benzene, [water])
    _, g = unifac_gammas(298.15, [1e-9, 1 - 1e-9], [benzene, water])
    assert g0 == pytest.approx(g[0], rel=1e-6)
    # Benzene in water at 25 °C: measured about 2.4e3 (e.g. Sherman et al. 1996).
    assert 2000 < g0 < 3000


def test_mixed_solvent():
    """Wet octanol: the solvent's composition counts."""
    benzene, water, octanol = {9: 6}, {16: 1}, {1: 1, 2: 7, 14: 1}
    dry = gamma_infinite(298.15, benzene, [octanol])
    wet = gamma_infinite(298.15, benzene, [octanol, water], [0.725, 0.275])
    assert dry < wet < gamma_infinite(298.15, benzene, [water])
    with pytest.raises(ValueError):
        gamma_infinite(298.15, benzene, [octanol, water])


def test_unknown_subgroup_and_missing_interaction():
    with pytest.raises(UnknownSubgroup):
        unifac_gammas(298.15, [0.5, 0.5], [{9: 6}, {9999: 1}])
    # The LLE table has no parameters between its furfural and DMSO groups.
    p = unifac_parameters("UNIFAC-LLE")
    furfural = p.subgroup_by_name("Furfural").number
    dmso = p.subgroup_by_name("DMSO").number
    assert (p.subgroups[furfural].main, p.subgroups[dmso].main) not in p.interactions
    with pytest.raises(MissingInteraction) as e:
        unifac_gammas(298.15, [0.5, 0.5], [{furfural: 1}, {dmso: 1}], "UNIFAC-LLE")
    assert e.value.pairs


def test_activity_model_reads_the_components_groups():
    comps = [Component.from_critical("ethanol", 514.0, 6.137e6, 0.646,
                                     unifac_groups={"UNIFAC": {1: 1, 2: 1, 14: 1}}),
             Component.from_critical("water", 647.1, 22.064e6, 0.345,
                                     unifac_groups={"UNIFAC": {16: 1}})]
    g_ert, g = unifac_model("UNIFAC")(313.15, np.array([0.4, 0.6]), comps, None)
    _, ref = unifac_gammas(313.15, [0.4, 0.6], [{1: 1, 2: 1, 14: 1}, {16: 1}])
    np.testing.assert_allclose(g, ref, rtol=1e-14)
    with pytest.raises(ValueError, match="no groups"):
        unifac_model("Dortmund")(313.15, np.array([0.4, 0.6]), comps, None)


def test_groups_from_smiles():
    pytest.importorskip("ugropy")
    from pvttool.groups import NoGroups, unifac_groups

    assert unifac_groups("c1ccccc1") == {9: 6}
    assert unifac_groups("CCO") == {1: 1, 2: 1, 14: 1}
    assert unifac_groups("CCO", "Dortmund") == {1: 1, 2: 1, 14: 1}
    assert unifac_groups("O", "UNIFAC-LLE") == {17: 1}
    # Atrazine: no UNIFAC subgroup describes its triazine ring.
    with pytest.raises(NoGroups):
        unifac_groups("CCNc1nc(Cl)nc(NC(C)C)n1")
