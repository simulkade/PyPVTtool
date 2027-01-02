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
    "NIST": [1.30304247635, 1.38406765838, 27.4881200727],
    "VTPR": [1.53060669909, 1.48727211704, 26.0306601337],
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
    assert p.form in ("original", "dortmund", "residual")
    expected_form = (
        "residual" if variant == "VTPR"
        else "dortmund" if variant.startswith("Dortmund") or variant == "NIST"
        else "original"
    )
    assert p.form == expected_form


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


def test_extend_parameters_adds_subgroups_and_main_groups():
    from pvttool.activity.unifac import Subgroup, extend_parameters, unifac_parameters

    base = unifac_parameters("UNIFAC 2.0")
    # A subgroup in an existing main group needs no new interactions.
    ext = extend_parameters("UNIFAC 2.0", subgroups=[Subgroup(1001, "X", 1, 0.3, 0.2)])
    assert ext.subgroups[1001].main == 1 and ext.interactions is not base.interactions
    assert set(base.subgroups) < set(ext.subgroups)
    assert unifac_parameters(ext) is ext            # a table passes through
    # Every variant-taking function takes the extended table.
    g = gamma_infinite(298.15, {1: 1, 2: 1, 1001: 1, 14: 1}, [{16: 1}], variant=ext)
    assert np.isfinite(g) and g > 1
    # A new main group needs its interactions.
    ext2 = extend_parameters("UNIFAC 2.0", subgroups=[Subgroup(1002, "Y", 1001, 0.5, 0.4)],
                             main_groups={1001: "Y"})
    with pytest.raises(MissingInteraction):
        gamma_infinite(298.15, {1: 1, 1002: 1}, [{16: 1}], variant=ext2)


def test_splitting_a_subgroup_within_its_main_group_changes_nothing():
    """UNIFAC reads a main group's subgroups only through their summed R and Q (and the
    combinatorial term through r and q), so CH2 split into two halves of main group 1
    gives the same gamma."""
    from pvttool.activity.unifac import Subgroup, extend_parameters, unifac_parameters

    ch2 = unifac_parameters("UNIFAC 2.0").subgroups[2]
    halves = [Subgroup(1001, "h1", 1, 0.3 * ch2.R, 0.6 * ch2.Q),
              Subgroup(1002, "h2", 1, 0.7 * ch2.R, 0.4 * ch2.Q)]
    ext = extend_parameters("UNIFAC 2.0", subgroups=halves)
    ref = gamma_infinite(298.15, {1: 1, 2: 1, 14: 1}, [{16: 1}], variant="UNIFAC 2.0")
    split = gamma_infinite(298.15, {1: 1, 1001: 1, 1002: 1, 14: 1}, [{16: 1}], variant=ext)
    assert split == pytest.approx(ref, rel=1e-12)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_many_compositions_at_once_equal_one_at_a_time(variant):
    from pvttool.activity.unifac import _ln_gamma, _setup

    s = _setup(_GROUPS[variant], variant)
    x = np.random.default_rng(1).dirichlet(np.ones(3), size=(4, 5))
    x[0, 0] = [0.0, 1.0, 0.0]
    many = _ln_gamma(s, 313.15, x)
    assert many.shape == x.shape
    one = np.array([[_ln_gamma(s, 313.15, xij) for xij in row] for row in x])
    np.testing.assert_allclose(many, one, rtol=0, atol=1e-13)


def test_activity_model_takes_an_extended_table():
    """The components' groups are looked up under the table's own name."""
    from pvttool.activity.unifac import Subgroup, extend_parameters

    ext = extend_parameters("UNIFAC", subgroups=[Subgroup(1001, "X", 1, 0.3, 0.2)], variant="mine")
    groups = [{1: 1, 2: 1, 1001: 1, 14: 1}, {16: 1}]
    comps = [Component.from_critical(n, 514.0, 6.137e6, 0.646, unifac_groups={"mine": g})
             for n, g in zip("ab", groups)]
    model = unifac_model(ext)
    assert model.variant == "mine" and model.__name__ == "unifac_mine"
    g_ert, g = model(313.15, np.array([0.4, 0.6]), comps)
    ref_g, ref = unifac_gammas(313.15, [0.4, 0.6], groups, ext)
    np.testing.assert_allclose(g, ref, rtol=1e-14)
    assert g_ert == pytest.approx(ref_g, rel=1e-14)
    other = [Component.from_critical("a", 514.0, 6.137e6, 0.646, unifac_groups={"UNIFAC": groups[1]})]
    with pytest.raises(ValueError, match="mine"):
        model(313.15, np.array([1.0]), other)


@pytest.mark.parametrize("variant", list(UNIFAC_VARIANTS))
def test_an_ambiguous_subgroup_name_is_an_error(variant):
    """CHO is the aldehyde and the secondary ether in every table."""
    from pvttool.activity.unifac import UnifacError

    p = unifac_parameters(variant)
    with pytest.raises(UnifacError, match="CHO"):
        p.subgroup_by_name("cho")
    assert p.subgroup_by_name("ch3").number == 1
    with pytest.raises(UnknownSubgroup):
        p.subgroup_by_name("nothing")


@pytest.mark.parametrize("smiles, expected", [
    ("CCC=O", {1: 1, 2: 1, 21: 1}),             # propanal: the aldehyde CHO
    ("CC(C)OC(C)C", {1: 4, 3: 1, 29: 1}),       # diisopropyl ether: the ether CHO
    ("C1CCOC1", {2: 3, 30: 1}),                 # THF: FCH2O in the LLE table
    ("C=C(C)C", {1: 2, 8: 1}),                  # CH2=C and CH=C are swapped
    ("CC=C(C)C", {1: 3, 7: 1}),
])
def test_lle_groups_from_smiles(smiles, expected):
    pytest.importorskip("ugropy")
    from pvttool.groups import unifac_groups

    assert unifac_groups(smiles, "UNIFAC-LLE") == expected


def test_lle_numbers_keep_each_subgroups_size():
    """Every LLE subgroup the original table has is mapped once, with the same R and Q."""
    from pvttool.groups import NoGroups, _lle_numbers, unifac_groups

    original, lle = unifac_parameters("UNIFAC"), unifac_parameters("UNIFAC-LLE")
    numbers = _lle_numbers()
    assert len(set(numbers.values())) == len(numbers) == 51
    for n, m in numbers.items():
        a, b = original.subgroups[n], lle.subgroups[m]
        assert (a.R, a.Q) == pytest.approx((b.R, b.Q), abs=1e-3)
    # those left are not in the original table at all
    assert {lle.subgroups[m].name for m in set(lle.subgroups) - set(numbers.values())} == {
        "P1", "P2", "(HOCH2CH2)2O", "CCl2=CHCl", "HCONHCH3", "(CH2)4SO2"}
    pytest.importorskip("ugropy")
    with pytest.raises(NoGroups, match="CH3NH2"):
        unifac_groups("CN", "UNIFAC-LLE")


@pytest.mark.parametrize("bad_groups", [[{}, {16: 1}], [{1: -1}, {16: 1}], [{4: 1}, {16: 1}]])
def test_invalid_groups_raise_unifac_error(bad_groups):
    from pvttool.activity.unifac import UnifacError

    with pytest.raises(UnifacError):
        unifac_gammas(298.15, [0.5, 0.5], bad_groups)


@pytest.mark.parametrize("T", [0.0, -10.0, np.nan, np.inf])
def test_invalid_temperature_raises_value_error(T):
    from pvttool.activity.unifac import gamma_infinite_many, unifac_excess_enthalpy

    groups = [{1: 1, 2: 1, 14: 1}, {16: 1}]
    with pytest.raises(ValueError, match="temperature must be positive"):
        unifac_gammas(T, [0.5, 0.5], groups)
    with pytest.raises(ValueError, match="temperature must be positive"):
        unifac_excess_enthalpy(T, [0.5, 0.5], groups)
    with pytest.raises(ValueError, match="temperature must be positive"):
        gamma_infinite_many(T, [], [{16: 1}])


def test_nist_ccl4_and_chlorobenzene_main_groups():
    """Verify upstream thermo main-group collisions (52=CCl4->24, 53=ACCl->25) are fixed."""
    from pvttool import unifac_nist

    p = unifac_parameters("NIST")
    assert p.subgroups[52].main == 24 and p.main_groups[24] == "CCl4"
    assert p.subgroups[53].main == 25 and p.main_groups[25] == "ACCl"
    assert p.main_groups[52] == "ACS" and p.main_groups[53] == "Epoxy"

    ccl4 = Component.from_database("Carbon tetrachloride")
    chlorobenzene = Component.from_database("Chlorobenzene")
    heptane = Component.from_database("n-Heptane")
    for other, expected in ((ccl4, (1.0358, 1.0208)), (chlorobenzene, (1.2171, 1.1131))):
        g_ert, gamma = unifac_nist(323.15, np.array([0.5, 0.5]), [other, heptane], None)
        np.testing.assert_allclose(gamma, expected, rtol=1e-3)
        assert g_ert == pytest.approx(float(0.5 * np.sum(np.log(gamma))), rel=1e-12)


def test_nist_and_vtpr_groups_from_smiles():
    pytest.importorskip("ugropy")
    from pvttool.groups import NoGroups, unifac_groups

    assert unifac_groups("CCO", "NIST") == {1: 1, 2: 1, 14: 1}
    assert unifac_groups("CSC", "NIST") == {1: 1, 134: 1}
    # Dortmund 201 (-S-S-) collides with NIST 201 (c-CH=CH) and must be rejected
    with pytest.raises(NoGroups):
        unifac_groups("CSSC", "NIST")

    assert unifac_groups("CCO", "VTPR") == {1: 1, 2: 1, 14: 1}
    assert unifac_groups("C", "VTPR") == {307: 1}
    assert unifac_groups("O=C=O", "VTPR") == {306: 1}
    assert unifac_groups("N#N", "VTPR") == {304: 1}
    assert unifac_groups("C=C", "VTPR") == {250: 1}


def test_unifac_fv_rejects_residual_only_vtpr():
    from pvttool.activity.unifac import UnifacError, unifac_fv_gammas

    with pytest.raises(UnifacError, match="requires subgroup volumes R"):
        unifac_fv_gammas(298.15, [0.5, 0.5], [{1: 1, 2: 1, 14: 1}, {16: 1}], [58.5e-6, 18.0e-6], "VTPR")
