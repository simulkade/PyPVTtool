"""Groups from a SMILES string."""

import pytest

from pvttool import gamma_infinite

pytest.importorskip("ugropy")
from pvttool.groups import unifac_groups  # noqa: E402


@pytest.mark.parametrize("smiles, groups", [     # the published assignments (DDBST)
    ("CCC(=O)C", {1: 1, 2: 1, 18: 1}),           # 2-butanone: CH3CO, not CH2CO
    ("CCC(=O)CC", {1: 2, 2: 1, 19: 1}),          # 3-pentanone has no CH3CO
    ("CCCOC", {1: 1, 2: 2, 24: 1}),              # methyl propyl ether: CH3O
    ("CCOC(C)C", {1: 3, 3: 1, 25: 1}),           # ethyl isopropyl ether: CH2O
    ("CCCSC", {1: 1, 2: 2, 102: 1}),             # methyl propyl sulfide: CH3S
    ("C1CCOC1", {2: 3, 27: 1}),                  # tetrahydrofuran
    ("CO[Si](CCCN)(OC)OC", {2: 2, 24: 3, 29: 1, 81: 1}),
])
def test_of_equally_small_decompositions_the_published_one_is_taken(smiles, groups):
    assert unifac_groups(smiles) == groups


def test_butanone_in_water():
    """Measured: about 25 to 30.  With CH2CO, which came first before, it is 55."""
    assert gamma_infinite(298.15, unifac_groups("CCC(=O)C"), [{16: 1}]) == pytest.approx(32.0, rel=0.01)
