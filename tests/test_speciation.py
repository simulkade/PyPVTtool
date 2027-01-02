"""Tests for Henderson-Hasselbalch speciation and Setschenow salting-out (pvttool.activity.speciation)."""

import numpy as np
import pytest

from pvttool import (
    apparent_air_water_partition,
    apparent_partition,
    apparent_solubility,
    neutral_fraction,
    salting_out,
)


def test_monoprotic_acid_and_base():
    # Acetic acid pKa = 4.76
    assert neutral_fraction(4.76, 4.76, kind="acid") == pytest.approx(0.5, rel=1e-12)
    assert neutral_fraction(2.76, 4.76, kind="acid") == pytest.approx(1.0 / 1.01, rel=1e-12)
    assert neutral_fraction(6.76, 4.76, kind="acid") == pytest.approx(1.0 / 101.0, rel=1e-12)

    # Aniline pKa = 4.6 (base)
    assert neutral_fraction(4.6, 4.6, kind="base") == pytest.approx(0.5, rel=1e-12)
    assert neutral_fraction(2.6, 4.6, kind="base") == pytest.approx(1.0 / 101.0, rel=1e-12)
    assert neutral_fraction(6.6, 4.6, kind="base") == pytest.approx(1.0 / 1.01, rel=1e-12)

    # Ibuprofen pKa = 4.9 at pH 7.4
    assert neutral_fraction(7.4, 4.9, kind="acid") == pytest.approx(1.0 / (1.0 + 10.0 ** 2.5), rel=1e-12)
    # Triethylamine pKa = 10.75 at pH 7.0
    assert neutral_fraction(7.0, 10.75, kind="base") == pytest.approx(1.0 / (1.0 + 10.0 ** 3.75), rel=1e-12)


def test_polyprotic_acid_and_base():
    # Oxalic acid pKa = [1.25, 4.14]
    pH = 3.0
    denom_ox = 1.0 + 10.0 ** (pH - 1.25) + 10.0 ** (2.0 * pH - 1.25 - 4.14)
    assert neutral_fraction(pH, [4.14, 1.25], kind="acid") == pytest.approx(1.0 / denom_ox, rel=1e-12)

    # Citric acid pKa = [3.13, 4.76, 6.40]
    denom_cit = (
        1.0
        + 10.0 ** (pH - 3.13)
        + 10.0 ** (2.0 * pH - 3.13 - 4.76)
        + 10.0 ** (3.0 * pH - 3.13 - 4.76 - 6.40)
    )
    assert neutral_fraction(pH, [3.13, 4.76, 6.40], kind="acid") == pytest.approx(1.0 / denom_cit, rel=1e-12)

    # Ethylenediamine pKa = [6.85, 9.93] (sorted descending: B -> BH+ uses 9.93, BH+ -> BH2^2+ uses 6.85)
    pH_en = 8.4
    denom_en = 1.0 + 10.0 ** (9.93 - pH_en) + 10.0 ** (9.93 + 6.85 - 2.0 * pH_en)
    f_en = neutral_fraction(pH_en, [6.85, 9.93], kind="base")
    assert f_en == pytest.approx(1.0 / denom_en, rel=1e-12)
    # Check monocation dominates at pH 8.4 (f_B is ~0.028, NOT ~0.97)
    assert 0.01 < f_en < 0.05


def test_ampholyte_and_mapping():
    # Glycine (2.34, 9.60)
    pI = 0.5 * (2.34 + 9.60)
    f_pi = neutral_fraction(pI, (2.34, 9.60), kind="ampholyte")
    assert f_pi == pytest.approx(1.0 / (1.0 + 2.0 * 10.0 ** (2.34 - pI)), rel=1e-12)
    assert f_pi > neutral_fraction(2.0, (2.34, 9.60), kind="ampholyte")
    assert f_pi > neutral_fraction(10.0, (2.34, 9.60), kind="ampholyte")

    # 3-aminophenol (4.17, 9.87)
    assert neutral_fraction(7.0, [4.17, 9.87], kind="ampholyte") > 0.99

    # Triprotic mapping (lysine-like)
    pH = 9.7
    pka_map = {"base": [2.18, 8.95], "acid": 10.53}
    denom = (
        1.0
        + 10.0 ** (8.95 - pH)
        + 10.0 ** (8.95 + 2.18 - 2.0 * pH)
        + 10.0 ** (pH - 10.53)
    )
    assert neutral_fraction(pH, pka_map, kind="ampholyte") == pytest.approx(1.0 / denom, rel=1e-12)


def test_extreme_ph_stability():
    pH = np.linspace(-5.0, 20.0, 51)
    for kind, pka in (("acid", [3.13, 4.76, 6.40]), ("base", [6.85, 9.93]), ("ampholyte", (2.34, 9.60))):
        f = neutral_fraction(pH, pka, kind=kind)
        assert f.shape == pH.shape
        assert np.all(np.isfinite(f))
        assert np.all((f >= 0.0) & (f <= 1.0))

    # apparent_solubility stays finite at moderately extreme pH
    s = apparent_solubility(1e-3, np.array([1.0, 7.0, 14.0]), 4.76, kind="acid")
    assert np.all(np.isfinite(s)) and np.all(np.diff(s) > 0)


def test_apparent_properties_and_salting_out():
    K_ow = 10.0 ** 3.97  # ibuprofen neutral Kow
    d_no_ion = apparent_partition(K_ow, 7.4, 4.9, kind="acid")
    f0 = neutral_fraction(7.4, 4.9, kind="acid")
    assert d_no_ion == pytest.approx(K_ow * f0, rel=1e-12)

    d_ion = apparent_partition(K_ow, 7.4, 4.9, kind="acid", delta_log_K_ion=-3.5)
    assert d_ion == pytest.approx(K_ow * (f0 + (1.0 - f0) * 10.0 ** (-3.5)), rel=1e-12)
    assert d_ion < d_no_ion * 10.0  # still close because f0 ~ 3e-3, ion ratio ~ 3e-4
    assert np.log10(apparent_partition(K_ow, 12.0, 4.9, kind="acid", delta_log_K_ion=-3.5)) == pytest.approx(
        3.97 - 3.5, abs=0.01
    )

    assert apparent_solubility(10.0, 4.76, 4.76, kind="acid") == pytest.approx(20.0, rel=1e-12)
    assert apparent_air_water_partition(0.5, 4.76, 4.76, kind="acid") == pytest.approx(0.25, rel=1e-12)

    assert salting_out(100.0, 0.5, 0.2, kind="solubility") == pytest.approx(100.0 * 10.0 ** (-0.1), rel=1e-12)
    assert salting_out(100.0, 0.5, 0.2, kind="partition") == pytest.approx(100.0 * 10.0 ** (+0.1), rel=1e-12)
    assert salting_out(100.0, 0.5, 0.2, kind="activity") == pytest.approx(100.0 * 10.0 ** (+0.1), rel=1e-12)


def test_validation_errors():
    with pytest.raises(ValueError, match="unknown kind"):
        neutral_fraction(7.0, 4.0, kind="zwitter")
    with pytest.raises(ValueError, match="pKa_base <= pKa_acid"):
        neutral_fraction(7.0, (9.0, 3.0), kind="ampholyte")
    # the mapping left out the zwitterion, the main species here, and gave 9.1e-4
    for pka in ({"base": 9.0, "acid": 4.0}, {"base": [2.0, 9.0], "acid": 4.0}, {"base": 9.0, "acid": [4.0, 10.0]}):
        with pytest.raises(ValueError, match="pKa_base <= pKa_acid"):
            neutral_fraction(7.0, pka, kind="ampholyte")
    for pka in ({}, {"base": None, "acid": None}):
        with pytest.raises(ValueError, match="must specify"):
            neutral_fraction(7.0, pka, kind="ampholyte")
    with pytest.raises(ValueError, match="2-element"):
        neutral_fraction(7.0, [2.0, 4.0, 6.0], kind="ampholyte")
    with pytest.raises(ValueError, match="unknown kind"):
        salting_out(1.0, 0.5, 0.2, kind="bogus")
    with pytest.raises(ValueError, match="non-negative"):
        salting_out(1.0, -0.1, 0.2)
