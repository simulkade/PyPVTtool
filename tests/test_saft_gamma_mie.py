"""Tests for the heteronuclear SAFT-gamma-Mie group-contribution equation of state."""

import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

import pvttool
from pvttool import (
    Component,
    Mixture,
    ThermoModel,
    air_liquid_partition,
    bubble_pressure,
    eos_vapor_pressure,
    henrys_constant,
    liquid_liquid_partition,
    lle_flash,
    octanol_water_partition,
    phase_properties,
    saftgammamieeos,
    saturated_liquid_volume,
    vle_flash,
    volume_shift,
)
from pvttool.activity import partition_many
from pvttool.eos import (
    SAFTGammaMieGroup,
    SAFTGammaMieParameters,
    extend_saft_gamma_mie,
    saft_gamma_mie_component,
    saft_gamma_mie_groups,
    saft_gamma_mie_model,
    saft_gamma_mie_monomer_fraction,
    saft_gamma_mie_parameters,
)
from pvttool._constants import R
from pvttool.eos.saft_gamma_mie import _a_terms, _mixture_pars, gc as sgm_gc
from pvttool.eos.saft_gamma_mie.core import _Isotherm, _RHO_CONV


@pytest.fixture
def rdkit():
    return pytest.importorskip("rdkit")


needs_rdkit = pytest.mark.usefixtures("rdkit")


# ---------------------------------------------------------------------------
# 1. Exact Clapeyron.jl reference benchmarks
# ---------------------------------------------------------------------------

def test_clapeyron_benchmark_methanol_butane():
    tbl = saft_gamma_mie_parameters()
    pars = _mixture_pars([{"CH3OH": 1}, {"CH3": 2, "CH2": 2}], tbl, "none")
    a_mono, a_chain, a_assoc = _a_terms(298.15, 10.0 ** (-3.5), [0.5, 0.5], pars)
    assert a_mono == pytest.approx(-1.0400249396482548, rel=1e-5)
    assert a_chain == pytest.approx(-0.07550931466871749, rel=1e-5)
    assert a_assoc == pytest.approx(-0.8205840455850311, rel=1e-6)


def test_clapeyron_benchmark_water_hexane_ethanol_pressure():
    tbl = saft_gamma_mie_parameters()
    pars = _mixture_pars([{"H2O": 1}, {"CH3": 2, "CH2": 4}, {"CH3": 1, "CH2OH": 1}], tbl, "none")
    iso = _Isotherm(298.15, np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), pars)
    rho = _RHO_CONV / (5.977099751371017e-5 / 0.9)
    P, _ = iso.pressure(rho)
    assert P == pytest.approx(1e5, rel=1e-4)


# ---------------------------------------------------------------------------
# 2. Parameter validation & SMARTS fragmentation
# ---------------------------------------------------------------------------

def test_saft_gamma_mie_group_validation():
    g = SAFTGammaMieGroup("X", vst=1, S=0.5, sigma=3.5, epsilon=250.0, lambda_r=12.0, lambda_a=6.0)
    assert g.name == "X"
    with pytest.raises(ValueError, match="vst"):
        SAFTGammaMieGroup("X", vst=0, S=0.5, sigma=3.5, epsilon=250.0, lambda_r=12.0)
    with pytest.raises(ValueError, match="S must"):
        SAFTGammaMieGroup("X", vst=1, S=0.0, sigma=3.5, epsilon=250.0, lambda_r=12.0)
    with pytest.raises(ValueError, match="lambda_r"):
        SAFTGammaMieGroup("X", vst=1, S=0.5, sigma=3.5, epsilon=250.0, lambda_r=6.0, lambda_a=6.0)
    with pytest.raises(ValueError, match="unknown site"):
        SAFTGammaMieGroup("X", vst=1, S=0.5, sigma=3.5, epsilon=250.0, lambda_r=12.0, sites=(("Z", 1),))
    with pytest.raises(ValueError, match="assoc_combining"):
        saft_gamma_mie_model(assoc_combining="BAD")


@needs_rdkit
@pytest.mark.parametrize("smiles,expected", [
    ("O", {"H2O": 1}),
    ("C", {"CH4": 1}),
    ("O=C=O", {"CO2": 1}),
    ("N#N", {"N2": 1}),
    ("CCCCCC", {"CH3": 2, "CH2": 4}),
    ("CC(C)C", {"CH3": 3, "CH": 1}),
    ("C1CCCCC1", {"cCH2": 6}),
    ("c1ccccc1", {"aCH": 6}),
    ("Cc1ccccc1", {"aCCH3": 1, "aCH": 5}),
    ("c1ccc2ccccc2c1", {"afC": 2, "aCH": 8}),
    ("Oc1ccccc1", {"aCOH": 1, "aCH": 5}),
    ("Nc1ccccc1", {"aCNH2": 1, "aCH": 5}),
    ("O=C(O)c1ccccc1", {"aCCOOH": 1, "aCH": 5}),
    ("CO", {"CH3OH": 1}),
    ("CCO", {"CH2OH": 1, "CH3": 1}),
    ("CC(=O)C", {"CH3COCH3": 1}),
    ("CCOC(=O)C", {"COO": 1, "CH2": 1, "CH3": 2}),
    ("CCOCC", {"cO": 1, "CH2": 2, "CH3": 2}),
    ("C1CCOC1", {"cyO": 1, "cCH2": 4}),
    ("CC(=O)O", {"COOH": 1, "CH3": 1}),
])
def test_saft_gamma_mie_smarts_fragmentation(smiles, expected):
    assert saft_gamma_mie_groups(smiles) == expected


@needs_rdkit
@pytest.mark.parametrize("smiles", ["", "not-a-smiles", "CCCl", "C[Si](C)(C)C"])
def test_saft_gamma_mie_invalid_or_uncovered_smiles(smiles):
    with pytest.raises(ValueError):
        saft_gamma_mie_groups(smiles)


@needs_rdkit
def test_saft_gamma_mie_without_rdkit_raises(monkeypatch):
    names = ["n-Hexane", "Water"]
    comps = Component.from_database_array(names)
    groups = [saft_gamma_mie_groups(c.smiles) for c in comps]
    sgm_gc._smiles_sgm_groups.cache_clear()
    monkeypatch.setitem(sys.modules, "rdkit", None)
    with pytest.raises(ImportError, match="need RDKit"):
        saft_gamma_mie_groups("CCCCCC")
    # Stored groups work without RDKit
    for c, g in zip(comps, groups):
        c.groups["SAFT-gamma-Mie"] = g
    mix = Mixture(comps, 300.0, 1e5, [0.5, 0.5])
    phi = saftgammamieeos(mix, ThermoModel(eos=saftgammamieeos, phase="liquid")).fugacity
    assert np.all(np.isfinite(phi))


# ---------------------------------------------------------------------------
# 3. Five thermodynamic consistency identities
# ---------------------------------------------------------------------------

@needs_rdkit
@pytest.mark.parametrize("label,names,x,T,P,phase", [
    ("pure_hexane_liq", ["n-Hexane"], [1.0], 300.0, 1e5, "liquid"),
    ("pure_water_liq", ["Water"], [1.0], 300.0, 1e5, "liquid"),
    ("pure_water_vap", ["Water"], [1.0], 400.0, 1e5, "vapor"),
    ("pure_naphthalene_liq", ["Naphthalene"], [1.0], 400.0, 1e5, "liquid"),
    ("water_ethanol_liq", ["Water", "Ethanol"], [0.4, 0.6], 330.0, 1e5, "liquid"),
    ("water_phenol_liq", ["Water", "Phenol"], [0.8, 0.2], 350.0, 1e5, "liquid"),
    ("ternary_whe_liq", ["Water", "n-Hexane", "Ethanol"], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 298.15, 1e5, "liquid"),
    ("inf_dil_phenol_water", ["Phenol", "Water"], [0.0, 1.0], 298.15, 1e5, "liquid"),
])
def test_thermodynamic_consistency_five_identities(label, names, x, T, P, phase):
    comps = Component.from_database_array(names)
    x_arr = np.asarray(x, dtype=float)
    mix = Mixture(comps, temperature=T, pressure=P, mole_fraction=x_arr)
    th = ThermoModel(eos=saftgammamieeos, phase=phase, compute_fugacity=True, compute_residuals=True)
    res = saftgammamieeos(mix, th)
    lnphi = np.log(res.fugacity)

    assert abs(res.GR - R * T * float(x_arr @ lnphi)) / max(abs(res.GR), 1.0) < 1e-12

    def ev(t, p, xx):
        return saftgammamieeos(Mixture(comps, t, p, xx), th)

    dT = 1e-4 * T
    prp = ev(T + dT, P, x_arr)
    prm = ev(T - dT, P, x_arr)
    dgdT = (prp.GR / (R * (T + dT)) - prm.GR / (R * (T - dT))) / (2.0 * dT)
    assert abs(dgdT + res.HR / (R * T * T)) / max(abs(res.HR / (R * T * T)), 1.0) < 1e-8
    assert abs((prp.HR - prm.HR) / (2.0 * dT) - res.Cp_R) / max(abs(res.Cp_R), 1.0) < 1e-6

    dP = 1e-4 * P
    prp = ev(T, P + dP, x_arr)
    prm = ev(T, P - dP, x_arr)
    assert abs((prp.GR - prm.GR) / (2.0 * dP) - res.VR) / max(abs(res.VR), 1e-10) < 1e-7

    dn = 1e-6
    for i in range(len(x_arr)):
        if x_arr[i] < 1e-5:
            continue
        np_ = x_arr.copy(); np_[i] += dn; sp = float(np_.sum())
        nm_ = x_arr.copy(); nm_[i] -= dn; sm = float(nm_.sum())
        gp = sp * ev(T, P, np_ / sp).GR / (R * T)
        gm = sm * ev(T, P, nm_ / sm).GR / (R * T)
        assert abs((gp - gm) / (2.0 * dn) - lnphi[i]) / max(abs(lnphi[i]), 1.0) < 1e-7


# ---------------------------------------------------------------------------
# 4. Low-pressure SVOC vapor roots, pure VP & liquid density
# ---------------------------------------------------------------------------

@needs_rdkit
@pytest.mark.parametrize("name", ["Water", "Naphthalene"])
@pytest.mark.parametrize("P", [1e-12, 1e-15])
def test_low_pressure_svoc_vapor_root(name, P):
    c = Component.from_database(name)
    th = ThermoModel(eos=saftgammamieeos, phase="vapor")
    r = saftgammamieeos(Mixture([c], temperature=298.15, pressure=P), th)
    assert r.z_vap == pytest.approx(1.0, rel=1e-9)
    assert abs(r.HR) < 1e-5
    assert np.all(np.isfinite(r.fugacity))
    assert all(math.isfinite(getattr(r, a)) for a in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"))


@needs_rdkit
@pytest.mark.parametrize("name", [
    "n-Hexane", "Benzene", "Toluene", "Naphthalene",
    "Water", "Methanol", "Ethanol", "1-Octanol",
    "Phenol", "Aniline", "Ethyl acetate", "Acetone", "Benzoic acid",
    "n-Butyric acid", "Octanoic Acid", "Triethylamine",
])
def test_pure_vapor_pressure_and_liquid_density(name):
    c = Component.from_database(name)
    T = max(0.70 * c.Tc, c.psat_T_range[0] + 10.0)
    th = ThermoModel(eos=saftgammamieeos)
    p_eos = eos_vapor_pressure(c, T, th)
    p_ref = c.vapor_pressure(T)
    assert abs(p_eos / p_ref - 1.0) < 0.20, f"{name}: Psat {p_eos:.3g} vs {p_ref:.3g}"
    z_l = saftgammamieeos(Mixture([c], temperature=T, pressure=p_eos), ThermoModel(eos=saftgammamieeos, phase="liquid")).z_liq
    v_eos = z_l * R * T / p_eos
    v_ref = float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc))
    assert abs(v_eos / v_ref - 1.0) < 0.10, f"{name}: v_L {v_eos:.4g} vs {v_ref:.4g}"


# ---------------------------------------------------------------------------
# 5. Extensibility & monomer fractions
# ---------------------------------------------------------------------------

@needs_rdkit
def test_extend_saft_gamma_mie_and_immutability():
    base = saft_gamma_mie_parameters()
    n_g, n_u, n_a = len(base.groups), len(base.unlike), len(base.assoc)

    ext = extend_saft_gamma_mie(
        groups={
            "aCCl": SAFTGammaMieGroup(
                name="aCCl",
                vst=1,
                S=0.65,
                sigma=4.10,
                epsilon=380.0,
                lambda_r=15.0,
                lambda_a=6.0,
                molarweight=47.4637,
                smarts="[cX3H0][Cl]",
            ),
        },
        unlike={("aCCl", "aCH"): {"epsilon": 370.0}},
        variant="SGM-Cl",
    )
    assert len(base.groups) == n_g and len(base.unlike) == n_u and len(base.assoc) == n_a
    assert "aCCl" not in base.groups and "aCCl" in ext.groups

    assert saft_gamma_mie_groups("Clc1ccccc1", table=ext) == {"aCCl": 1, "aCH": 5}
    cb = saft_gamma_mie_component("Clc1ccccc1", name="Chlorobenzene-ext", table=ext)
    w = saft_gamma_mie_component("O", name="Water-ext", table=ext)
    eos_ext = saft_gamma_mie_model(table=ext)
    mix = Mixture([cb, w], temperature=298.15, pressure=1e5, mole_fraction=[0.1, 0.9])
    res = eos_ext(mix, ThermoModel(eos=eos_ext, phase="liquid"))
    assert np.all(np.isfinite(res.fugacity))
    e_gr = abs(res.GR - R * 298.15 * float(np.array([0.1, 0.9]) @ np.log(res.fugacity))) / max(abs(res.GR), 1.0)
    assert e_gr < 1e-12


@needs_rdkit
def test_saft_gamma_mie_monomer_fraction():
    # Non-associating fluid -> exactly 1.0
    hx = Mixture(Component.from_database_array(["n-Hexane"]), temperature=300.0, pressure=1e5)
    np.testing.assert_allclose(saft_gamma_mie_monomer_fraction(hx, phase="liquid"), [1.0])

    # Associating fluid -> much lower monomer fraction in liquid than vapor
    w_liq = Mixture(Component.from_database_array(["Water"]), temperature=373.15, pressure=1e5)
    w_vap = Mixture(Component.from_database_array(["Water"]), temperature=373.15, pressure=1e5)
    xm_l = saft_gamma_mie_monomer_fraction(w_liq, ThermoModel(eos=saftgammamieeos, phase="liquid"))
    xm_v = saft_gamma_mie_monomer_fraction(w_vap, ThermoModel(eos=saftgammamieeos, phase="vapor"))
    assert 0.0 < xm_l[0] < xm_v[0] <= 1.0


# ---------------------------------------------------------------------------
# 6. Ecosystem integration (flash, properties, volume_shift, partitioning)
# ---------------------------------------------------------------------------

@needs_rdkit
def test_ecosystem_integration_flash_properties_and_volume_shift():
    ew = Component.from_database_array(["Ethanol", "Water"])
    th = ThermoModel(eos=saftgammamieeos)
    # Bubble P ~ 85.2 kPa, dew P ~ 77.0 kPa at 355 K -> two-phase flash at 81 kPa.
    mix = Mixture(ew, temperature=355.0, pressure=81000.0, mole_fraction=[0.5, 0.5])
    vle = vle_flash(mix, th)
    assert vle.converged and 0.0 < vle.beta_v < 1.0
    assert np.allclose(vle.y.sum(), 1.0) and np.allclose(vle.x.sum(), 1.0)

    bub = bubble_pressure(Mixture(ew, temperature=355.0, pressure=1e5, mole_fraction=[0.5, 0.5]), th)
    assert bub.converged and 5e4 < bub.P < 2e5

    props = phase_properties(Mixture(ew, temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]), th, phase="liquid")
    assert math.isfinite(props.density) and 700.0 < props.density < 1100.0

    with pytest.raises(ValueError, match="SAFT-gamma-Mie"):
        volume_shift(ew, th)

    # Partitioning & Henry's law via EOS (no separate Psat needed)
    bz, w = Component.from_database_array(["Benzene", "Water"])
    H = henrys_constant(bz, w, None, 298.15, th)
    K_aw = air_liquid_partition(bz, w, None, 298.15, th)
    assert math.isfinite(H) and H > 0.0
    assert K_aw == pytest.approx(H / (R * 298.15), rel=1e-10)

    res_ow = octanol_water_partition(bz, 298.15, th)
    assert 0.5 < res_ow.log10_K < 4.0

    oct_ = Component.from_database("1-Octanol")
    vals, errs = partition_many([bz, Component.from_database("Phenol")], oct_, w, 298.15, th)
    assert len(vals) == 2 and all(e is None for e in errs)
    assert all(r is not None and math.isfinite(r.log10_K) for r in vals)


# ---------------------------------------------------------------------------
# 7. Corrections of Clapeyron.jl's table, and components without critical constants
# ---------------------------------------------------------------------------

def test_rows_corrected_from_haslam_2020():
    """Table 4 of Haslam et al. (2020), which Clapeyron.jl's table misses or has wrong."""
    tbl = saft_gamma_mie_parameters()
    # COOH bonds to itself between its two H sites, so it forms dimers and no chains
    assert tbl.assoc["COOH", "H", "COOH", "H"] == pytest.approx((6427.9, 0.8062e-30))
    assert ("COOH", "H", "COOH", "e1") not in tbl.assoc
    assert tbl.assoc["H2O", "H", "N", "e1"] == pytest.approx((2783.7, 15.536e-30))
    for other, eps, lr in (("CH3", 462.18, None), ("CH2", 348.30, None), ("cCH2", 650.24, None),
                           ("CH2OH", 440.99, None), ("OH", 260.99, None), ("H2O", 1481.3, 21.217),
                           ("CO2", 100.58, 49.999)):
        assert tbl.unlike[tuple(sorted(("N", other)))] == (eps, lr, None), other
    assert tbl.unlike["[CH2][OCH2]", "[CH3][OCH2]"] == (286.27, None, None)
    for gid in ("[CH3][OCH2]", "[CH2][OCH2]"):  # the ether oxygen alone
        assert tbl.groups[gid].molarweight == pytest.approx(15.999, abs=1e-3)


@needs_rdkit
@pytest.mark.parametrize("smiles, names, x, T, P", [
    (("CCCCCC", "CCCCCCCC"), ("n-Hexane", "n-Octane"), [0.5, 0.5], 380.0, 174340.9),
    (("CCO", "O"), ("Ethanol", "Water"), [0.3, 0.7], 350.0, 62384.1),
])
def test_bubble_pressure_without_critical_constants(smiles, names, x, T, P):
    """The critical constants only start the calculation, so an estimate must give the same result."""
    th = ThermoModel(eos=saftgammamieeos)
    comps = [saft_gamma_mie_component(s) for s in smiles]
    assert all(math.isnan(c.Tc) for c in comps)
    res = bubble_pressure(Mixture(comps, T, 1e5, x), th)
    ref = bubble_pressure(Mixture(Component.from_database_array(list(names)), T, 1e5, x), th)
    assert res.converged and res.P == pytest.approx(P, rel=1e-6)
    assert res.P == pytest.approx(ref.P, rel=1e-7)


@needs_rdkit
def test_spinodal_scan_of_strongly_associating_compounds():
    """At packing fractions above 0.65 the association kernel can be negative: these raised
    ``math domain error``."""
    Tc, Pc, omega = saftgammamieeos._estimate_critical(Component.from_database("Water"))
    assert Tc == pytest.approx(673.9, abs=0.5) and Pc == pytest.approx(29.4e6, rel=0.01)
    assert omega == pytest.approx(0.29, abs=0.01)
    th = ThermoModel(eos=saftgammamieeos)
    for name, Tr in (("Oxalic Acid", 0.6), ("Isobutyric acid", 0.8)):
        c = Component.from_database(name)
        assert eos_vapor_pressure(c, Tr * c.Tc, th) == pytest.approx(c.vapor_pressure(Tr * c.Tc), rel=0.25)


# ---------------------------------------------------------------------------
# 8. Molecules that the groups do not describe, and parameters that the table lacks
# ---------------------------------------------------------------------------

@needs_rdkit
@pytest.mark.parametrize("smiles", [
    "CC(=O)N", "CC(=O)NC", "CC(=O)N(C)C", "CC(=O)N1CCCCC1",  # amides
    "O=C1CCCN1", "CN1CCCC1=O", "O=C1CCC(=O)N1", "CN1CCN(C)C1=O",  # lactams, imides, ureas
    "CCOC(=O)N", "CCOC(=O)NC", "COC(=O)NC1CCCCC1",  # carbamates
    "CC(=O)OC(C)=O", "O=C1OC(=O)c2ccccc12", "O=C1CCC(=O)O1",  # anhydrides
    "O=C1OCCO1",  # a cyclic carbonate
    "O=C1OCc2ccccc12", "O=C1CCc2ccccc2O1",  # lactones with an aromatic ring
    "NN", "CNN", "CN(C)N", "NN1CCOCC1",  # N-N
    "NO", "CON", "CCN(CC)O",  # N-O
    "COOC", "COO", "CC(=O)OO", "CC(=O)OOC(C)=O",  # O-O
    "Cn1cccc1", "Cn1ccnc1", "c1cc[nH]c1", "c1c[nH]cn1",  # aromatic nitrogen
    "C1Oc2ccccc2O1", "C1Cc2ccccc2O1",  # a ring oxygen on an aromatic carbon
])
def test_molecules_that_the_groups_do_not_describe_are_rejected(smiles):
    with pytest.raises(ValueError, match="not covered"):
        saft_gamma_mie_groups(smiles)


@needs_rdkit
@pytest.mark.parametrize("smiles, expected", [
    ("CCC(C)=O", {"CH3CO": 1, "CH2": 1, "CH3": 1}),
    ("O=C1CCCCC1", {"cC=O": 1, "cCH2": 5}),
    ("O=C1c2ccccc2C(=O)c2ccccc12", {"cC=O": 2, "afC": 4, "aCH": 8}),
    ("O=C1CCCO1", {"cC=O": 1, "cCH2": 3, "cyO": 1}),
    ("CN(C)C", {"N": 1, "CH3": 3}),
    ("CNC", {"NH": 1, "CH3": 2}),
    ("CN", {"NH2": 1, "CH3": 1}),
    ("C1CCNC1", {"cNH": 1, "cCH2": 4}),
    ("CN1CCCCC1", {"cN": 1, "cCH2": 5, "CH3": 1}),
    ("c1ccc2[nH]ccc2c1", {"cNH": 1, "afC": 2, "aCH": 6}),
    ("CC(C)(C)O", {"OH": 1, "C": 1, "CH3": 3}),
])
def test_molecules_that_the_groups_describe_are_kept(smiles, expected):
    assert saft_gamma_mie_groups(smiles) == expected


@needs_rdkit
@pytest.mark.parametrize("smiles, T_boil", [  # CRC Handbook
    ("O=C1CCCCC1", 428.55), ("O=C1CCCO1", 477.75), ("O=C1CCCCO1", 501.15), ("O=C1CCCCCO1", 488.15),
])
def test_cyclic_ketones_and_lactones_boil_near_one_atmosphere(smiles, T_boil):
    p = saftgammamieeos._pure_vapor_pressure(saft_gamma_mie_component(smiles), T_boil)
    assert 1.0 / 1.5 < p / 101325.0 < 1.5


def _sgm_warnings(groups, eos=saftgammamieeos):
    comps = [saft_gamma_mie_component(g) for g in groups]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        eos(Mixture(comps, 300.0, 1e5, [1.0 / len(comps)] * len(comps)), ThermoModel(eos=eos, phase="liquid"))
    return [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]


def test_warning_names_pairs_without_fitted_parameters():
    # Everything is fitted, and the weak bonds to an aromatic ring are not missed
    assert _sgm_warnings([{"CH2OH": 1, "CH3": 1}, {"H2O": 1}]) == []
    assert _sgm_warnings([{"CH2OH": 1, "CH3": 1}, {"aCH": 6}]) == []

    # Each time, although the parameters are cached: Python's own filter shows it once
    for _ in range(2):
        msg, = _sgm_warnings([{"CH3": 4, "CH": 2, "cO": 1}])
        assert "combining rule is used: CH\u2013cO" in msg and "hydrogen bond" not in msg

    msg, = _sgm_warnings([{"CH3CO": 1, "CH2": 1, "CH3": 1}, {"H2O": 1}])
    assert "donor and an acceptor: CH3CO\u2013H2O" in msg

    # A vapour pressure warns too, and values given by the user are fitted ones
    diipe = saft_gamma_mie_component({"CH3": 4, "CH": 2, "cO": 1})
    with pytest.warns(RuntimeWarning, match="CH\u2013cO"):
        saftgammamieeos._pure_vapor_pressure(diipe, 300.0)
    ext = saft_gamma_mie_model(table=extend_saft_gamma_mie(unlike={("CH", "cO"): (300.0, None)}))
    assert _sgm_warnings([{"CH3": 4, "CH": 2, "cO": 1}], ext) == []


#: Vapour pressures more than 2.5 times off at Tr = 0.7, although the groups describe the molecule
KNOWN_POOR = {"Paraldehyde", "P-Benzoquinone", "Terephthalic Acid", "Aziridine", "1,4-Dioxane",
              "Trans-1,2-Dimethylcyclopentane", "Propylene Oxide", "Vinyl acetate"}


@needs_rdkit
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:SAFT-gamma-Mie. less certain")
def test_vapour_pressures_over_the_database():
    """Agreement with Clapeyron.jl cannot find a wrong parameter or group assignment; measured data can."""
    names = json.loads((Path(pvttool.__file__).parent / "data" / "puredata.json").read_text(encoding="utf-8"))
    th = ThermoModel(eos=saftgammamieeos)
    ratio = {}
    for name in names["component_name"][::4]:
        c = Component.from_database(name)
        if c.smiles and sgm_gc._component_sgm_groups(c) is not None:
            r = eos_vapor_pressure(c, 0.7 * c.Tc, th) / c.vapor_pressure(0.7 * c.Tc)
            ratio[name] = max(r, 1.0 / r)
    assert len(ratio) > 50
    assert np.median(list(ratio.values())) < 1.12
    poor = {n for n, r in ratio.items() if r > 2.5}
    assert poor <= KNOWN_POOR, poor - KNOWN_POOR
