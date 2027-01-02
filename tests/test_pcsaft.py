"""Tests for PC(P)-SAFT and homosegmented GC-PC-SAFT."""

import dataclasses
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

import pvttool
from pvttool import (
    BIP,
    Component,
    FlashOptions,
    Mixture,
    ThermoModel,
    bubble_pressure,
    bubble_temperature,
    dew_pressure,
    eos_vapor_pressure,
    fugacity_coefficient_infinite_dilution,
    gcpcsafteos,
    lle_flash,
    pcsafteos,
    phase_envelope,
    phase_properties,
    saturated_liquid_volume,
    stability_lle_test,
    stability_test,
    vle_flash,
)
from pvttool.eos import (
    PCSAFT_SCHEMES,
    PCSAFTParameters,
    extend_gc_pcsaft,
    gc_pcsaft_bip,
    gc_pcsaft_component,
    gc_pcsaft_groups,
    gc_pcsaft_kij,
    gc_pcsaft_parameters,
    gc_pcsaft_table,
    pcsaft_model,
    pcsaft_monomer_fraction,
    pcsaft_parameters,
)
from pvttool._constants import R
from pvttool.eos import pcsaft as mod

_DATA_DIR = Path(pvttool.__file__).parent / "data"
_PCSAFT_DATA = json.loads((_DATA_DIR / "pcsaft.json").read_text(encoding="utf-8"))["constants"]
_GC_DATA = json.loads((_DATA_DIR / "gc_pcsaft.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Exact FeOs Helmholtz energy reference benchmarks
# ---------------------------------------------------------------------------

@pytest.fixture
def rdkit():
    return pytest.importorskip("rdkit")


needs_rdkit = pytest.mark.usefixtures("rdkit")


def _phi(T, rho_vec, pars):
    rho = sum(rho_vec)
    return mod._phi_nonassoc(T, rho, np.array(rho_vec) / rho, pars)


def _split_nonassoc_terms(T, rho_vec, pars):
    """Evaluate individual FeOs reference terms separately for unit checks."""
    t_inv = 1.0 / T
    d = [pars.sigma[i] * (1.0 - 0.12 * math.exp(-3.0 * pars.eps_k[i] * t_inv)) for i in range(pars.n)]
    z = [0.0, 0.0, 0.0, 0.0]
    for i in range(pars.n):
        rm = rho_vec[i] * pars.m[i]
        for k in range(4):
            z[k] += rm * d[i] ** k
    z = [mod._PI_6 * zk for zk in z]
    eta = z[3]
    omz = 1.0 - eta
    phi_hs = (
        3.0 * z[1] * z[2] / omz + z[2] ** 3 * mod._psi(eta, 1.0 / omz, -math.log(omz))[0] - z[0] * math.log(omz)
    ) / mod._PI_6
    phi_hc = 0.0
    for i in range(pars.n):
        g_hs = 1.0 / omz + 1.5 * d[i] * z[2] / omz**2 + 0.5 * (d[i] * z[2]) ** 2 / omz**3
        phi_hc -= rho_vec[i] * (pars.m[i] - 1.0) * math.log(g_hs)
    phi_total = _phi(T, rho_vec, pars)
    phi_disp = phi_total - phi_hs - phi_hc
    return phi_hs, phi_hc, phi_disp, phi_total


def test_feos_benchmark_propane_hc_and_disp():
    p = PCSAFTParameters(m=2.001829, sigma=3.618353, epsilon_k=208.1101)
    pars = mod._MixturePars([p], np.zeros((1, 1)), np.zeros((1, 1)), "DQ35")
    T, v = 250.0, 1000.0
    _, phi_hc, phi_disp, _ = _split_nonassoc_terms(T, [1.0 / v], pars)
    assert phi_hc * v == pytest.approx(-0.12402626171926148, rel=1e-10)
    assert phi_disp * v == pytest.approx(-1.0622531100351962, rel=1e-10)


def test_feos_benchmark_dipole_pure_and_ternary():
    dme = PCSAFTParameters(m=2.2634, sigma=3.2723, epsilon_k=210.29, mu=1.3)
    acetone = PCSAFTParameters(m=2.7447, sigma=3.2742, epsilon_k=232.99, mu=2.88)
    butanal = PCSAFTParameters(m=2.8825, sigma=3.4698, epsilon_k=247.09, mu=2.72)

    def _a_dip(params_list, T, v, n_vec):
        z = np.zeros((len(params_list), len(params_list)))
        p_full = mod._MixturePars(params_list, z, z, "DQ35")
        p_np = mod._MixturePars(
            [PCSAFTParameters(p.m, p.sigma, p.epsilon_k) for p in params_list], z, z, "DQ35"
        )
        rho = [ni / v for ni in n_vec]
        return (_phi(T, rho, p_full) - _phi(T, rho, p_np)) * v

    assert _a_dip([dme], 350.0, 1000.0, [1.0]) == pytest.approx(-1.40501033595417e-2, rel=1e-6)
    assert _a_dip([acetone, butanal, dme], 350.0, 1000.0, [1.0, 2.0, 3.0]) == pytest.approx(
        -1.4126308106201688, rel=1e-10
    )


def test_feos_benchmark_quadrupole_and_dme_co2_mix():
    co2 = PCSAFTParameters(m=1.5131, sigma=3.1869, epsilon_k=163.333, q=4.4)
    dme = PCSAFTParameters(m=2.2634, sigma=3.2723, epsilon_k=210.29, mu=1.3)
    T, v = 350.0, 1000.0

    # Pure CO2
    z1 = np.zeros((1, 1))
    p_full = mod._MixturePars([co2], z1, z1, "DQ35")
    p_np = mod._MixturePars([PCSAFTParameters(co2.m, co2.sigma, co2.epsilon_k)], z1, z1, "DQ35")
    a_q = (_phi(T, [1.0 / v], p_full) - _phi(T, [1.0 / v], p_np)) * v
    assert a_q == pytest.approx(-4.38559558854186e-2, rel=1e-6)

    # DME + CO2 (n=[1, 1], V=1000)
    z2 = np.zeros((2, 2))
    rho = [1.0 / v, 1.0 / v]
    p_d_only = mod._MixturePars([dme, PCSAFTParameters(co2.m, co2.sigma, co2.epsilon_k)], z2, z2, "DQ35")
    p_q_only = mod._MixturePars([PCSAFTParameters(dme.m, dme.sigma, dme.epsilon_k), co2], z2, z2, "DQ35")
    p_np2 = mod._MixturePars(
        [PCSAFTParameters(dme.m, dme.sigma, dme.epsilon_k), PCSAFTParameters(co2.m, co2.sigma, co2.epsilon_k)],
        z2, z2, "DQ35",
    )
    _, _, phi_disp, _ = _split_nonassoc_terms(T, rho, p_np2)
    a_dp = (_phi(T, rho, p_d_only) - _phi(T, rho, p_np2)) * v
    a_qp = (_phi(T, rho, p_q_only) - _phi(T, rho, p_np2)) * v
    assert phi_disp * v == pytest.approx(-1.6283622072860044, rel=1e-6)
    assert a_dp == pytest.approx(-1.35361827881345e-2, rel=1e-6)
    assert a_qp == pytest.approx(-4.20168059082731e-2, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. Validation, parameter table, and Component.from_pcsaft
# ---------------------------------------------------------------------------

def test_pcsaft_parameters_validation_and_lookup():
    assert len(_PCSAFT_DATA) >= 400
    assert pcsaft_parameters("000-00-0") is None
    for cas in ("74-82-8", "7732-18-5", "67-64-1", "124-38-9", "71-43-2"):
        c = Component.from_database(cas)
        assert c.pcsaft is not None
        assert c.pcsaft == pcsaft_parameters(cas)
    assert Component.from_database("Water").pcsaft.scheme in PCSAFT_SCHEMES
    assert Component.from_smiles("O", Tc=648.0).pcsaft is None

    with pytest.raises(ValueError, match="m must be"):
        PCSAFTParameters(m=0.0, sigma=3.5, epsilon_k=200.0)
    with pytest.raises(ValueError, match="sigma"):
        PCSAFTParameters(m=2.0, sigma=-1.0, epsilon_k=200.0)
    with pytest.raises(ValueError, match="epsilon_k"):
        PCSAFTParameters(m=2.0, sigma=3.5, epsilon_k=0.0)
    with pytest.raises(ValueError, match="mu"):
        PCSAFTParameters(m=2.0, sigma=3.5, epsilon_k=200.0, mu=-0.1)
    with pytest.raises(ValueError, match="q"):
        PCSAFTParameters(m=2.0, sigma=3.5, epsilon_k=200.0, q=-0.1)
    with pytest.raises(ValueError, match="scheme"):
        PCSAFTParameters(m=2.0, sigma=3.5, epsilon_k=200.0, scheme="BAD")
    with pytest.raises(ValueError, match="dq_variant"):
        pcsaft_model(dq_variant="DQ99")


def test_state_validation_and_from_pcsaft():
    p = PCSAFTParameters(m=2.0, sigma=3.6, epsilon_k=210.0)
    c = Component.from_pcsaft("CustomAlkane", p, MW=0.044)
    assert math.isnan(c.Tc) and math.isnan(c.Pc) and math.isnan(c.acentric_factor)
    assert c.pcsaft == p
    mix = Mixture([c], temperature=300.0, pressure=1e5)
    th = ThermoModel(eos=pcsafteos)
    with pytest.raises(ValueError, match="temperature"):
        pcsafteos(dataclasses.replace(mix, temperature=0.0), th)
    with pytest.raises(ValueError, match="pressure"):
        pcsafteos(dataclasses.replace(mix, pressure=-5.0), th)


# ---------------------------------------------------------------------------
# 3. Thermodynamic consistency, Maxwell identities, Gibbs-Duhem & inf. dilution
# ---------------------------------------------------------------------------

def _consistency_mixtures():
    m_ch4, m_hex = Component.from_database_array(["Methane", "n-Hexane"])
    bip1 = BIP(2)
    bip1.eos_cons = np.array([[0.0, 0.03], [0.03, 0.0]])
    bip1.eos_tdep = np.array([[0.0, -5e-5], [-5e-5, 0.0]])
    yield "nonpolar_kijT", Mixture([m_ch4, m_hex], temperature=320.0, pressure=2e6, mole_fraction=[0.4, 0.6], bip=bip1), pcsafteos

    w, eth, but = Component.from_database_array(["Water", "Ethanol", "1-Butanol"])
    yield "associating_ternary", Mixture([w, eth, but], temperature=350.0, pressure=1e6, mole_fraction=[0.5, 0.3, 0.2]), pcsafteos

    ac, dee, ea = Component.from_database_array(["Acetone", "Diethyl ether", "Ethyl acetate"])
    yield "dipolar_ternary", Mixture([ac, dee, ea], temperature=330.0, pressure=5e5, mole_fraction=[0.4, 0.35, 0.25]), pcsafteos

    co2, ac = Component.from_database_array(["Carbon dioxide", "Acetone"])
    yield "dipolar_quadrupolar", Mixture([co2, ac], temperature=310.0, pressure=3e6, mole_fraction=[0.6, 0.4]), pcsafteos

    yield "dipolar_quadrupolar_DQ44", Mixture([co2, ac], temperature=310.0, pressure=3e6, mole_fraction=[0.6, 0.4]), pcsaft_model(dq_variant="DQ44")

    # GC-PC-SAFT including a multi-OH diol (1,4-butanediol) + toluene
    diol = gc_pcsaft_component({"OH": 2, "CH2": 4}, name="1,4-Butanediol")
    tol = gc_pcsaft_component({"CH3": 1, "C_arom": 1, "CH_arom": 5}, name="Toluene")
    yield "gcpcsaft_diol_toluene", Mixture([diol, tol], temperature=380.0, pressure=2e5, mole_fraction=[0.3, 0.7]), gcpcsafteos


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
@pytest.mark.parametrize("name,mix,eos_fn", list(_consistency_mixtures()), ids=lambda v: v if isinstance(v, str) else "")
def test_residual_and_maxwell_identities(name, mix, eos_fn, phase):
    th = ThermoModel(eos=eos_fn, phase=phase)
    T, P = mix.temperature, mix.pressure
    x = mix.mole_fraction

    def eval_at(t=T, p=P):
        m = dataclasses.replace(mix, temperature=t, pressure=p)
        m.mole_fraction, m.bip = mix.mole_fraction, mix.bip
        r = eos_fn(m, th)
        v = r.Z * R * t / p
        return float(x @ np.log(r.fugacity)), v, np.log(r.fugacity), r

    g0, v0, ln_phi0, pr = eval_at()
    hT, hP = 0.01, max(10.0, 1e-5 * P)
    gp, vp, _, pr_Tp = eval_at(t=T + hT)
    gm, vm, _, pr_Tm = eval_at(t=T - hT)
    _, v_Pp, _, _ = eval_at(p=P + hP)
    _, v_Pm, _, _ = eval_at(p=P - hP)

    HR_fd = -R * T**2 * (gp - gm) / (2.0 * hT)
    Cp_R_fd = (pr_Tp.HR - pr_Tm.HR) / (2.0 * hT)
    dv_dT_fd = (vp - vm) / (2.0 * hT)
    dv_dP_fd = (v_Pp - v_Pm) / (2.0 * hP)
    Cv_R_fd = Cp_R_fd + R + T * dv_dT_fd**2 / dv_dP_fd

    assert pr.GR == pytest.approx(R * T * g0, rel=1e-9, abs=1e-6)
    assert pr.HR == pytest.approx(HR_fd, rel=1e-6, abs=1e-3)
    assert pr.SR == pytest.approx((HR_fd - R * T * g0) / T, rel=1e-6, abs=1e-5)
    assert pr.Cp_R == pytest.approx(Cp_R_fd, rel=1e-5, abs=1e-3)
    assert pr.Cv_R == pytest.approx(Cv_R_fd, rel=1e-5, abs=1e-3)

    # Gibbs-Duhem / chemical potential check
    n = len(x)
    eps = 1e-6
    for i in range(n):
        xp = x.copy()
        xp[i] += eps
        xp /= xp.sum()
        xm = x.copy()
        xm[i] -= eps
        xm /= xm.sum()
        mp = dataclasses.replace(mix, mole_fraction=xp)
        mp.bip = mix.bip
        mm = dataclasses.replace(mix, mole_fraction=xm)
        mm.bip = mix.bip
        phi_p = eos_fn(mp, th).fugacity
        phi_m = eos_fn(mm, th).fugacity
        assert np.isfinite(phi_p[i]) and np.isfinite(phi_m[i])
        g_p = float(xp @ np.log(phi_p))
        g_m = float(xm @ np.log(phi_m))
        d_gn = (g_p * (1.0 + eps) - g_m * (1.0 - eps)) / (2.0 * eps)
        sum_x_dlnphi = float(x @ (np.log(phi_p) - np.log(phi_m)) / (2.0 * eps))
        assert abs(sum_x_dlnphi) < 1e-4, f"{name}: Gibbs-Duhem violated: {sum_x_dlnphi}"
        _ = d_gn


def test_infinite_dilution_dipole_in_quadrupole_and_low_density():
    co2, ac = Component.from_database_array(["Carbon dioxide", "Acetone"])
    th = ThermoModel(eos=pcsafteos, phase="liquid")
    m0 = Mixture([co2, ac], temperature=310.0, pressure=3e6, mole_fraction=[1.0, 0.0])
    m_eps = Mixture([co2, ac], temperature=310.0, pressure=3e6, mole_fraction=[1.0 - 1e-8, 1e-8])
    phi0 = pcsafteos(m0, th).fugacity
    phi_eps = pcsafteos(m_eps, th).fugacity
    assert np.all(np.isfinite(phi0))
    assert phi0[1] == pytest.approx(phi_eps[1], rel=1e-5)

    # Also test trace acetone in CO2 via fugacity_coefficient_infinite_dilution
    phi_inf = fugacity_coefficient_infinite_dilution(ac, [co2], [1.0], 310.0, 3e6, th)
    assert phi_inf == pytest.approx(phi0[1], rel=1e-12)

    # Ultra-low pressure heavy n-alkane (exercises BMCSL z -> 0 polynomial branch)
    c20 = gc_pcsaft_component({"CH3": 2, "CH2": 18}, name="n-Eicosane")
    m_low = Mixture([c20], temperature=300.0, pressure=1e-10)
    r_low = pcsafteos(m_low, ThermoModel(eos=pcsafteos, phase="vapor"))
    assert r_low.z_vap == pytest.approx(1.0, rel=1e-9)
    assert r_low.z_liq < 1e-11
    assert np.isfinite(r_low.fugacity[0])
    assert all(math.isfinite(getattr(r_low, a)) for a in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"))


# ---------------------------------------------------------------------------
# 4. Pure-component accuracy (pcsaft.json vs puredata.json)
# ---------------------------------------------------------------------------

def test_pure_pcsaft_vapor_pressures_and_liquid_densities():
    names = ["Methane", "Propane", "n-Hexane", "n-Octane", "Benzene", "Toluene",
             "Water", "Methanol", "Ethanol", "Acetone", "Carbon dioxide"]
    for name in names:
        c = Component.from_database(name)
        assert c.pcsaft is not None
        T = max(0.65 * c.Tc, c.psat_T_range[0] + 10.0)
        if T > 0.85 * c.Tc:
            T = 0.75 * c.Tc
        p_ref = c.vapor_pressure(T)
        p_saft = eos_vapor_pressure(c, T, ThermoModel(eos=pcsafteos))
        tol_p = 0.09 if name == "Carbon dioxide" else 0.05
        assert abs(p_saft / p_ref - 1.0) < tol_p, f"{name}: {p_saft:.4g} vs {p_ref:.4g}"

        # Saturated liquid volume check (Gross & Sadowski 2002 2B water is ~8% above real v_liq)
        if math.isfinite(c.Vc) and c.Vc > 0:
            mix = Mixture([c], temperature=T, pressure=max(p_saft, 1e5))
            z_l = pcsafteos(mix, ThermoModel(eos=pcsafteos, phase="liquid")).z_liq
            v_saft = z_l * R * T / mix.pressure
            v_ref = float(saturated_liquid_volume(c.Tc, c.acentric_factor, T, c.Vc))
            tol_v = 0.085 if name in ("Water", "Ethanol") else 0.06
            assert abs(v_saft / v_ref - 1.0) < tol_v, f"{name} v_liq: {v_saft:.4g} vs {v_ref:.4g}"


@pytest.mark.slow
def test_pure_pcsaft_table_wide_check():
    """Verify no CAS mismatch or unit bug across the 105 pure entries."""
    bad = []
    tested = 0
    for cas, row in _PCSAFT_DATA.items():
        c = Component.from_database(cas)
        T = max(0.65 * c.Tc, c.psat_T_range[0] + 5.0)
        if T >= 0.90 * c.Tc or not math.isfinite(T):
            continue
        p_ref = c.vapor_pressure(T)
        if not (math.isfinite(p_ref) and p_ref > 1.0):
            continue
        try:
            p_saft = eos_vapor_pressure(c, T, ThermoModel(eos=pcsafteos))
        except ValueError:
            bad.append((c.name, "no-conv"))
            continue
        tested += 1
        if abs(p_saft / p_ref - 1.0) > 0.15:
            bad.append((c.name, p_saft / p_ref - 1.0))
    assert tested >= 400
    assert len(bad) / tested <= 0.05, f"Too many poor pure fits: {bad}"


# ---------------------------------------------------------------------------
# 5. Homosegmented GC-PC-SAFT & SMARTS fragmentation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles,expected", [
    ("CCCCCC", {"CH3": 2, "CH2": 4}),
    ("CC(C)CC", {"CH3": 3, "CH2": 1, ">CH": 1}),
    ("CC(C)(C)C", {"CH3": 4, ">C<": 1}),
    ("C=CCC", {"=CH2": 1, "=CH": 1, "CH2": 1, "CH3": 1}),
    ("C#CCC", {"C≡CH": 1, "CH2": 1, "CH3": 1}),
    ("C1CCCC1", {"CH2_pent": 5}),
    ("C1CCCCC1", {"CH2_hex": 6}),
    ("c1ccccc1", {"CH_arom": 6}),
    ("Cc1ccccc1", {"CH3": 1, "C_arom": 1, "CH_arom": 5}),
    ("CCC=O", {"CH=O": 1, "CH2": 1, "CH3": 1}),
    ("CC(=O)C", {">C=O": 1, "CH3": 2}),
    ("COCC", {"OCH3": 1, "CH2": 1, "CH3": 1}),
    ("CCOCC", {"OCH2": 1, "CH2": 1, "CH3": 2}),
    ("O=COCC", {"HCOO": 1, "CH2": 1, "CH3": 1}),
    ("CCOC(=O)C", {"COO": 1, "CH2": 1, "CH3": 2}),
    ("CCCCO", {"OH": 1, "CH2": 3, "CH3": 1}),
    ("CCCN", {"NH2": 1, "CH2": 2, "CH3": 1}),
])
@needs_rdkit
def test_gc_pcsaft_smarts_fragmentation(smiles, expected):
    assert gc_pcsaft_groups(smiles) == expected


@pytest.mark.parametrize("smiles", [
    "[C-]#[O+]", "C", "c1ccc2ccccc2c1", "not-a-smiles", "",
    "CO", "[2H]C([2H])([2H])O", "C[O-]",  # methanol is not an ether's OCH3
])
@needs_rdkit
def test_gc_pcsaft_exclusions_and_invalid(smiles):
    with pytest.raises(ValueError):
        gc_pcsaft_groups(smiles)


@needs_rdkit
def test_gc_pcsaft_groups_keep_ethers_and_isotopes():
    assert gc_pcsaft_groups("COC") == {"OCH3": 1, "CH3": 1}
    assert gc_pcsaft_groups("COc1ccccc1") == {"OCH3": 1, "CH_arom": 5, "C_arom": 1}
    assert gc_pcsaft_groups("[2H]C([2H])([2H])CC") == gc_pcsaft_groups("CCC")


@needs_rdkit
def test_gc_pcsaft_groups_check_the_mass(monkeypatch):
    """FeOs's own OCH3 pattern covers every atom of methanol, but not its hydroxyl hydrogen."""
    from rdkit import Chem

    from pvttool.eos.pcsaft import gc as gc_mod

    pattern = Chem.MolFromSmarts("[$([O][C]);!$([O][C]=O)][CH3]")
    monkeypatch.setattr(gc_mod, "_compile_smarts_cached", lambda chem: [("OCH3", pattern, 1)])
    with pytest.raises(ValueError, match="31.03 g/mol, but the molecule 32.04"):
        gc_pcsaft_groups("CO")


def _phi_liquid(names, eos, T=350.0):
    mix = Mixture([Component.from_database(n) for n in names], temperature=T, pressure=1e5, mole_fraction=[0.5, 0.5])
    return eos(mix, ThermoModel(eos=eos, phase="liquid")).fugacity


@needs_rdkit
def test_gcpcsaft_warns_where_the_groups_do_not_cover_a_component():
    with pytest.warns(RuntimeWarning) as caught:
        phi = _phi_liquid(["Methanol", "n-Hexane"], gcpcsafteos, T=320.0)
    text = [str(w.message) for w in caught]
    assert len(text) == 2 and all("'Methanol'" in t for t in text)
    assert "Component.pcsaft" in text[0] and "k_ij = 0" in text[1]
    # Methanol keeps its hydrogen bond: 40.7 with the OCH3 group, 0.63 with PC-SAFT for both
    assert 0.5 < phi[0] < 0.8

    methanol, hexane = (Component.from_database(n) for n in ("Methanol", "n-Hexane"))
    with pytest.warns(RuntimeWarning, match="'Methanol'.*k_ij = 0"):
        assert gc_pcsaft_bip([methanol, hexane]).eos_cons[0, 1] == 0.0
    # A k_ij of the user's own leaves only the warning about the parameters
    mix = Mixture([methanol, hexane], temperature=320.0, pressure=1e5, mole_fraction=[0.5, 0.5])
    mix.bip.eos_cons[0, 1] = mix.bip.eos_cons[1, 0] = 0.02
    with pytest.warns(RuntimeWarning) as caught:
        gcpcsafteos(mix, ThermoModel(eos=gcpcsafteos, phase="liquid"))
    assert len(caught) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _phi_liquid(["n-Hexane", "n-Decane"], gcpcsafteos)
        _phi_liquid(["Ethanol", "Water"], pcsafteos)


@needs_rdkit
def test_gcpcsaft_without_rdkit_raises(monkeypatch):
    names = ["n-Hexane", "n-Decane"]
    expected = _phi_liquid(names, gcpcsafteos)
    groups = [gc_pcsaft_groups(Component.from_database(n).smiles) for n in names]
    mod._smiles_gc_groups.cache_clear()
    monkeypatch.setitem(sys.modules, "rdkit", None)
    with pytest.raises(ImportError, match="need RDKit"):
        _phi_liquid(names, gcpcsafteos)
    # Neither stored groups nor pure-component parameters need it
    comps = [Component.from_database(n) for n in names]
    for c, g in zip(comps, groups):
        c.groups["GC-PC-SAFT"] = g
    mix = Mixture(comps, temperature=350.0, pressure=1e5, mole_fraction=[0.5, 0.5])
    np.testing.assert_allclose(gcpcsafteos(mix, ThermoModel(eos=gcpcsafteos, phase="liquid")).fugacity, expected, rtol=1e-12)
    assert np.all(np.isfinite(_phi_liquid(names, pcsafteos)))


@needs_rdkit
def test_gc_pcsaft_kij_combining_rule_matches_feos():
    """Matches FeOs parameters.rs::utils::test_kij."""
    propane = {"CH3": 2, "CH2": 1}
    ethanol = {"CH3": 1, "CH2": 1, "OH": 1}
    kij = gc_pcsaft_kij(propane, ethanol, binary_overrides={("CH3", "OH"): -0.2, ("CH2", "OH"): -0.1})
    assert kij == pytest.approx(-0.5 / 9.0, rel=1e-14)
    # Check Rehner 2023 binary table loaded
    assert len(_GC_DATA["binary"]) == 134
    bip = gc_pcsaft_bip([gc_pcsaft_component("CCCCCC"), gc_pcsaft_component("Cc1ccccc1")])
    assert bip.eos_cons[0, 1] != 0.0 and bip.eos_cons[0, 1] == bip.eos_cons[1, 0]


@pytest.mark.parametrize("name", [
    "n-Hexane", "n-Decane", "Toluene", "Acetone", "Ethyl acetate",
    "Diethyl ether", "1-Butanol", "1-Octanol",
])
@needs_rdkit
def test_gc_pcsaft_smiles_only_vapor_pressure_and_density(name):
    ref = Component.from_database(name)
    gc = gc_pcsaft_component(ref.smiles, name=f"GC-{name}")
    assert math.isnan(gc.Tc) and math.isnan(gc.Pc) and math.isnan(gc.acentric_factor)
    T = max(0.65 * ref.Tc, ref.psat_T_range[0] + 10.0)
    if T > 0.85 * ref.Tc:
        T = 0.75 * ref.Tc
    p_ref = ref.vapor_pressure(T)
    p_gc = eos_vapor_pressure(gc, T, ThermoModel(eos=gcpcsafteos))
    assert abs(p_gc / p_ref - 1.0) < 0.25, f"{name}: p_gc={p_gc:.4g} vs p_ref={p_ref:.4g}"

    mix = Mixture([gc], temperature=T, pressure=max(p_gc, 1e5))
    z_l = gcpcsafteos(mix, ThermoModel(eos=gcpcsafteos, phase="liquid")).z_liq
    v_gc = z_l * R * T / mix.pressure
    v_ref = float(saturated_liquid_volume(ref.Tc, ref.acentric_factor, T, ref.Vc))
    assert abs(v_gc / v_ref - 1.0) < 0.12, f"{name} v_liq: {v_gc:.4g} vs {v_ref:.4g}"


# ---------------------------------------------------------------------------
# 6. Phase equilibria, critical-constant-free flashes, and monomer fraction
# ---------------------------------------------------------------------------

@pytest.mark.slow
@needs_rdkit
def test_flash_and_envelope_without_critical_constants():
    c1 = gc_pcsaft_component("CCCCCC", name="Hexane-GC")
    c2 = gc_pcsaft_component("Cc1ccccc1", name="Toluene-GC")
    mix = Mixture([c1, c2], temperature=360.0, pressure=101325.0, mole_fraction=[0.5, 0.5])
    th = ThermoModel(eos=gcpcsafteos)

    bub = bubble_pressure(mix, th)
    assert bub.converged and 1e4 < bub.P < 5e5 and bub.incipient[0] > bub.incipient[1]

    tb = bubble_temperature(mix, th)
    assert tb.converged and 330.0 < tb.T < 400.0 and tb.incipient[0] > tb.incipient[1]

    dew = dew_pressure(mix, th)
    assert dew.converged and dew.P < bub.P and dew.incipient[1] > dew.incipient[0]

    # Pure boiling temperature without critical constants
    tb1 = bubble_temperature(Mixture([c1], temperature=300.0, pressure=101325.0), th)
    assert tb1.converged and tb1.T == pytest.approx(341.9, abs=3.0) and tb1.incipient[0] == pytest.approx(1.0)

    # Stability & VLE flash inside two-phase region
    mix2 = Mixture([c1, c2], temperature=360.0, pressure=0.5 * (bub.P + dew.P), mole_fraction=[0.5, 0.5])
    flags, _, _, _ = stability_test(mix2, th)
    assert 2 in flags
    vle = vle_flash(mix2, th, FlashOptions())
    assert vle.converged and 0.0 < vle.beta_v < 1.0
    assert np.allclose(vle.x * (1.0 - vle.beta_v) + vle.y * vle.beta_v, [0.5, 0.5], atol=1e-6)

    # Phase envelope
    env = phase_envelope(mix, th)
    assert env.complete and env.critical_point is not None and len(env.temperature) > 10


def test_lle_and_monomer_fraction():
    w, hex_c = Component.from_database_array(["Water", "n-Hexane"])
    mix = Mixture([w, hex_c], temperature=298.15, pressure=101325.0, mole_fraction=[0.5, 0.5])
    th = ThermoModel(eos=pcsafteos)
    flags, _, _, _ = stability_lle_test(mix, th)
    assert 2 in flags
    lle = lle_flash(mix, th, FlashOptions())
    assert lle.split and lle.converged and 0.0 < lle.beta < 1.0
    assert max(lle.x1[0], lle.x2[0]) > 0.99 and min(lle.x1[0], lle.x2[0]) < 0.05

    # Monomer fraction: strongly bonded in liquid water, nearly 1.0 in dilute vapor
    wm_l = Mixture([w], temperature=298.15, pressure=101325.0)
    wm_v = Mixture([w], temperature=500.0, pressure=1000.0)
    xm_l = pcsaft_monomer_fraction(wm_l, ThermoModel(eos=pcsafteos, phase="liquid"))
    xm_v = pcsaft_monomer_fraction(wm_v, ThermoModel(eos=pcsafteos, phase="vapor"))
    assert xm_l[0] < 0.2
    assert xm_v[0] > 0.99

    # Phase properties on pure liquid water (Gross & Sadowski 2002 2B gives ~922 kg/m^3 at 298 K)
    pp = phase_properties(wm_l, ThermoModel(eos=pcsafteos, phase="liquid"))
    assert pp.density == pytest.approx(922.0, rel=0.01)
    assert math.isfinite(pp.Cp) and math.isfinite(pp.speed_of_sound)


# ---------------------------------------------------------------------------
# The isotherm: closed-form derivatives, density roots, sites
# ---------------------------------------------------------------------------

#: (mixture, phase, Z, ln phi, HR, Cp_R) from the implementation before _Isotherm, which used forward-mode
#: differentiation for all derivatives and agreed with FeOs 0.12 to 1.5e-11 in ln phi.
_REFERENCE = [
    ("assoc", "liquid", 0.00110966651618, [0.670405116679, -0.381915318942], -39082.00431, 36.7954355),
    ("assoc", "vapor", 0.968784006878, [-0.0442850198934, -0.025864417911], -671.6867063, 14.17867597),
    ("cross", "liquid", 0.00264337748664, [-0.264400025529, 0.445525228107], -32912.69102, 58.33556713),
    ("cross", "vapor", 0.97048056452, [-0.0518656852145, -0.0144325973762], -416.6518339, 7.926486238),
    ("polar", "liquid", 0.145812402143, [-4.63351097225, 0.00663175856193, -4.80451851865], -20802.01787, 45.5163672),
    ("dq44", "liquid", 0.047927613029, [-4.05536709648, 0.927343741056], -22091.38647, 45.20317749),
    ("absent", "liquid", 0.15830060435, [-4.31559999014, -0.540212098769, -0.97060848389], -10759.35369, 126.6384694),
]
_STATES = {
    "assoc": (["Ethanol", "Water"], [0.3, 0.7], 355.0, 1.01325e5, {}),
    "cross": (["Ethanol", "Acetone"], [0.4, 0.6], 330.0, 1e5, {"cross_assoc": {(0, 1): (1800.0, 0.03)}}),
    "polar": (["Acetone", "Carbon dioxide", "n-Hexane"], [0.3, 0.5, 0.2], 300.0, 5e6, {}),
    "dq44": (["Acetone", "Carbon dioxide"], [0.5, 0.5], 300.0, 2e6, {"dq_variant": "DQ44"}),
    "absent": (["Acetone", "Carbon dioxide", "Water"], [0.0, 1.0, 0.0], 290.0, 7e6, {}),
}


def _state(key):
    names, x, T, P, options = _STATES[key]
    mix = Mixture([Component.from_database(n) for n in names], temperature=T, pressure=P, mole_fraction=x)
    off = 1.0 - np.eye(len(names))
    mix.bip.eos_cons, mix.bip.eos_tdep = 0.02 * off, -3e-5 * off
    return mix, mod.pcsaft_model(**options)


def _isotherm(key):
    mix, eos = _state(key)
    pars = mod._mixture_pars([c.pcsaft for c in mix.components], mix.bip.eos_cons, mix.bip.eos_tdep,
                             eos.dq_variant, mix.components, eos.cross_assoc)
    return mod._Isotherm(mix.temperature, np.asarray(mix.mole_fraction, dtype=float), pars)


@pytest.mark.parametrize("key, phase, Z, ln_phi, HR, Cp_R", _REFERENCE)
def test_mixture_reference_values(key, phase, Z, ln_phi, HR, Cp_R):
    mix, eos = _state(key)
    r = eos(mix, ThermoModel(eos=eos, phase=phase, compute_fugacity=True, compute_residuals=True))
    assert r.Z == pytest.approx(Z, rel=1e-10)
    np.testing.assert_allclose(np.log(r.fugacity), ln_phi, rtol=0.0, atol=1e-10)
    assert r.HR == pytest.approx(HR, rel=1e-8)
    assert r.Cp_R == pytest.approx(Cp_R, rel=1e-8)


@pytest.mark.parametrize("key", list(_STATES))
@pytest.mark.parametrize("eta", [3e-5, 2e-4, 0.03, 0.2, 0.42])
def test_isotherm_derivatives(key, eta):
    iso = _isotherm(key)
    rho = eta / iso.eta_factor
    phi, phi_r, phi_rr = iso.phi(rho)
    if iso.pairs:
        a, a_r, a_rr = iso.association(rho)[:3]
        h = 1e-5 * rho
        up, down = iso.association(rho + h), iso.association(rho - h)
        assert a_r == pytest.approx((up[0] - down[0]) / (2.0 * h), rel=1e-7)
        assert a_rr == pytest.approx((up[1] - down[1]) / (2.0 * h), rel=1e-6)
        phi, phi_r, phi_rr = phi - a, phi_r - a_r, phi_rr - a_rr
    jet = mod._phi_nonassoc(iso.T, mod.Jet2(rho, 1.0, 0.0), iso.x, iso.pars)
    assert phi == pytest.approx(jet.v, rel=1e-9)
    assert phi_r == pytest.approx(jet.d1, rel=1e-9)
    assert phi_rr == pytest.approx(jet.d2, rel=1e-8)

    # dPhi / drho_i, one-sided for an absent component
    gradient = iso.dphi_dn(rho)[0]
    n_i, h = rho * iso.x, 1e-6 * rho

    def total(n):
        other = mod._Isotherm(iso.T, n / n.sum(), iso.pars)
        return other.phi(float(n.sum()))[0]

    for i in range(len(n_i)):
        e = h * np.eye(len(n_i))[i]
        if n_i[i] > 0.0:
            numeric = (total(n_i + e) - total(n_i - e)) / (2.0 * h)
        else:
            numeric = (4.0 * total(n_i + e) - 3.0 * total(n_i) - total(n_i + 2.0 * e)) / (2.0 * h)
        assert gradient[i] == pytest.approx(numeric, rel=1e-5, abs=1e-9)


def test_density_roots_take_few_evaluations(monkeypatch):
    """Most of the time of the EOS is in these; the limits are some above the present counts."""
    calls = []
    evaluate = mod._eval_eta
    monkeypatch.setattr(mod, "_eval_eta", lambda *a: calls.append(1) or evaluate(*a))
    for key, P, limit in (("assoc", 1.01325e5, 13), ("assoc", 1e3, 14), ("absent", 1e3, 19), ("polar", 5e7, 9),
                          ("polar", 5e6, 20)):
        calls.clear()
        iso = _isotherm(key)
        _, _, rho_l, rho_v = mod._solve_roots_eta(P, iso)
        assert len(calls) <= limit, (key, P)
        for rho in (rho_l, rho_v):
            p, dp = iso.pressure(rho)
            assert abs((p - P) / (dp * rho)) < 1e-12   # the relative error of the density


def test_only_an_absent_component_bonds():
    """A donor in a solvent that only accepts: at x = 0 no two of the molecules present bond."""
    site = dict(epsilon_k_ab=2000.0, kappa_ab=0.03)
    donor = Component.from_pcsaft("donor", PCSAFTParameters(2.5, 3.5, 250.0, scheme="1P", **site))
    acceptor = Component.from_pcsaft("acceptor", PCSAFTParameters(2.8, 3.4, 240.0, scheme="1N", **site))
    phi = [pcsafteos(Mixture([donor, acceptor], temperature=330.0, pressure=1e5, mole_fraction=[x, 1.0 - x]),
                     ThermoModel(eos=pcsafteos, phase="liquid")).fugacity[0] for x in (0.0, 1e-9)]
    assert phi[0] == pytest.approx(phi[1], rel=1e-7)
    assert phi[0] < 0.2   # 1.80 without the bond


def test_solvation_and_induced_cross_association():
    """Sites with zero epsilon_k_ab or kappa_ab are kept for cross-association overrides and combining."""
    water = Component.from_database("Water")
    base_p = PCSAFTParameters(m=2.8913, sigma=3.2279, epsilon_k=247.42)
    solv_zero = Component.from_pcsaft(
        "solv_zero", PCSAFTParameters(m=2.8913, sigma=3.2279, epsilon_k=247.42, scheme="1N", epsilon_k_ab=0.0, kappa_ab=0.0),
    )
    solv_ind = Component.from_pcsaft(
        "solv_ind", PCSAFTParameters(m=2.8913, sigma=3.2279, epsilon_k=247.42, scheme="1N", epsilon_k_ab=0.0, kappa_ab=0.02),
    )
    solv_base = Component.from_pcsaft("solv_base", base_p)

    # Pure solvating species must remain non-associating (monomer fraction == 1.0)
    assert pcsaft_monomer_fraction(Mixture([solv_zero], temperature=300.0, pressure=1e5), phase="liquid")[0] == 1.0
    assert pcsaft_monomer_fraction(Mixture([solv_ind], temperature=300.0, pressure=1e5), phase="liquid")[0] == 1.0

    # Without override, eps=0, kap=0 matches the non-associating baseline
    phi_base = pcsafteos(Mixture([solv_base, water], temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]),
                         ThermoModel(eos=pcsafteos, phase="liquid")).fugacity
    phi_zero = pcsafteos(Mixture([solv_zero, water], temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]),
                         ThermoModel(eos=pcsafteos, phase="liquid")).fugacity
    np.testing.assert_allclose(phi_zero, phi_base, rtol=1e-12)

    # Explicit cross_assoc override with (eps, kap) and (None, kap) changes phi
    eos_ov = pcsaft_model(cross_assoc={(0, 1): (1500.0, 0.02)})
    phi_ov = eos_ov(Mixture([solv_zero, water], temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]),
                    ThermoModel(eos=eos_ov, phase="liquid")).fugacity
    assert not np.allclose(phi_ov, phi_base, rtol=1e-3)

    eos_mean = pcsaft_model(cross_assoc={(0, 1): (None, 0.02)})
    phi_mean = eos_mean(Mixture([solv_zero, water], temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]),
                        ThermoModel(eos=eos_mean, phase="liquid")).fugacity
    assert not np.allclose(phi_mean, phi_base, rtol=1e-3)

    # Induced association (eps=0, kap>0) combines via Wolbach-Sandler without an override
    phi_ind = pcsafteos(Mixture([solv_ind, water], temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5]),
                        ThermoModel(eos=pcsafteos, phase="liquid")).fugacity
    assert not np.allclose(phi_ind, phi_base, rtol=1e-3)


@pytest.mark.parametrize("name", ["Acetic acid", "Water"])
@pytest.mark.parametrize("P", [1e-11, 1e-14, 1e-18])
def test_pcsaft_low_pressure_vapor_root_svoc_regime(name, P):
    c = Component.from_database(name)
    if c.pcsaft is None:
        pytest.skip(f"{name} has no built-in PC-SAFT parameters")
    th = ThermoModel(eos=pcsafteos, phase="vapor")
    r = pcsafteos(Mixture([c], temperature=298.15, pressure=P), th)
    assert r.z_vap == pytest.approx(1.0, rel=1e-9)
    assert abs(r.HR) < 1e-6
    assert np.all(np.isfinite(r.fugacity))
    assert all(math.isfinite(getattr(r, a)) for a in ("HR", "SR", "GR", "VR", "Cp_R", "Cv_R", "dP_dT", "dP_dv"))


@needs_rdkit
def test_pcsaft_monomer_fraction_forwards_use_gc_kij():
    mix = Mixture(Component.from_database_array(["Ethanol", "Acetone"]), temperature=350.0, pressure=1e5, mole_fraction=[0.5, 0.5])
    th_gc = ThermoModel(eos=gcpcsafteos, phase="liquid")
    _, X_true = mod._evaluate_pcsaft(
        mix, th_gc, prefer_gc=True, use_gc_fallback=True, use_gc_kij=True,
    )
    xm_gc = pcsaft_monomer_fraction(mix, th_gc)
    xm_no_kij = pcsaft_monomer_fraction(mix, th_gc, use_gc_kij=False)
    assert xm_gc[0] == pytest.approx(X_true[0] * X_true[1], rel=1e-12)
    assert not np.isclose(xm_gc[0], xm_no_kij[0], rtol=1e-3)


@pytest.mark.slow
@needs_rdkit
def test_gcpcsaft_near_azeotropic_phase_envelope():
    mix = Mixture(Component.from_database_array(["n-Hexane", "Acetone"]), temperature=300.0, pressure=1e5, mole_fraction=[0.5, 0.5])
    env = phase_envelope(mix, ThermoModel(eos=gcpcsafteos))
    assert env.complete and env.critical_point is not None
    assert env.critical_point[0] == pytest.approx(507.2, abs=1.0)
    assert env.critical_point[1] / 1e5 == pytest.approx(43.6, abs=1.0)


@needs_rdkit
def test_gc_pcsaft_h2o_and_induced_association():
    assert gc_pcsaft_groups("O") == {"H2O": 1}
    p_h2o = gc_pcsaft_parameters("O")
    assert p_h2o.scheme == "2B" and p_h2o.epsilon_k_ab == pytest.approx(2500.7)

    # Rehner (2023) adds induced acceptor site (nb=1, eps=0, kappa=0.006825) on >C=O, ethers, esters
    p_ace = gc_pcsaft_parameters("CC(=O)C")
    assert any(kind == "N" and mult == 1.0 for kind, mult, _, _ in p_ace.resolved_sites())

    # Ethanol/Acetone under gcpcsafteos stays finite and satisfies Gibbs-Duhem / monomer check
    mix = Mixture(Component.from_database_array(["Ethanol", "Acetone"]), temperature=330.0, pressure=1e5, mole_fraction=[0.5, 0.5])
    th = ThermoModel(eos=gcpcsafteos, phase="liquid")
    r = gcpcsafteos(mix, th)
    assert r.z_liq < r.z_vap and np.all(np.isfinite(r.fugacity)) and math.isfinite(r.HR)
    xm = pcsaft_monomer_fraction(mix, th)
    assert 0.0 < xm[0] < 1.0 and 0.0 < xm[1] <= 1.0


@needs_rdkit
def test_extend_gc_pcsaft_custom_group_and_immutability():
    base = gc_pcsaft_table()
    n_base_groups = len(base.groups)
    n_base_binary = len(base.binary)

    ext = extend_gc_pcsaft(
        groups={
            "ACCl": {
                "molarweight": 47.4637,
                "m": 0.72,
                "sigma": 3.70,
                "epsilon_k": 340.0,
                "smarts": "[cX3H0][Cl]",
            },
        },
        binary={("ACCl", "CH_arom"): -0.02, ("ACCl", "H2O"): 0.08},
        variant="GC-PC-SAFT-Cl",
    )
    assert len(base.groups) == n_base_groups
    assert len(base.binary) == n_base_binary
    assert "ACCl" not in base.groups
    assert "ACCl" in ext.groups and ext.variant == "GC-PC-SAFT-Cl"

    g_cb = gc_pcsaft_groups("Clc1ccccc1", table=ext)
    assert g_cb == {"ACCl": 1, "CH_arom": 5}
    p_cb = gc_pcsaft_parameters(g_cb, table=ext)
    assert p_cb.m > 0.0 and p_cb.sigma > 0.0 and p_cb.epsilon_k > 0.0
    kij = gc_pcsaft_kij("Clc1ccccc1", "O", table=ext)
    assert math.isfinite(kij) and kij != 0.0

    cb = gc_pcsaft_component("Clc1ccccc1", name="Chlorobenzene-ext", table=ext)
    w = gc_pcsaft_component("O", name="Water-ext", table=ext)
    eos_ext = pcsaft_model(prefer_gc=True, use_gc_kij=True, gc_table=ext)
    mix = Mixture([cb, w], temperature=300.0, pressure=1e5, mole_fraction=[0.2, 0.8])
    th = ThermoModel(eos=eos_ext, phase="liquid")
    r = eos_ext(mix, th)
    assert np.all(np.isfinite(r.fugacity)) and math.isfinite(r.HR)
    e_gr = abs(r.GR - R * 300.0 * float(np.array([0.2, 0.8]) @ np.log(r.fugacity))) / max(abs(r.GR), 1.0)
    assert e_gr < 1e-12


def test_esper2023_environmental_organics_covered():
    for name in ("Phenol", "Aniline", "Chlorobenzene", "1,2-Dichlorobenzene", "Nitrobenzene", "Naphthalene", "Benzoic acid"):
        c = Component.from_database(name)
        assert c.pcsaft is not None, f"{name} missing from expanded pcsaft.json"
        T = max(0.70 * c.Tc, c.psat_T_range[0] + 10.0)
        if T < min(0.90 * c.Tc, c.psat_T_range[1]):
            p_ref = c.vapor_pressure(T)
            p_eos = eos_vapor_pressure(c, T, ThermoModel(eos=pcsafteos))
            assert abs(p_eos / p_ref - 1.0) < 0.30, f"{name}: {p_eos} vs {p_ref}"
