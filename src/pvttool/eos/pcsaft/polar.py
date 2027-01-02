"""Polar (dipole, quadrupole, dipole–quadrupole) contributions for PC(P)-SAFT."""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from .parameters import C_POL, PCSAFTParameters, _PI, _PI_SQ_43

# Dipole (Gross & Vrabec 2006)
_AD = (
    (0.30435038064, 0.95346405973, -1.16100802773),
    (-0.13585877707, -1.83963831920, 4.52586067320),
    (1.44933285154, 2.01311801180, 0.97512223853),
    (0.35569769252, -7.37249576667, -12.2810377713),
    (-2.06533084541, 8.23741345333, 5.93975747420),
)
_BD = (
    (0.21879385627, -0.58731641193, 3.48695755800),
    (-1.18964307357, 1.24891317047, -14.9159739347),
    (1.16268885692, -0.50852797392, 15.3720218600),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)
_CD = (
    (-0.06467735252, -0.95208758351, -0.62609792333),
    (0.19758818347, 2.99242575222, 1.29246858189),
    (-0.80875619458, -2.38026356489, 1.65427830900),
    (0.69028490492, -0.27012609786, -3.43967436378),
)

# Quadrupole (Gross 2005)
_AQ = (
    (1.237830788, 1.285410878, 1.794295401),
    (2.435503144, -11.46561451, 0.769510293),
    (1.633090469, 22.08689285, 7.264792255),
    (-1.611815241, 7.46913832, 94.48669892),
    (6.977118504, -17.19777208, -77.1484579),
)
_BQ = (
    (0.454271755, -0.813734006, 6.868267516),
    (-4.501626435, 10.06402986, -5.173223765),
    (3.585886783, -10.87663092, -17.2402066),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)
_CQ = (
    (-0.500043713, 2.000209381, 3.135827145),
    (6.531869153, -6.78386584, 7.247588801),
    (-16.01477983, 20.38324603, 3.075947834),
    (14.42597018, -10.89598394, 0.0),
)

# Dipole-Quadrupole (Vrabec & Gross 2008)
_ALPHA_DQ = 1.1937350
_ADQ = (
    (0.697094963, -0.673459279, 0.670340770),
    (-0.633554144, -1.425899106, -4.338471826),
    (2.945509028, 4.19441392, 7.234168360),
    (-1.467027314, 1.0266216, 0.0),
)
_BDQ = (
    (-0.484038322, 0.67651011, -1.167560146),
    (1.970405465, -3.013867512, 2.13488432),
    (-2.118572671, 0.46742656, 0.0),
    (0.0, 0.0, 0.0),
)
_CDQ = (
    (0.795009692, -2.099579397),
    (3.386863396, -5.941376392),
    (0.475106328, -0.178820384),
)


class _Polar:
    """One polar contribution, ``p2^2 / (p2 - p3)`` with

    ``p2 = (rho / T)^2 sum_ab x_a x_b sum_k (a2 + b2 / T)_abk eta^k`` and
    ``p3 = (rho / T)^3 sum_abc x_a x_b x_c sum_k c3_abck eta^k``,

    with coefficients that are symmetric in the components ``idx``.
    """

    __slots__ = ("idx", "a2", "b2", "c3")

    def __init__(self, idx, w2, w3, m, eps, a_tab, b_tab, c_tab):
        m = np.minimum(m[idx], 2.0)
        mij = np.sqrt(np.outer(m, m))
        mijk = np.cbrt(m[:, None, None] * m[:, None] * m)
        w2 = 0.5 * (w2 + w2.T)
        w3 = sum(w3.transpose(p) for p in itertools.permutations(range(3))) / 6.0

        def basis(mm):
            f = (mm - 1.0) / mm
            return np.stack([np.ones_like(mm), f, f * (mm - 2.0) / mm], axis=-1)

        n, c = len(idx), np.array(c_tab)
        self.idx = idx
        self.a2 = w2[..., None] * (basis(mij) @ np.array(a_tab).T)
        self.b2 = (w2 * eps[np.ix_(idx, idx)])[..., None] * (basis(mij) @ np.array(b_tab).T)
        self.c3 = (w3[..., None] * (basis(mijk)[..., :c.shape[1]] @ c.T)).reshape(n, n * n, len(c))


def build_polar_terms(
    params_list: Sequence[PCSAFTParameters],
    m: np.ndarray,
    sigma: np.ndarray,
    sigma_ij: np.ndarray,
    e_k_ij: np.ndarray,
    dq_variant: str,
) -> list[_Polar]:
    """Build dipole, quadrupole, and dipole–quadrupole polar term objects for a mixture."""
    mu2 = np.array([p.mu for p in params_list]) ** 2 / m * C_POL
    q2 = np.array([p.q for p in params_list]) ** 2 / m * C_POL
    dip, quad = np.flatnonzero(mu2), np.flatnonzero(q2)

    def triple(idx):
        s = sigma_ij[np.ix_(idx, idx)]
        return s[:, :, None] * s[:, None, :] * s[None, :, :]

    out: list[_Polar] = []
    if len(dip):
        u, s = mu2[dip], sigma_ij[np.ix_(dip, dip)]
        out.append(_Polar(dip, -_PI * np.outer(u, u) / s**3,
                          -_PI_SQ_43 * np.einsum("a,b,c->abc", u, u, u) / triple(dip),
                          m, e_k_ij, _AD, _BD, _CD))
    if len(quad):
        q, s = q2[quad], sigma_ij[np.ix_(quad, quad)]
        out.append(_Polar(quad, -0.5625 * _PI * np.outer(q, q) / s**7,
                          0.5625 * _PI**2 * np.einsum("a,b,c->abc", q, q, q) / triple(quad)**3,
                          m, e_k_ij, _AQ, _BQ, _CQ))
    if len(dip) and len(quad):
        idx = np.union1d(dip, quad)
        u, q, s = mu2[idx], q2[idx], sigma_ij[np.ix_(idx, idx)]
        us, qs = u * sigma[idx], q / sigma[idx]
        w2 = np.outer(u, q) if dq_variant == "DQ35" else np.outer(us, qs)
        w3 = np.einsum("a,b,c->abc", us, qs, us + _ALPHA_DQ * qs)
        out.append(_Polar(idx, -2.25 * _PI * w2 / s**5, _PI**2 * w3 / triple(idx)**2,
                          m, e_k_ij, _ADQ, _BDQ, _CDQ))
    return out
