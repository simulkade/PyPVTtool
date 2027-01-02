"""Binary interaction parameter container."""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pvttool._constants import R


@functools.lru_cache(maxsize=1)
def _database() -> dict:
    with open(Path(__file__).parent.parent / "data" / "interactions.json", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class BIP:
    """Binary interaction parameter matrices for an n-component mixture.

    All matrices are initialised to zeros.  Users set individual entries
    before calling flash or EOS routines.

    Parameters
    ----------
    n : int
        Number of components.

    Attributes
    ----------
    eos_cons : np.ndarray, shape (n, n)
        Constant part of EOS binary interaction parameter kij.
    eos_tdep : np.ndarray, shape (n, n)
        Temperature-dependent part of kij (kij = eos_cons + eos_tdep * T).
    nrtl_cons : np.ndarray, shape (n, n)
        NRTL constant interaction parameter A [J/mol].
    nrtl_tdep : np.ndarray, shape (n, n)
        NRTL linear T-coefficient B [J/(mol*K)].
    nrtl_tdep2 : np.ndarray, shape (n, n)
        NRTL quadratic T-coefficient C [J/(mol*K^2)].
    nrtl_tdepm1 : np.ndarray, shape (n, n)
        NRTL reciprocal T-coefficient D [J*K/mol].
    nrtl_tdeplog : np.ndarray, shape (n, n)
        NRTL log-T coefficient E [J/mol].
    nrtl_alfa : np.ndarray, shape (n, n)
        NRTL non-randomness parameter alpha [-].
    wilson_cons : np.ndarray, shape (n, n)
        Constant part of the Wilson parameter Lambda_ij [-] (not an energy).
    wilson_tdep : np.ndarray, shape (n, n)
        Temperature-dependent part of Lambda_ij [1/K]
        (Lambda_ij = wilson_cons + wilson_tdep * T; Lambda_ii is taken as 1).
    uniquac_cons : np.ndarray, shape (n, n)
        UNIQUAC constant interaction parameter [J/mol].
    uniquac_tdep : np.ndarray, shape (n, n)
        UNIQUAC temperature-dependent parameter.
    uniquac_r : np.ndarray, shape (n,)
        UNIQUAC volume (r) parameters per component.
    uniquac_q : np.ndarray, shape (n,)
        UNIQUAC surface (q) parameters per component.
    """

    n: int
    eos_cons: np.ndarray = field(init=False)
    eos_tdep: np.ndarray = field(init=False)
    nrtl_cons: np.ndarray = field(init=False)
    nrtl_tdep: np.ndarray = field(init=False)
    nrtl_tdep2: np.ndarray = field(init=False)
    nrtl_tdepm1: np.ndarray = field(init=False)
    nrtl_tdeplog: np.ndarray = field(init=False)
    nrtl_alfa: np.ndarray = field(init=False)
    wilson_cons: np.ndarray = field(init=False)
    wilson_tdep: np.ndarray = field(init=False)
    uniquac_cons: np.ndarray = field(init=False)
    uniquac_tdep: np.ndarray = field(init=False)
    uniquac_r: np.ndarray = field(init=False)
    uniquac_q: np.ndarray = field(init=False)

    def __post_init__(self):
        n = self.n
        self.eos_cons = np.zeros((n, n))
        self.eos_tdep = np.zeros((n, n))
        self.nrtl_cons = np.zeros((n, n))
        self.nrtl_tdep = np.zeros((n, n))
        self.nrtl_tdep2 = np.zeros((n, n))
        self.nrtl_tdepm1 = np.zeros((n, n))
        self.nrtl_tdeplog = np.zeros((n, n))
        self.nrtl_alfa = np.zeros((n, n))
        self.wilson_cons = np.zeros((n, n))
        self.wilson_tdep = np.zeros((n, n))
        self.uniquac_cons = np.zeros((n, n))
        self.uniquac_tdep = np.zeros((n, n))
        self.uniquac_r = np.zeros(n)
        self.uniquac_q = np.zeros(n)

    @classmethod
    def from_database(cls, components: list, model: str, missing: str = "raise") -> "BIP":
        """Fitted interaction parameters for ``components``, from ChemSep's tables (most of them fits of the
        DECHEMA Chemistry Data Series), found by CAS number.

        The fits are of vapour-liquid equilibria: NRTL's and UNIQUAC's at 1 atm.  Do not expect them
        to give liquid-liquid equilibria or to hold at other temperatures.  The kij of hydrogen and helium are
        erratic (toluene: -0.51); for mixtures with them, compare :func:`~pvttool.ppr78eos`.

        Parameters
        ----------
        components : list[Component]
        model : str
            ``"PR"`` (kij of Peng and Robinson's equation, 178 pairs), ``"NRTL"`` (321) or ``"UNIQUAC"``
            (255).  UNIQUAC's r and q are ``Component.uniquac_r`` and ``uniquac_q``.
        missing : str
            What to do with a pair that the table lacks: ``"raise"``, or ``"zero"`` to leave its parameters
            zero, which is an ideal pair (for UNIQUAC one without a residual part).

        Returns
        -------
        BIP

        Raises
        ------
        KeyError
            If the model is not one of the three.
        ValueError
            If pairs are missing; the message lists them.
        """
        if model not in ("PR", "NRTL", "UNIQUAC"):
            raise KeyError(f"no interaction parameters for {model!r}; the models are PR, NRTL and UNIQUAC")
        if missing not in ("raise", "zero"):
            raise ValueError(f"missing must be 'raise' or 'zero', not {missing!r}")
        bip, lacking = _bip(model, components, _database()[model])
        if lacking and missing == "raise":
            raise ValueError(f"no {model} parameters for {', '.join(lacking)}; missing='zero' leaves them zero")
        return bip


def _bip(model: str, components: list, table: dict) -> tuple[BIP, list[str]]:
    """The :class:`BIP` that ``table`` gives for ``components``, and the pairs it lacks."""
    bip, lacking = BIP(len(components)), []
    for i, a in enumerate(components):
        for j, b in enumerate(components[:i]):
            row, k, m = table.get(f"{a.cas} {b.cas}"), i, j
            if row is None:
                row, k, m = table.get(f"{b.cas} {a.cas}"), j, i
            if row is None:
                lacking.append(f"{b.name}/{a.name}")
            elif model == "PR":
                bip.eos_cons[k, m] = bip.eos_cons[m, k] = row
            elif model == "NRTL":
                bip.nrtl_cons[k, m], bip.nrtl_cons[m, k] = R * row[0], R * row[1]
                bip.nrtl_alfa[k, m] = bip.nrtl_alfa[m, k] = row[2]
            else:
                bip.uniquac_cons[k, m], bip.uniquac_cons[m, k] = -R * row[0], -R * row[1]
    return bip, lacking
