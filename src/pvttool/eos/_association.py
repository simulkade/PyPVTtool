"""Wertheim's association term: what CPA and PC-SAFT share."""

from __future__ import annotations

import functools
import math
import re

#: Association schemes of Huang and Radosz (1990): the sites of a molecule, each with its number.
#: "P" is a proton donor, "N" an acceptor (a lone pair), and "A" bonds with every site.
SCHEMES: dict[str, tuple[tuple[str, int], ...]] = {
    "1A": (("A", 1),),
    "2B": (("P", 1), ("N", 1)),
    "3B": (("P", 1), ("N", 2)),
    "4C": (("P", 2), ("N", 2)),
    "1N": (("N", 1),),
    "2N": (("N", 2),),
    "1P": (("P", 1),),
}

BONDING_PAIRS = frozenset({("P", "N"), ("N", "P"), ("A", "A"), ("A", "P"), ("P", "A"), ("A", "N"), ("N", "A")})


def lookup_cross_assoc(cross_assoc: dict | None, i: int, j: int, components: list) -> tuple[float | None, float] | None:
    """The user's cross-association parameters of a pair, by index, CAS number or name in either order."""
    if not cross_assoc:
        return None
    ci, cj = components[i], components[j]
    for ki in (i, ci.cas, ci.name):
        for kj in (j, cj.cas, cj.name):
            if ki == "" or kj == "":
                continue
            for key in ((ki, kj), (kj, ki)):
                if key in cross_assoc:
                    return cross_assoc[key]
    return None


_SMILES_TOKEN = re.compile(r"\[[^]]*\]|Br|Cl|[A-Za-z*]|%\d\d|\d|[-=#$:/\\()~.]")
_ORDER = {"-": 1, "/": 1, "\\": 1, ":": 1, "=": 2, "#": 3, "$": 4}


@functools.lru_cache(maxsize=1024)
def has_donor(smiles: str) -> bool:
    """Whether a molecule has an O-H or N-H group, and so can donate a hydrogen bond.

    Reads the SMILES string itself: an O or N outside brackets has as many hydrogens as its valence of
    2 or 3 leaves free.
    """
    atoms: list[list] = []                      # [hydrogens that fit, or 0 for other elements]
    stack, rings, last, order = [], {}, None, 1

    def bond(i, n):
        atoms[i][0] -= n

    for token in _SMILES_TOKEN.findall(smiles):
        if token in _ORDER:
            order = _ORDER[token]
        elif token == "(":
            stack.append(last)
        elif token == ")":
            last = stack.pop()
        elif token == ".":
            last = None
        elif token[-1].isdigit():
            if token in rings:
                other, n = rings.pop(token)
                bond(last, max(order, n))
                bond(other, max(order, n))
            else:
                rings[token] = last, order
            order = 1
        elif re.fullmatch(r"\[\d*H\]", token):  # a hydrogen written as an atom
            order = 1
        else:
            if re.match(r"\[\d*(O|N|n)(@*)H", token):
                return True
            atoms.append([{"O": 2, "N": 3}.get(token, 0)])
            if last is not None:
                bond(last, order)
                bond(-1, order)
            last, order = len(atoms) - 1, 1
    return any(free > 0 for free, in atoms)


def solve_spd(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``A x = b`` for a symmetric positive definite matrix.

    The matrices have one row per kind of site, so few that NumPy's overhead would be most of the time.
    """
    n = len(b)
    if n == 1:
        return [b[0] / A[0][0]]
    A, x = [row[:] for row in A], b[:]
    for k in range(n):
        row, pivot = A[k], A[k][k]
        for i in range(k + 1, n):
            f = A[i][k] / pivot
            if f:
                ai = A[i]
                for j in range(k + 1, n):
                    ai[j] -= f * row[j]
                x[i] -= f * x[k]
    for k in range(n - 1, -1, -1):
        row, s = A[k], x[k]
        for j in range(k + 1, n):
            s -= row[j] * x[j]
        x[k] = s / row[k]
    return x


def solve_unbonded(w: list[float], K: list[list[float]], X: list[float] | None = None) -> list[float]:
    """The fractions ``X`` of sites that are not bonded: ``w_a (1 / X_a - 1) = sum_b K_ab X_b``.

    ``w`` are the concentrations of the sites and ``K`` is ``w_a w_b Delta_ab``.  Maximizes Michelsen's
    Q function by his modified Newton method (Ind. Eng. Chem. Res. 2006, 45, 8449), from ``X`` if given.
    The matrix of each step is diagonally dominant after scaling by ``X``, hence positive definite.
    """
    m = len(w)
    if m == 1:
        return [2.0 / (1.0 + math.sqrt(1.0 + 4.0 * K[0][0] / w[0]))]

    def product(X):
        return [sum([k * x for k, x in zip(row, X)]) for row in K]

    def q(X, KX):
        return sum([wa * (math.log(x) - x + 1.0) - 0.5 * x * kx for wa, x, kx in zip(w, X, KX)])

    if X is None:
        X = [1.0] * m
        for _ in range(2):
            X = [wa / (wa + kx) for wa, kx in zip(w, product(X))]
    KX, q0 = product(X), None
    for _ in range(60):
        g = [wa * (1.0 / x - 1.0) - kx for wa, x, kx in zip(w, X, KX)]
        if max([abs(ga * x / wa) for ga, x, wa in zip(g, X, w)]) < 1e-14:
            break
        H = [row[:] for row in K]
        for a in range(m):
            H[a][a] += (w[a] + KX[a]) / X[a]
        dX = solve_spd(H, g)
        if q0 is None:
            q0 = q(X, KX)
        alpha = min([1.0] + [-0.8 * x / dx for x, dx in zip(X, dX) if dx < 0.0])
        for _ in range(20):
            X_new = [x + alpha * dx for x, dx in zip(X, dX)]
            KX_new = product(X_new)
            q_new = q(X_new, KX_new)
            if q_new >= q0 - 1e-14 * (abs(q0) + 1.0):
                X, KX, q0 = X_new, KX_new, q_new
                break
            alpha *= 0.5
        else:
            X = [wa / (wa + kx) for wa, kx in zip(w, KX)]
            KX, q0 = product(X), None
    return X
