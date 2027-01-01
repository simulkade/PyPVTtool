"""Second-order scalar Taylor jets for exact temperature derivatives.

A :class:`Jet2` carries ``(v, d1, d2) = (f(T), f'(T), f''(T))`` for a float or NumPy array.
The module is internal and depends only on NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


def _is_zero_scalar(x: Any) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and x == 0.0


def _mm(a: Any, b: Any) -> Any:
    if _is_zero_scalar(a) or _is_zero_scalar(b):
        return 0.0
    return a @ b


def _outer(a: Any, b: Any) -> Any:
    if _is_zero_scalar(a) or _is_zero_scalar(b):
        return 0.0
    return np.outer(a, b)


@dataclass(frozen=True, slots=True)
class Jet2:
    """Value and first two derivatives with respect to a single scalar variable."""

    __array_ufunc__ = None

    v: Any
    d1: Any = 0.0
    d2: Any = 0.0

    @property
    def T(self) -> "Jet2":
        return Jet2(
            self.v.T if isinstance(self.v, np.ndarray) else self.v,
            self.d1.T if isinstance(self.d1, np.ndarray) else self.d1,
            self.d2.T if isinstance(self.d2, np.ndarray) else self.d2,
        )

    def as_float(self) -> "Jet2":
        return Jet2(float(self.v), float(self.d1), float(self.d2))

    def __neg__(self) -> "Jet2":
        return Jet2(-self.v, -self.d1, -self.d2)

    def __add__(self, other: Any) -> "Jet2":
        if isinstance(other, Jet2):
            return Jet2(self.v + other.v, self.d1 + other.d1, self.d2 + other.d2)
        return Jet2(self.v + other, self.d1, self.d2)

    def __radd__(self, other: Any) -> "Jet2":
        return Jet2(other + self.v, self.d1, self.d2)

    def __sub__(self, other: Any) -> "Jet2":
        if isinstance(other, Jet2):
            return Jet2(self.v - other.v, self.d1 - other.d1, self.d2 - other.d2)
        return Jet2(self.v - other, self.d1, self.d2)

    def __rsub__(self, other: Any) -> "Jet2":
        return Jet2(other - self.v, -self.d1, -self.d2)

    def __mul__(self, other: Any) -> "Jet2":
        if isinstance(other, Jet2):
            return Jet2(
                self.v * other.v,
                self.d1 * other.v + self.v * other.d1,
                self.d2 * other.v + 2.0 * self.d1 * other.d1 + self.v * other.d2,
            )
        return Jet2(self.v * other, self.d1 * other, self.d2 * other)

    def __rmul__(self, other: Any) -> "Jet2":
        return Jet2(other * self.v, other * self.d1, other * self.d2)

    def __truediv__(self, other: Any) -> "Jet2":
        if isinstance(other, Jet2):
            q0 = self.v / other.v
            q1 = (self.d1 - q0 * other.d1) / other.v
            q2 = (self.d2 - 2.0 * q1 * other.d1 - q0 * other.d2) / other.v
            return Jet2(q0, q1, q2)
        return Jet2(self.v / other, self.d1 / other, self.d2 / other)

    def __rtruediv__(self, other: Any) -> "Jet2":
        return Jet2(other, 0.0, 0.0) / self

    def __matmul__(self, other: Any) -> "Jet2":
        if isinstance(other, Jet2):
            return Jet2(
                _mm(self.v, other.v),
                _mm(self.d1, other.v) + _mm(self.v, other.d1),
                _mm(self.d2, other.v) + 2.0 * _mm(self.d1, other.d1) + _mm(self.v, other.d2),
            )
        return Jet2(_mm(self.v, other), _mm(self.d1, other), _mm(self.d2, other))

    def __rmatmul__(self, other: Any) -> "Jet2":
        return Jet2(_mm(other, self.v), _mm(other, self.d1), _mm(other, self.d2))


def jet_exp(u: Jet2) -> Jet2:
    """Exact ``exp(u)`` for a :class:`Jet2`."""
    e0 = np.exp(u.v)
    return Jet2(e0, e0 * u.d1, e0 * (u.d2 + u.d1 * u.d1))


def jet_log(u: Jet2) -> Jet2:
    """Exact ``log(u)`` for a :class:`Jet2`."""
    l0 = np.log(u.v)
    l1 = u.d1 / u.v
    return Jet2(l0, l1, u.d2 / u.v - l1 * l1)


def jet_sqrt(u: Jet2) -> Jet2:
    """Exact ``sqrt(u)`` for a :class:`Jet2`."""
    s0 = np.sqrt(u.v)
    s1 = u.d1 / (2.0 * s0)
    return Jet2(s0, s1, (u.d2 - 2.0 * s1 * s1) / (2.0 * s0))


def jet_outer(u: Jet2, w: Jet2) -> Jet2:
    """Exact outer product ``np.outer(u, w)`` for two :class:`Jet2` objects."""
    return Jet2(
        _outer(u.v, w.v),
        _outer(u.d1, w.v) + _outer(u.v, w.d1),
        _outer(u.d2, w.v) + 2.0 * _outer(u.d1, w.d1) + _outer(u.v, w.d2),
    )


def fd_jet(fn: Callable[[float], Any], T: float, h: float | None = None) -> Jet2:
    """Central-difference fallback returning a :class:`Jet2` for a custom callable ``fn(T)``."""
    step = min(1e-2, 1e-3 * T) if h is None else float(h)
    f0 = fn(T)
    fp = fn(T + step)
    fm = fn(T - step)
    return Jet2(f0, (fp - fm) / (2.0 * step), (fp - 2.0 * f0 + fm) / (step * step))
