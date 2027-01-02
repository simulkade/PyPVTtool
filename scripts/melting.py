"""Melting temperature and enthalpy of fusion for the database, with their sources.

Used by ``repair_puredata.py`` (builtin rows) and ``add_chemicals.py`` (the others); it needs `chemicals`.

``chemicals.Tm`` takes the first source that has the compound.  That is often a collection of
unchecked values, or Joback's estimate, and not the CRC Handbook.  Against the triple points measured by
calorimetry, the CRC values have a median deviation of 0.03 K, and 2 of 152 are off by more than
5 K; of each other source 7 to 12 are.  The order here is:

    Tm     : MEASURED -> CRC -> triple point (Staveley, HEOS, NIST WebBook) -> median of the other sources
    dH_fus : MEASURED -> CRC -> Joback (estimate; median error 24 %, one in five over 50 %)

Joback's melting temperatures (median error 20 K) are not used: the compound then has none.
"""

from __future__ import annotations

import math
import statistics

import chemicals as C

#: Tm [K] and dH_fus [J/mol] by adiabatic calorimetry, as listed by the NIST WebBook, where `chemicals` has only
#: poor values.
MEASURED = {
    "513-53-1": (133.02, 6477.0),    # 2-butanethiol: McCullough et al. 1958
    "1569-69-3": (189.63, 10000.0),  # cyclohexanethiol: Messerly et al. 1967
    "557-17-5": (133.97, 7670.0),    # methyl propyl ether: Andon and Martin 1975
    "598-53-8": (127.93, 5850.0),    # methyl isopropyl ether: Andon and Martin 1975, the stable crystal
    "504-60-9": (185.71, 7143.8),    # trans-1,3-pentadiene (as 2004-70-8): Messerly et al. 1970
}
#: No melting temperature: helium is not solid at 1 atm; terephthalic acid sublimes, and the
#: sources give "over 573 K" and the sublimation temperature, 675 K.
NO_MELTING_POINT = {"7440-59-7", "100-21-0"}
#: Solids that reach 1 atm below their melting point, so that Tm > Tb is right
SUBLIMES = {
    "124-38-9",   # carbon dioxide
    "74-86-2",    # acetylene
    "2551-62-4",  # sulfur hexafluoride
    "355-68-0",   # perfluorocyclohexane
    "67-72-1",    # hexachloroethane
    "7783-61-1",  # tetrafluorosilane
}
#: A value from one source only is not used if it is further than this [K] from Joback's estimate. CAS Common
#: Chemistry has some that are impossible (2-heptanol: 353.65 K), perhaps those of a derivative.
SINGLE_SOURCE_TOLERANCE = 100.0


def melting_temperature(cas: str) -> tuple[float | None, str]:
    """Tm [K] and its source, or ``(None, "")``."""
    if cas in NO_MELTING_POINT:
        return None, ""
    if cas in MEASURED:
        return MEASURED[cas][0], "NIST"
    Tb = C.Tb(cas)

    def possible(T):
        return T is not None and math.isfinite(T) and T > 0.0 and (cas in SUBLIMES or Tb is None or T < Tb)

    tm = {m: float(v) for m in C.Tm_methods(cas) if possible(v := C.Tm(cas, method=m))}
    tt = {m: float(v) for m in C.Tt_methods(cas) if possible(v := C.Tt(cas, method=m))}
    for m in ("CRC_INORG", "CRC_ORG"):
        if m in tm:
            return tm[m], "CRC"
    for m in ("STAVELEY", "HEOS", "WEBBOOK"):
        if m in tt:
            return tt[m], f"{m}(triple)"
    joback = tm.pop("JOBACK", None)
    if not tm:
        return None, ""
    if len(tm) == 1:
        (source, value), = tm.items()
        if joback is not None and abs(value - joback) > SINGLE_SOURCE_TOLERANCE:
            return None, ""
        return value, source
    return statistics.median(tm.values()), "median"


def enthalpy_of_fusion(cas: str) -> tuple[float | None, str]:
    """dH_fus [J/mol] and its source, or ``(None, "")``."""
    if cas in MEASURED:
        return MEASURED[cas][1], "NIST"
    for method, source in (("CRC", "CRC"), ("JOBACK", "Joback(est)")):
        if method in C.Hfus_methods(cas):
            value = C.Hfus(cas, method=method)
            if value is not None and math.isfinite(value) and 0.0 < value < 5e5:
                return float(value), source
    return None, ""


def melting_data(cas: str) -> tuple[float | None, float | None, str]:
    """Tm, dH_fus and their entries for the `thermal_source` column."""
    Tm, tm_source = melting_temperature(cas)
    dH, dh_source = enthalpy_of_fusion(cas)
    sources = [f"{k}:{s}" for k, s in (("Tm", tm_source), ("Hfus", dh_source)) if s]
    return Tm, dH, " ".join(sources)
