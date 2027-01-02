"""Shared pytest fixtures."""

import numpy as np
import pytest

from pvttool import (
    Component,
    FlashOptions,
    Mixture,
    ThermoModel,
)


@pytest.fixture
def methane_comp():
    return Component.from_database("Methane")


@pytest.fixture
def methane_mix():
    comps = Component.from_database_array(["Methane"])
    mix = Mixture(comps, temperature=300.0, pressure=1e6, mole_fraction=[1.0])
    return mix


@pytest.fixture
def ch4_c10_comps():
    return Component.from_database_array(["Methane", "n-Decane"])


@pytest.fixture
def ch4_c10_mix(ch4_c10_comps):
    return Mixture(ch4_c10_comps, temperature=300.0, pressure=5e6, mole_fraction=[0.5, 0.5])


@pytest.fixture
def methanol_water_comps():
    return Component.from_database_array(["Methanol", "Water"])


@pytest.fixture
def methanol_water_mix(methanol_water_comps):
    """Equimolar methanol-water at 322.91 K with kij = -0.07."""
    mix = Mixture(methanol_water_comps, temperature=322.91, pressure=26131.0)
    mix.bip.eos_cons = np.array([[0.0, -0.07], [-0.07, 0.0]])
    return mix


@pytest.fixture
def default_thermo():
    return ThermoModel()


@pytest.fixture
def default_options():
    return FlashOptions()
