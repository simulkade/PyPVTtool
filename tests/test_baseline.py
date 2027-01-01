"""The values qsproves and PyUSEtoxGraph take from pvttool change only on purpose.

If a test here fails because of an intended change, regenerate the file with
``python tests/make_baseline.py`` and record the change.
"""

import json

import pytest

from tests.make_baseline import PATH, compute

BASE = json.loads(PATH.read_text())


@pytest.fixture(scope="module")
def now():
    return compute(BASE["inputs"])


@pytest.mark.parametrize("quantity", BASE["values"])
def test_value_is_unchanged(now, quantity):
    for name, old, new in zip(BASE["inputs"], BASE["values"][quantity], now[quantity], strict=True):
        if old is None or new is None:
            assert old is new, f"{name}: {old} -> {new}"
        else:
            assert new == pytest.approx(old, rel=1e-6, abs=1e-8), name
