"""The public names, the README's code and the examples."""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import pvttool

ROOT = Path(__file__).parent.parent
README = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)


@pytest.mark.parametrize(
    "module",
    ["pvttool", "pvttool.activity", "pvttool.eos", "pvttool.flash", "pvttool.classes",
     "pvttool.volume", "pvttool.groups"],
)
def test_all_names_exist_once(module):
    m = importlib.import_module(module)
    assert len(set(m.__all__)) == len(m.__all__)
    for name in m.__all__:
        assert hasattr(m, name), name
        if hasattr(pvttool, name):
            assert getattr(pvttool, name) is getattr(m, name)


def test_core_and_activity_exports():
    for name in ("EOSResult", "VLEResult", "LLEResult", "SaturationResult",
                 "binary_solubility", "BinarySolubility"):
        assert name in pvttool.__all__
    for name in ("extend_parameters", "Subgroup", "UnifacParameters",
                 "UnifacError", "UnknownSubgroup", "MissingInteraction"):
        assert name in pvttool.activity.__all__


@pytest.mark.slow
@pytest.mark.parametrize("i", range(len(README)))
def test_readme_code_runs(i):
    if "pvttool.groups" in README[i]:
        pytest.importorskip("ugropy")
    exec(compile(README[i], f"README.md, block {i}", "exec"), {})


@pytest.mark.slow
@pytest.mark.parametrize("script", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.stem)
def test_example_runs(script, tmp_path):
    done = subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
                          timeout=60)
    assert done.returncode == 0, done.stderr


def test_import_needs_numpy_and_scipy_only():
    code = ("import sys; import pvttool, pvttool.groups; "
            "print([m for m in ('matplotlib', 'ugropy', 'chemicals', 'thermo') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


def test_version_matches_pyproject():
    import tomllib

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pvttool.__version__ == pyproject["project"]["version"]
    assert "__version__" in pvttool.__all__


@pytest.mark.parametrize("script", sorted((ROOT / "scripts").glob("*.py")), ids=lambda p: p.stem)
def test_script_imports(script, monkeypatch):
    """The build scripts use pvttool's modules, which may move."""
    monkeypatch.syspath_prepend(str(script.parent))
    try:
        importlib.import_module(script.stem)
    except ModuleNotFoundError as e:
        if e.name.split(".")[0] in ("chemicals", "thermo"):
            pytest.skip(f"needs {e.name}")
        raise
