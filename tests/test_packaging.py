"""Packaging guards: imports and declared dependencies agree, and requirements.txt cannot drift again."""
from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

import pytest

import frame_extractor

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "frame_extractor"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

# Import names that differ from their distribution names.
DISTRIBUTIONS = {
    "cv2": "opencv-python-headless",
    "faster_whisper": "faster-whisper",
    "imageio_ffmpeg": "imageio-ffmpeg",
}
CONTRIBUTOR_EXTRAS = {"dev"}  # tooling that the package itself never imports


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(spec: str) -> str:
    return normalize(re.split(r"[\s;<>=!~\[(]", spec, maxsplit=1)[0])


def declared_dependencies() -> set[str]:
    project = PYPROJECT["project"]
    specs = list(project["dependencies"])
    for extra, extra_specs in project.get("optional-dependencies", {}).items():
        if extra not in CONTRIBUTOR_EXTRAS:
            specs += extra_specs
    return {requirement_name(spec) for spec in specs}


def imported_distributions() -> dict[str, set[str]]:
    """Third-party distribution -> package modules importing it (lazy imports inside functions included)."""
    found: dict[str, set[str]] = {}
    for source in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top not in sys.stdlib_module_names and top != "frame_extractor":
                    found.setdefault(normalize(DISTRIBUTIONS.get(top, top)), set()).add(source.name)
    return found


def test_every_third_party_import_is_declared():
    undeclared = {
        dist: sorted(files) for dist, files in imported_distributions().items()
        if dist not in declared_dependencies()
    }
    assert not undeclared, (
        f"imported but missing from pyproject.toml (dependencies or an extra): {undeclared}. "
        "If the import name differs from the PyPI name, add it to DISTRIBUTIONS in this test."
    )


def test_every_declared_dependency_is_imported():
    unused = declared_dependencies() - set(imported_distributions())
    assert not unused, f"declared in pyproject.toml but never imported by the package: {sorted(unused)}"


def test_requirements_txt_only_installs_the_project():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    effective = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert effective == ["-e ."], "requirements.txt must not list packages: declare them in pyproject.toml"


@pytest.mark.parametrize("script", sorted(PYPROJECT["project"]["scripts"]))
def test_console_scripts_point_to_callables(script):
    module, _, function = PYPROJECT["project"]["scripts"][script].partition(":")
    assert callable(getattr(importlib.import_module(module), function))


def test_public_api_is_importable():
    assert all(hasattr(frame_extractor, name) for name in frame_extractor.__all__)
    assert isinstance(frame_extractor.__version__, str) and frame_extractor.__version__
