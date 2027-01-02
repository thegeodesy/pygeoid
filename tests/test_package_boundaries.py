"""Import rules for the five scientific packages and their installed code."""

import ast
import subprocess
import sys
from importlib.util import find_spec, resolve_name
from pathlib import Path

import pygeoid

PACKAGES = {"models", "reductions", "bvp", "estimation", "io"}


def test_supported_package_roots():
    root = Path(pygeoid.__file__).parent
    packages = {p.parent.name for p in root.glob("*/__init__.py")}
    assert packages == PACKAGES
    assert not {p.stem for p in root.glob("*.py") if not p.name.startswith("_")}
    assert find_spec("pygeoid.geometry") is None
    assert find_spec("pygeoid.fields") is None
    for name in ("earth", "conventions"):
        assert find_spec(f"pygeoid.{name}") is None
    for module in ("_sites", "core", "operators", "potential", "integrals"):
        assert find_spec(f"pygeoid.models.{module}") is None
    assert not list((root / "numerics").glob("*.py"))
    for name in ("observations", "reference", "uncertainty"):
        assert find_spec(f"pygeoid.{name}") is None


def imports(path, relative):
    package = ".".join(("pygeoid", *relative.parent.parts))
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), package)
            yield from (parent + "." + alias.name for alias in node.names)


def test_scientific_package_direction():
    root = Path(pygeoid.__file__).parent
    for owner in PACKAGES:
        for path in (root / owner).rglob("*.py"):
            relative = path.relative_to(root)
            for name in imports(path, relative):
                project, _, member = name.partition(".")
                package = member.split(".")[0]
                assert project not in {
                    "astropy",
                    "pandas",
                    "joblib",
                    "pyshtools",
                    "pyproj",
                    "gmeterpy",
                }, (relative, name)
                if project == "pygeoid":
                    # Permit only the file operations owned by each model.
                    if relative == Path("models/_model.py") and name in {
                        "pygeoid._model_files._from_file",
                        "pygeoid._model_files._to_file",
                    }:
                        continue
                    if (
                        relative == Path("models/_temporal_model.py")
                        and name == "pygeoid._model_files._to_temporal_file"
                    ):
                        continue
                    assert package in {owner, "models", "u", "__version__"}, (
                        relative,
                        name,
                    )


def test_models_import_in_fresh_interpreter(tmp_path):
    code = """
import sys
from importlib.util import find_spec
import pygeoid.models
import thegeodesy.fields
assert find_spec("pygeoid.fields") is None
assert not hasattr(pygeoid, "fields")
assert find_spec("pygeoid.geometry") is None
assert not hasattr(pygeoid, "geometry")
assert pygeoid.models.GravityModel.__module__.startswith("pygeoid.models.")
assert callable(pygeoid.models.TemporalGravityModel.to_file)
assert thegeodesy.fields.FieldSites
assert pygeoid.u is thegeodesy.u
assert not {"FieldSites","FieldEvaluation","evaluate_monopole"}.intersection(
    vars(pygeoid.models)
)
assert {'gmeterpy', 'pandas', 'joblib', 'pyshtools', 'astropy'}.isdisjoint(
    sys.modules
)
assert {
    'pygeoid._model_files', 'pygeoid.io', 'pygeoid.estimation',
    'pygeoid.bvp', 'pygeoid.reductions'
}.isdisjoint(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)


def test_bvp_import_in_fresh_interpreter(tmp_path):
    code = """
import sys
import pygeoid.bvp
assert {'gmeterpy', 'pandas', 'joblib', 'pyshtools', 'astropy'}.isdisjoint(
    sys.modules
)
assert {'pygeoid.io', 'pygeoid.estimation', 'pygeoid.reductions'}.isdisjoint(
    sys.modules
)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)
