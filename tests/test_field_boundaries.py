"""Import rules for the five scientific packages and their installed code."""

import ast
import subprocess
import sys
from importlib.util import find_spec, resolve_name
from pathlib import Path

import pygeoid

PACKAGES = {"fields", "reductions", "bvp", "estimation", "io"}
# Pre-existing implementations still using the legacy coordinate system.
LEGACY = {
    "fields/integrals.py",
}


def test_supported_package_roots():
    root = Path(pygeoid.__file__).parent
    remaining = {"conventions", "earth", "geometry"}
    packages = {p.parent.name for p in root.glob("*/__init__.py")}
    assert (
        {"fields", "io", "estimation", "reductions"} <= packages <= PACKAGES | remaining
    )
    assert not {p.stem for p in root.glob("*.py") if not p.name.startswith("_")}
    assert find_spec("pygeoid.fields._sites") is None
    assert find_spec("pygeoid.earth.tides.permanent") is None
    for module in ("core", "operators", "potential"):
        assert find_spec(f"pygeoid.fields.{module}") is None
    for module in ("centrifugal", "normal", "ggm", "spherical_harmonics"):
        assert find_spec(f"pygeoid.earth.gravity.{module}") is None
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
                assert project != "gmeterpy", (relative, name)
                if project == "pygeoid" and package in PACKAGES:
                    assert package in {owner, "fields"}, (relative, name)
                if relative.as_posix() in LEGACY:
                    continue
                assert project not in {
                    "astropy",
                    "pandas",
                    "joblib",
                    "pyshtools",
                    "gmeterpy",
                }, (relative, name)
                if project == "pygeoid":
                    assert package in {owner, "fields", "u", "__version__"}, (
                        relative,
                        name,
                    )


def test_fields_import_in_fresh_interpreter(tmp_path):
    code = """
import sys
import pygeoid.fields
import thegeodesy
assert pygeoid.u is thegeodesy.u
assert not {"FieldSites","FieldEvaluation","evaluate_monopole"}.intersection(vars(pygeoid.fields))
assert not {'gmeterpy','pandas','joblib','pyshtools','astropy'}.intersection(sys.modules)
assert not {'pygeoid.io','pygeoid.estimation','pygeoid.bvp','pygeoid.reductions'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)
