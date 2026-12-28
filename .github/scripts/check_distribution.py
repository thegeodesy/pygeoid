"""Test a built distribution in an isolated environment outside the checkout."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def copy_example(repository, work, artifact, name):
    """Run the checkout example with wheels and verify its source archive copy."""
    relative = Path("examples") / name
    example = (repository / relative).read_bytes()
    if artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact, "r:gz") as archive:
            path = f"{artifact.name.removesuffix('.tar.gz')}/{relative.as_posix()}"
            member = archive.getmember(path)
            if not member.isfile() or member.size != len(example):
                raise ValueError("Missing or invalid Colorado example in sdist")
            with archive.extractfile(member) as stream:
                if stream.read() != example:
                    raise ValueError("Colorado example differs in sdist")
    (work / relative.parent).mkdir(exist_ok=True)
    (work / relative).write_bytes(example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=["gmeterpy", "pygeoid"])
    parser.add_argument("distribution", choices=["wheel", "sdist"])
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    pattern = "*.whl" if args.distribution == "wheel" else "*.tar.gz"
    artifacts = list((repository / "dist").glob(pattern))
    if len(artifacts) != 1:
        raise ValueError("Expected exactly one selected distribution in dist/")
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix=f"{args.project}-installed-") as directory:
        work = Path(directory)
        venv = work / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--upgrade",
                str(artifacts[0]),
                "pytest",
            ],
            check=True,
            env=environment,
        )
        shutil.copytree(
            repository / "tests",
            work / "tests",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        if args.project == "pygeoid":
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "from importlib.util import find_spec; "
                    "from pygeoid.io import datasets; "
                    "assert datasets() and find_spec('pooch') is None; "
                    "assert find_spec('pygeoid.numerics') is None; "
                    "assert find_spec('pygeoid.geometry') is None; "
                    "assert find_spec('gmeterpy') is None; "
                    "assert find_spec('pyshtools') is None; "
                    "from pygeoid import u; "
                    "from pygeoid.bvp import paul_coefficients; "
                    "assert find_spec('pygeoid.earth.gravity.integrals') is None; "
                    "assert paul_coefficients(90 * u.deg, 2).shape == (3, 3); "
                    "from thegeodesy.fields import FieldSites; "
                    "from pygeoid.models import GravityModel, evaluate_model; "
                    "assert find_spec('pygeoid.fields') is None; "
                    "from pygeoid.reductions import harmonic_reduction",
                ],
                check=True,
                env=environment,
            )
            # Exercise the public exchange and profile APIs before installing
            # optional data retrieval packages. Ignore the checkout and user site.
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-m",
                    "pytest",
                    "-q",
                    "-o",
                    "addopts=",
                    "--import-mode=importlib",
                    "tests/io/test_gravity_records.py",
                    "tests/models/test_profile.py",
                    "tests/geometry/test_geometry_controls.py",
                ],
                cwd=work,
                env=environment,
                check=True,
            )
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    f"{artifacts[0]}[fetch]",
                ],
                check=True,
                env=environment,
            )
            for name in ("colorado_table1.py", "colorado_harmonics.py"):
                copy_example(repository, work, artifacts[0], name)
        probe = (
            "from pathlib import Path; import sysconfig; "
            f"import {args.project} as package; "
            "assert Path(package.__file__).resolve().is_relative_to("
            "Path(sysconfig.get_path('purelib')).resolve()); "
            "assert package.__version__ not in ('0.0.0', '0+unknown'); "
            "print(package.__version__, package.__file__)"
        )
        subprocess.run(
            [str(python), "-c", probe], cwd=work, env=environment, check=True
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pytest",
                "tests",
                "-q",
                "-o",
                "addopts=",
                "--import-mode=importlib",
            ],
            cwd=work,
            env=environment,
            check=True,
        )
        if args.project == "gmeterpy":
            for command in ["gabl", "gphone", "loop", "scx2", "vgfit"]:
                subprocess.run(
                    [str(python.parent / command), "--help"],
                    cwd=work,
                    env=environment,
                    check=True,
                )


if __name__ == "__main__":
    main()
