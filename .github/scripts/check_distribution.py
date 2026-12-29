"""Test one built distribution outside the checkout in clean environments."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]


def install(directory, *requirements):
    """Resolve requirements independently for this interpreter and check the result."""
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(directory)], check=True
    )
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "--upgrade", *requirements],
        check=True,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True)
    return python


def test_environments(work, artifact):
    """Exercise the current and minimum supported foundation when they differ."""
    python = install(work / "current", f"{artifact}[test]")
    current = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "from importlib.metadata import version; print(version('thegeodesy'))",
        ],
        text=True,
    ).strip()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    bounds = [
        match[1]
        for item in project["project"]["dependencies"]
        if (match := re.fullmatch(r"thegeodesy\s*>=\s*(\d+(?:\.\d+)*)", item, re.I))
    ]
    if len(bounds) != 1:
        raise ValueError("Expected one thegeodesy>=VERSION runtime requirement")
    minimum = bounds[0]
    print(f"thegeodesy minimum {minimum}, resolved {current}", flush=True)
    yield python
    if current != minimum:
        yield install(work / "minimum", f"{artifact}[test]", f"thegeodesy=={minimum}")


def run_tests(python, work, *paths):
    """Run installed tests without the checkout, user site or coverage defaults."""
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
            *paths,
        ],
        cwd=work,
        check=True,
    )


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
    parser.add_argument("distribution", choices=["wheel", "sdist"])
    args = parser.parse_args()
    pattern = "*.whl" if args.distribution == "wheel" else "*.tar.gz"
    artifacts = list((ROOT / "dist").glob(pattern))
    if len(artifacts) != 1:
        raise ValueError("Expected exactly one selected distribution in dist/")
    artifact = artifacts[0]
    os.environ.pop("PYTHONPATH", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="installed-") as directory:
        work = Path(directory)
        shutil.copytree(
            ROOT / "tests",
            work / "tests",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        # Check the local exchange and profile APIs before adding retrieval.
        python = install(work / "base", str(artifact), "pytest")
        script = str(SCRIPTS / "check_install.py")
        subprocess.run([str(python), "-I", script, "base"], cwd=work, check=True)
        run_tests(
            python,
            work,
            "tests/io/test_gravity_records.py",
            "tests/models/test_profile.py",
            "tests/geometry/test_geometry_controls.py",
        )
        python = install(work / "fetch", f"{artifact}[fetch]")
        subprocess.run([str(python), "-I", script, "fetch"], cwd=work, check=True)
        for name in ("colorado_table1.py", "colorado_harmonics.py"):
            copy_example(ROOT, work, artifact, name)

        for python in test_environments(work, artifact):
            subprocess.run([str(python), "-I", script, "fetch"], cwd=work, check=True)
            run_tests(python, work, "tests")


if __name__ == "__main__":
    main()
