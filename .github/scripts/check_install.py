"""Verify installed gravity APIs, retired modules and optional retrieval."""

import sys
import sysconfig
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from thegeodesy.fields import FieldSites

import pygeoid
from pygeoid import u
from pygeoid.bvp import paul_coefficients
from pygeoid.io import datasets
from pygeoid.models import GravityModel, evaluate_model
from pygeoid.reductions import harmonic_reduction

assert (
    Path(pygeoid.__file__)
    .resolve()
    .is_relative_to(Path(sysconfig.get_path("purelib")).resolve())
)
assert pygeoid.__version__ == version("pygeoid")
assert pygeoid.__version__ not in ("0.0.0", "0+unknown", "0.0.0.dev0")
assert datasets()
assert (find_spec("pooch") is not None) == (sys.argv[1] == "fetch")
assert find_spec("gmeterpy") is None
assert find_spec("pyshtools") is None
assert find_spec("pygeoid.numerics") is None
assert find_spec("pygeoid.geometry") is None
assert find_spec("pygeoid.earth") is None
assert find_spec("pygeoid.conventions") is None
assert find_spec("astropy") is None
assert find_spec("pygeoid.fields") is None
assert paul_coefficients(90 * u.deg, 2).shape == (3, 3)
assert all(
    callable(obj)
    for obj in (FieldSites, GravityModel, evaluate_model, harmonic_reduction)
)
