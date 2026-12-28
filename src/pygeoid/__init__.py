"""Python toolkit for physical geodesy."""

from importlib.metadata import PackageNotFoundError, version

from thegeodesy import u

try:
    __version__ = version("pygeoid")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__", "u"]
