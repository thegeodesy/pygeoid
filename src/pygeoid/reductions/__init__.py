"""Signed gravity reductions at declared comparison points."""

from ._harmonic import HarmonicReduction, harmonic_reduction
from ._normal import NormalGravityReduction

__all__ = [
    "HarmonicReduction",
    "NormalGravityReduction",
    "harmonic_reduction",
]
