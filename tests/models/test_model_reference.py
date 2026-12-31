import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource


def test_reference():
    old = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6000 * u.km,
        coefficients=Harmonics([1, 2, -3, 4, 5, -6], [0, 0, 7, 0, 8, 9]),
        errors={
            "formal": Harmonics([1] * 6, [0, 0, 1, 0, 1, 1]),
            "calibrated": Harmonics([2] * 6, [0, 0, 2, 0, 2, 2]),
        },
        source=ModelSource("x", "a" * 64),
    )
    new = old.with_reference(gm=2e14 * u.m**3 / u.s**2, radius=3000 * u.km)
    factor = np.array([2, 4, 4, 8, 8, 8])
    np.testing.assert_array_equal(
        new.coefficients.cosine, old.coefficients.cosine * factor
    )
    np.testing.assert_array_equal(new.coefficients.sine, old.coefficients.sine * factor)
    np.testing.assert_array_equal(new.errors["formal"].cosine, factor)
    np.testing.assert_array_equal(new.errors["calibrated"].cosine, 2 * factor)
    np.testing.assert_array_equal(
        new.errors["calibrated"].sine, old.errors["calibrated"].sine * factor
    )
    band = old.select(min_degree=1).with_reference(gm=new.gm, radius=new.radius)
    assert band.first_degree == 1 and band.coefficients.cosine[0] == 0
    assert new.source is old.source and new.frame == old.frame
    assert old.with_reference(gm=old.gm, radius=old.radius) is old
    for r in (7e6, 8e6):
        # At x=r, y=z=0: P00=1, P11=sqrt(3), P20=-sqrt(5)/2, P22=sqrt(15)/2.
        basis = np.array([1, 0, np.sqrt(3), -np.sqrt(5) / 2, 0, np.sqrt(15) / 2])
        n = np.array([0, 1, 1, 2, 2, 2])

        def potential(m):
            return (
                m.gm.magnitude
                / r
                * np.sum(basis * m.coefficients.cosine * (m.radius.magnitude / r) ** n)
            )

        assert potential(new) == pytest.approx(potential(old), rel=3e-15)
    spacing = np.nextafter(old.radius.magnitude, np.inf)
    assert (
        old.with_reference(gm=old.gm, radius=spacing * u.m).radius.magnitude == spacing
    )
    with pytest.raises(ValueError, match="Unrepresentable"):
        old.with_reference(gm=old.gm, radius=1e-200 * u.m)


def test_exponent_range():
    # Standalone GM ratio is 1e400, but product with 1e-200 is finite.
    old = GlobalGravityModel(
        name="X",
        body="Earth",
        gm=1e200 * u.m**3 / u.s**2,
        radius=1 * u.m,
        tide_system=None,
        coefficients=Harmonics([1e-200], [0]),
    )
    new = old.with_reference(gm=1e-200 * u.m**3 / u.s**2, radius=old.radius)
    assert new.coefficients.cosine[0] == pytest.approx(1e200, rel=2e-15)
    with pytest.raises(ValueError, match="Unrepresentable"):
        GlobalGravityModel(
            name="Y",
            body="Earth",
            gm=1e-200 * u.m**3 / u.s**2,
            radius=1 * u.m,
            tide_system=None,
            coefficients=Harmonics([1e-200], [0]),
        ).with_reference(gm=1e200 * u.m**3 / u.s**2, radius=old.radius)


def test_adjacent_radii_at_high_degree():
    from fractions import Fraction

    from thegeodesy.numerics import harmonic_size

    degree = 360
    old_radius = 6000000.0
    new_radius = float(np.nextafter(old_radius, np.inf))
    c = np.zeros(harmonic_size(degree))
    c[-1] = 1.0
    model = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        tide_system=None,
        gm=4e14 * u.m**3 / u.s**2,
        radius=old_radius * u.m,
        coefficients=Harmonics(c, c),
    )
    result = model.with_reference(gm=model.gm, radius=new_radius * u.m)
    exact = (Fraction(old_radius) / Fraction(new_radius)) ** degree
    assert result.coefficients.cosine[-1] == float(exact)
