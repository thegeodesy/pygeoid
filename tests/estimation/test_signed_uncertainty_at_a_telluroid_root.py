import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._height_modes import _height_modes
from pygeoid.models._height_anomaly import _locate_telluroid

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
GM_UNIT = u.m**3 / u.s**2
R = 10 * u.m
TOL = dict(
    bracket=(0 * u.m, 10 * u.m), height_tol=1e-12 * u.m, potential_tol=1e-12 * POT
)


def measured(value, responses):
    return Quantity.from_responses(value, {key: [[v]] for key, v in responses.items()})


def response(value, source):
    return value.responses[source].toarray()[0, 0]


def test_shared_datum_and_signed_modes_against_perturbed_roots():
    datum = Source("shared datum", False)
    shared = Source("coincident observation and height effect", True)
    observation = Source("observation", True)
    model = Source("normal parameter", True)

    reference = measured(300 * GM_UNIT, {shared: 3, model: 1.5})
    offset = measured(0 * POT, {datum: 0.6})
    hp = measured(9 * u.m, {shared: 0.1})
    wp = measured(20 * POT, {datum: 0.6, shared: 0.5, observation: -0.4})

    def U(h):
        return reference / (R + h) + offset

    def derivative(h):
        return -reference.nominal / (R + h) ** 2

    result = _height_modes(
        U, hp, wp, vertical_derivative=derivative, minimum_gradient=0.1 * ACC, **TOL
    )
    assert result.height_q.nominal == 5 * u.m
    assert result.height_anomaly.nominal == 4 * u.m
    assert result.residual == 0 * POT
    assert result.vertical_derivative.m_as(ACC) == pytest.approx(-4 / 3, rel=1e-15)

    # Explicit independent analytic inverse of the spherical control.
    # U=GM/(R+h)+offset; q=GM/(W-offset)-R.
    # Each row is (source, dGM, doffset, dW, dhp).
    sources = [
        (datum, 0, 0.6, 0.6, 0),
        (shared, 3, 0, 0.5, 0.1),
        (observation, 0, 0, -0.4, 0),
        (model, 1.5, 0, 0, 0),
    ]
    for source, dgm, doffset, dw, dhp in sources:
        q_exact = dgm / 20 - 300 * (dw - doffset) / 20**2
        z_exact = dhp - q_exact
        assert response(result.height_q, source) == pytest.approx(
            q_exact, abs=3e-16, rel=0
        )
        assert response(result.height_anomaly, source) == pytest.approx(
            z_exact, abs=3e-16, rel=0
        )
        for step in (1e-3, 2e-4):
            roots = []
            anomalies = []
            for direction in (-1, 1):
                e = direction * step

                def perturbed(h):
                    return ((300 + e * dgm) / (10 + h.m_as(u.m)) + e * doffset) * POT

                ans = _locate_telluroid(
                    perturbed, (9 + e * dhp) * u.m, (20 + e * dw) * POT, **TOL
                )
                expected = (300 + e * dgm) / (20 + e * (dw - doffset)) - 10
                assert ans.height_q.m_as(u.m) == pytest.approx(
                    expected, abs=1e-12, rel=0
                )
                roots.append(ans.height_q.m_as(u.m))
                anomalies.append(ans.height_anomaly.m_as(u.m))
            # Central difference truncation at step <= 1e-3 in this
            # rational field is <2e-10 m/source; bisection contributes
            # at most 1e-12/step <= 5e-9. Allow a small rounding margin.
            assert (roots[1] - roots[0]) / (2 * step) == pytest.approx(
                q_exact, abs=6e-9, rel=0
            )
            assert (anomalies[1] - anomalies[0]) / (2 * step) == pytest.approx(
                z_exact, abs=6e-9, rel=0
            )

    assert (
        response(result.height_q, datum) == response(result.height_anomaly, datum) == 0
    )
    # Shared unknown datum cancels before covariance. The common source
    # connecting q and hp is counted once with its sign, not in quadrature.
    assert result.height_q.covariance(result.height_q).m_as(u.m**2) == pytest.approx(
        0.225**2 + 0.3**2 + 0.075**2, abs=2e-16, rel=0
    )
    assert result.height_anomaly.covariance(result.height_anomaly).m_as(
        u.m**2
    ) == pytest.approx(0.325**2 + 0.3**2 + 0.075**2, abs=2e-16, rel=0)
    assert result.height_q.covariance(result.height_anomaly).m_as(
        u.m**2
    ) == pytest.approx(-0.225 * 0.325 - 0.3**2 - 0.075**2, abs=2e-16, rel=0)


def test_unknown_observation_is_not_zero_and_units():
    unknown = Source("unresolved observation", False)
    result = _height_modes(
        lambda h: Quantity.exact((100 - 2 * h.m_as(u.m)) * POT),
        Quantity.exact(0.008 * u.km),
        measured(90 * POT, {unknown: 1}),
        vertical_derivative=lambda h: -200 * u.cm / u.s**2,
        minimum_gradient=100 * u.cm / u.s**2,
        **TOL,
    )
    assert result.height_anomaly.nominal == 3 * u.m
    assert response(result.height_q, unknown) == -0.5
    assert response(result.height_anomaly, unknown) == 0.5
    with pytest.raises(ValueError, match="Unknown covariance"):
        result.height_anomaly.covariance(result.height_anomaly)
    assert (
        result.height_anomaly.covariance(result.height_anomaly, known_only=True)
        == 0 * u.m**2
    )


def test_poor_conditioning_and_explicit_threshold():
    def U(h):
        # Strictly decreasing and an exact midpoint root, but near-flat.
        return Quantity.exact((-1e-8 * h.m_as(u.m)) * POT)

    hp = Quantity.exact(8 * u.m)
    wp = Quantity(-5e-8 * POT, uncertainty=1e-9)
    result = _height_modes(
        U,
        hp,
        wp,
        vertical_derivative=lambda h: -1e-8 * ACC,
        minimum_gradient=1e-8 * ACC,
        **TOL,
    )
    assert result.height_q.nominal == 5 * u.m
    assert result.height_q.uncertainty.std.m_as(u.m) == pytest.approx(0.1, rel=1e-15)
    with pytest.raises(ValueError, match="poorly conditioned"):
        _height_modes(
            U,
            hp,
            wp,
            vertical_derivative=lambda h: -1e-8 * ACC,
            minimum_gradient=1e-7 * ACC,
            **TOL,
        )
    for invalid in (0 * ACC, 1 * ACC, np.nan * ACC, [1, 2] * ACC):
        with pytest.raises(ValueError):
            _height_modes(
                U,
                hp,
                wp,
                vertical_derivative=lambda h: invalid,
                minimum_gradient=1e-9 * ACC,
                **TOL,
            )
    with pytest.raises(ValueError, match="minimum"):
        _height_modes(
            U,
            hp,
            wp,
            vertical_derivative=lambda h: -1e-8 * ACC,
            minimum_gradient=0 * ACC,
            **TOL,
        )


def test_required_labels_and_existing_root_validation():
    hp, wp = Quantity.exact(8 * u.m), Quantity.exact(90 * POT)
    opts = dict(vertical_derivative=lambda h: -2 * ACC, minimum_gradient=1 * ACC, **TOL)

    def normal(h):
        return Quantity.exact((100 - 2 * h.m_as(u.m)) * POT)

    with pytest.raises(TypeError, match="labelled"):
        _height_modes(normal, hp.nominal, wp, **opts)
    with pytest.raises(TypeError, match="labelled"):
        _height_modes(lambda h: normal(h).nominal, hp, wp, **opts)
    with pytest.raises(ValueError, match="outside"):
        _height_modes(normal, hp, Quantity.exact(101 * POT), **opts)
    with pytest.raises(ValueError, match="non-decreasing"):
        _height_modes(lambda h: Quantity.exact(90 * POT), hp, wp, **opts)
