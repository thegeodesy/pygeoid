from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models import GravitySurvey
from pygeoid.reductions._surface_pair import _surface_pair

ACC = u.m / u.s**2
POT = u.m**2 / u.s**2
REF = VerticalReference("ellipsoidal", "invented sphere F", "zero-tide")
FRAME = "invented body-fixed"
EPOCH = Epoch(2451545, scale="tt")
FIELD = LevelEllipsoid(
    Ellipsoid("sphere", "synthetic", 1000 * u.m, 0),
    1e7 * u.m**3 / u.s**2,
    0 * u.rad / u.s,
)


def _setup():
    ids = ("surface", "zero", "missing-P", "missing-Q", "excluded-g")
    known = Source("common", True, UUID(int=1))
    unknown = Source("unresolved", False, UUID(int=2))
    # SI-equivalent observed gravity in mGal; signed response identity
    # retains native conversion and unresolved source basis.
    g = Quantity.from_responses(
        np.array([1e7 / (1050 * 1100), 10.1, 9.5, 8.0, 9.3]) * 1e5 * u.mGal,
        {
            known: np.array([[2.0], [3.0], [4.0], [5.0], [6.0]]),
            unknown: np.array([[0.0], [1.0], [0.0], [0.0], [0.0]]),
        },
    )
    rows = ObservationVector(ids, g, [False, False, False, False, True])
    survey = GravitySurvey(
        rows,
        Quantity.exact([20, 0, 10, -35, 50] * u.deg),
        Quantity.exact([15, 70, 0, -40, 10] * u.deg),
        Height([100, 0, 0, 200, 50] * u.m, REF),
        "synthetic uncorrected",
    )
    height_q = Height([50, 0, 0, 0, 40] * u.m, REF)
    return survey, height_q, known, unknown


def _solve(survey, q, **opts):
    inputs = dict(
        surface_missing=[False, False, True, False, False],
        telluroid=(survey.gravity.ids, q, [False, False, False, True, False]),
        field=FIELD,
        frame=FRAME,
        epoch=EPOCH,
    )
    return _surface_pair(survey, **(inputs | opts))


def test_surface_and_telluroid_independent_sphere():
    survey, q, known, unknown = _setup()
    result = _solve(survey, q)
    assert result.surface is survey and result.telluroid_height is q
    assert result.field is FIELD and result.frame == FRAME and result.epoch == EPOCH
    assert result.normal_p.sites.ids == ("surface", "zero", "missing-Q", "excluded-g")
    assert result.normal_q.sites.ids == ("surface", "zero", "excluded-g")
    # Verify the coordinates actually used for each normal term.
    p = result.normal_p.sites
    t = result.normal_q.sites
    assert p.frame == t.frame == FRAME and p.body == t.body == "synthetic"
    assert all(e == EPOCH for e in p.epochs + t.epochs)
    np.testing.assert_allclose(
        p.radii.nominal.m_as(u.m), [1100, 1000, 1200, 1050], atol=3e-13, rtol=0
    )
    np.testing.assert_allclose(
        t.radii.nominal.m_as(u.m), [1050, 1000, 1040], atol=3e-13, rtol=0
    )
    for key in t.ids:
        p_pos, q_pos = p.points[key].position, t.points[key].position
        for a, b in zip(p_pos.geodetic[:2], q_pos.geodetic[:2], strict=True):
            assert a.nominal.m_as(u.rad) == pytest.approx(
                b.nominal.m_as(u.rad), rel=0, abs=4e-16
            )
    # Nonrotating sphere: independently U=GM/r, gamma=GM/r².
    rp = np.array([1100.0, 1000.0, 1200.0, 1050.0])
    rq = np.array([1050.0, 1000.0, 1040.0])
    for evaluation, radius in ((result.normal_p, rp), (result.normal_q, rq)):
        np.testing.assert_allclose(
            evaluation.potential.values.nominal.m_as(POT),
            1e7 / radius,
            rtol=0,
            atol=6e-12,
        )
        np.testing.assert_allclose(
            evaluation.gravity.values.nominal.m_as(ACC),
            1e7 / radius**2,
            rtol=0,
            atol=2e-14,
        )
    # First row has an independently chosen actual monopole GM so W(P)=U(Q).
    actual_gm = 1e7 * 1100 / 1050
    assert actual_gm / 1100 == pytest.approx(1e7 / 1050, rel=0, abs=2e-12)
    # Measured g at P is never moved to Q; only the normal term differs.
    assert result.disturbance.mask == (False, False, True, False, True)
    assert result.anomaly.mask == (False, False, True, True, True)
    assert result.signed_p.mask == (False, False, True, False, False)
    assert result.signed_q.mask == (False, False, True, True, False)
    assert result.height_difference.mask == (False, False, True, True, False)
    np.testing.assert_allclose(
        result.disturbance.values.nominal.m_as(ACC)[[0, 1, 3]],
        [1e7 / (1050 * 1100) - 1e7 / 1100**2, 0.1, 8 - 1e7 / 1200**2],
        rtol=0,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        result.anomaly.values.nominal.m_as(ACC)[:2],
        [1e7 / (1050 * 1100) - 1e7 / 1050**2, 0.1],
        rtol=0,
        atol=2e-14,
    )
    np.testing.assert_array_equal(
        result.height_difference.values.nominal.m_as(u.m)[[0, 1, 4]], [50, 0, 10]
    )
    assert (
        result.disturbance.values.nominal.m_as(ACC)[1]
        == result.anomaly.values.nominal.m_as(ACC)[1]
    )
    assert result.signed_q.values.nominal.m_as(ACC)[2] == 0 and result.signed_q.mask[2]
    for out in (result.disturbance, result.anomaly):
        for source in (known, unknown):
            expected = survey.gravity.values.to(ACC).responses[source].toarray()
            np.testing.assert_array_equal(
                out.values.responses[source].toarray(), expected
            )


def test_height_system_identity_not_station_label():
    survey, q, *_ = _setup()
    for ref in (
        VerticalReference("normal", REF.datum, REF.tide),
        VerticalReference("orthometric", REF.datum, REF.tide),
        VerticalReference("ellipsoidal", "different datum", REF.tide),
        VerticalReference("ellipsoidal", REF.datum, "mean-tide"),
        VerticalReference("ellipsoidal", REF.datum, None),
    ):
        with pytest.raises(ValueError, match="telluroid"):
            _solve(survey, Height(q.values, ref))
    with pytest.raises(ValueError, match="telluroid"):
        _solve(survey, q, telluroid=(survey.gravity.ids[::-1], q, [False] * 5))
    with pytest.raises(ValueError, match="ellipsoidal"):
        _solve(
            replace(
                survey,
                height=Height(
                    survey.height.values,
                    VerticalReference("orthometric", REF.datum, REF.tide),
                ),
            ),
            q,
        )
    with pytest.raises(ValueError, match="elevation mask"):
        _solve(survey, q, surface_missing=[0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="epoch"):
        _solve(survey, q, epoch=Epoch([2451545, 2451546], scale="tt"))


def test_all_missing_or_unsupported_coordinate_uncertainty():
    survey, q, *_ = _setup()
    out = _solve(survey, q, surface_missing=[True] * 5)
    assert out.normal_p is out.normal_q is None
    assert all(out.disturbance.mask) and all(out.anomaly.mask)
    out = _solve(survey, q, telluroid=(survey.gravity.ids, q, [True] * 5))
    assert out.normal_p is not None and out.normal_q is None
    assert all(out.anomaly.mask) and not out.disturbance.mask[0]
    uncertain = Height(Quantity(q.values.nominal, uncertainty=1), REF)
    with pytest.raises(NotImplementedError, match="uncertainty"):
        _solve(survey, uncertain)
    # Unresolved coordinate error in an unavailable height does not create a
    # phantom normal evaluation; all Q rows unavailable.
    out = _solve(
        survey, uncertain, telluroid=(survey.gravity.ids, uncertain, [True] * 5)
    )
    assert out.normal_q is None
