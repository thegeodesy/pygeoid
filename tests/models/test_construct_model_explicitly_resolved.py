from hashlib import sha256
from math import sqrt

import pytest
from thegeodesy import u

from pygeoid.models import ModelSource, evaluate_model
from pygeoid.models._epoch_coefficients import _epoch_model


@pytest.fixture
def inputs():
    source = ModelSource(
        "control.gfc",
        sha256(b"synthetic").hexdigest(),
        "control",
        ("Original temporal model",),
    )
    metadata = dict(
        year=2022.0,
        convention="calendar fraction",
        name="Control",
        body="Earth",
        frame="F",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system="zero-tide",
        source=source,
    )
    entries = [
        [(None, None, ("C00", [1, 0]), ())],
        [(None, None, ("C10", [0, 0]), ())],
        [
            (
                2020,
                2023,
                ("C11-A", [0, 0]),
                [
                    ("trend-one", ("linear", [0.1, 0], 2020, None)),
                    ("trend-two", ("linear", [-0.2, 0], 2021, None)),
                    ("periodic", ("sine", [0.05, -0.04], 2021.75, 1)),
                ],
            ),
            (2023, 2024, ("C11-B", [0.2, 0]), ()),
        ],
    ]
    return entries, metadata


def test_epoch_model_cancellation_and_harmonic(inputs):
    entries, metadata = inputs
    snapshot = _epoch_model(1, entries, **metadata)
    model = snapshot.model
    assert snapshot.year == 2022.0
    assert snapshot.convention == "calendar fraction"
    assert snapshot.static_support == (0, 1)
    assert snapshot.variable_support == (2,)
    assert snapshot.responses == (
        (("C00", 1.0),),
        (("C10", 1.0),),
        (("C11-A", 1.0), ("trend-one", 2.0), ("trend-two", 1.0), ("periodic", 1.0)),
    )
    assert model.coefficients.cosine.tolist() == [1, 0, 0.05]
    assert model.coefficients.sine.tolist() == [0, 0, -0.04]
    assert model.errors == {}
    source = metadata["source"]
    assert (model.source.file, model.source.sha256, model.source.member) == (
        source.file,
        source.sha256,
        source.member,
    )
    assert model.source.notes == (
        *source.notes,
        "Resolved epoch 2022.0 (calendar fraction)",
        "Epoch coefficient uncertainties not propagated",
    )
    assert (model.name, model.body, model.frame, model.tide_system) == (
        "Control",
        "Earth",
        "F",
        "zero-tide",
    )
    result = evaluate_model(model, 0 * u.deg, 0 * u.deg, 4 * u.m).harmonics.field
    # Independent normalized degree-one harmonic at equator, longitude 0.
    # GM/r=1 m²/s², R/r=1/2, P11=sqrt(3); C11=0.05.
    assert result.potential.m_as(u.m**2 / u.s**2) == pytest.approx(
        1 + sqrt(3) * 0.025, rel=0, abs=2e-14
    )
    assert result.outward.m_as(u.m / u.s**2) == pytest.approx(
        -(1 + sqrt(3) * 0.05) / 4, rel=0, abs=2e-14
    )
    # At the exact half-open boundary choose the subsequent base.
    next_epoch = _epoch_model(1, entries, **(metadata | {"year": 2023}))
    assert next_epoch.responses[2] == (("C11-B", 1.0),)
    assert next_epoch.model.coefficients.cosine[-1] == 0.2
    assert next_epoch.variable_support == (2,)


def test_invalid_epoch_support(inputs):
    entries, metadata = inputs
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        _epoch_model(1, entries, **(metadata | {"year": 2024}))
    with pytest.raises(ValueError, match="Incomplete packed support"):
        _epoch_model(1, entries[:2], **metadata)
    with pytest.raises(ValueError, match="Overlapping"):
        _epoch_model(1, entries[:2] + [entries[2] * 2], **metadata)
    with pytest.raises(ValueError, match="Static coefficient has temporal"):
        _epoch_model(
            1,
            entries[:2]
            + [
                [
                    (
                        None,
                        None,
                        ("c", [0, 0]),
                        [("term", ("linear", [1, 0], 2020, None))],
                    )
                ]
            ],
            **metadata,
        )
    with pytest.raises(ValueError, match="Repeated term identity"):
        _epoch_model(
            1,
            entries[:2]
            + [[(2020, 2023, ("c", [0, 0]), [("c", ("linear", [1, 0], 2020, None))])]],
            **metadata,
        )
    with pytest.raises(ValueError, match="numerical years"):
        _epoch_model(1, entries, **(metadata | {"year": 2022 * u.year}))
    with pytest.raises(TypeError, match="model source"):
        _epoch_model(1, entries, **(metadata | {"source": None}))
