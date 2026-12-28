"""Synthetic, fully pinned editions exercise the offline RefB reader."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy.gravity import GRS80
from thegeodesy.numerics import harmonic_index

from pygeoid import u
from pygeoid.models import evaluate_model
from pygeoid.io import _catalogue, _refb, datasets, read_refb
from pygeoid.reductions import harmonic_reduction

ZERO = "0.000000000000D+00"
C20 = "-0.100000000000D-05"
S22 = "0.200000000000D-05"
DATA = "".join(
    f"{n} {m} {C20 if (n, m) == (2, 0) else ZERO} {S22 if m == 2 else ZERO}\n"
    for n in range(3)
    for m in range(n + 1)
)
OPTIONS = dict(
    gm=409600 * u.km**3 / u.s**2,
    radius=6400 * u.km,
    normalisation="4pi",
    condon_shortley=False,
    tide_system=None,
    frame=None,
)


@pytest.fixture
def edition(tmp_path, monkeypatch):
    monkeypatch.setattr(_refb, "_DEGREE", 2)

    def write(text=DATA):
        data = text.encode("ascii")
        path = tmp_path / "renamed"
        path.write_bytes(data)
        entries = []
        for entry in datasets():
            if entry.file.id == "colorado.refb":
                entry = replace(
                    entry,
                    file=replace(
                        entry.file, size=len(data), sha256=sha256(data).hexdigest()
                    ),
                )
            entries.append(entry)
        monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries))
        return path

    return write


def test_model(edition):
    model = read_refb(edition(), **OPTIONS)

    assert model.degree == model.first_degree == 2
    assert model.tide_system is model.frame is None
    assert not model.errors
    assert model.source.sha256 == sha256(DATA.encode()).hexdigest()
    assert model.source.file == "Cnm_refB_v050317a_s2-2190zt_4"
    assert model.gm.m_as(u.m**3 / u.s**2) == pytest.approx(4.096e14)
    assert model.radius.m_as(u.m) == 6400000
    assert model.coefficients.cosine[harmonic_index(2, 0)] == -1e-6
    assert model.coefficients.sine[harmonic_index(2, 2)] == 2e-6

    # At the equator and zero longitude only P20 contributes.
    result = evaluate_model(model, 0 * u.deg, 0 * u.deg, model.radius).harmonics
    expected = 4.096e14 / 6400000 * 1e-6 * np.sqrt(5) / 2
    np.testing.assert_allclose(result.field.potential.magnitude, expected, rtol=1e-15)


def test_high_degree_band_has_no_absolute_gravity_disturbance(edition):
    model = read_refb(edition(), **OPTIONS)
    result = harmonic_reduction(
        model, 0 * u.deg, 0 * u.deg, model.radius, reference=GRS80
    )

    assert result.gravity_disturbance is None
    assert np.isfinite(result.spherical_anomaly.magnitude)


def test_explicit_conventions(edition):
    path = edition()
    for key in OPTIONS:
        with pytest.raises(TypeError):
            read_refb(path, **{k: v for k, v in OPTIONS.items() if k != key})
    supplied = OPTIONS | dict(frame="example", tide_system="Zero tide")
    model = read_refb(path, **supplied)
    assert (model.frame, model.tide_system) == ("example", "zero-tide")
    for change in [
        dict(normalisation="schmidt"),
        dict(normalisation=np.array(["4pi"])),
        dict(condon_shortley=True),
        dict(radius=-1 * u.m),
        dict(gm=0 * OPTIONS["gm"]),
        dict(gm=1 * u.m**2 / u.s**2),
    ]:
        with pytest.raises((TypeError, ValueError)):
            read_refb(path, **(OPTIONS | change))


@pytest.mark.parametrize(
    "text",
    [
        DATA.replace("2 1", "2 0"),
        DATA.replace("2 2", "2 3"),
        DATA.replace("1 0", "1.0 0"),
        DATA.rsplit("\n", 2)[0],
        DATA + DATA,
        DATA.replace(C20, "NaN"),
        DATA.replace(ZERO, S22, 1),
        DATA.replace(C20 + " " + ZERO, C20 + " " + S22),
    ],
)
def test_malformed_records(edition, text):
    with pytest.raises(ValueError):
        read_refb(edition(text), **OPTIONS)


def test_reject_wrong_digest_and_replacement(edition, monkeypatch):
    path = edition()
    other = DATA.replace(C20, "-0.200000000000D-05").encode()
    path.write_bytes(other)
    with pytest.raises(ValueError):
        read_refb(path, **OPTIONS)

    path = edition()
    verify = _catalogue.Dataset.verify_local

    def swap(self, path):
        verified = verify(self, path)
        verified.write_bytes(other)
        return verified

    monkeypatch.setattr(_catalogue.Dataset, "verify_local", swap)
    with pytest.raises(ValueError, match="changed after verification"):
        read_refb(path, **OPTIONS)
