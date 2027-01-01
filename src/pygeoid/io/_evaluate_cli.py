"""Offline adapter for version-one labelled point evaluation requests."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import LocalFrame
from thegeodesy.gravity import GRS80, WGS84
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel

from ._catalogue import datasets
from ._point_input import _point_input
from ._point_results import _stream_point_results
from ._site_config import _distinct, _read_site_config


def _model(config):
    if config.reference is None:
        raise ValueError("An explicit reference table is required")
    digest = config.sha256
    if config.name is not None:
        matches = [d for d in datasets("icgem") if d.file.id == config.name]
        if len(matches) != 1:
            raise ValueError("Unknown or ambiguous offline catalogue ID")
        entry = matches[0]
        if digest is not None and digest != entry.file.sha256:
            raise ValueError("Declared SHA-256 conflicts with catalogue identity")
        entry.verify_local(config.model)
        digest = entry.file.sha256
    if digest is None:
        raise ValueError("Supply a named offline model or a local model SHA-256")
    model = GlobalGravityModel.from_file(
        config.model, member=config.member, frame=config.reference.frame
    )
    # The reader hashes the actual snapshot, including a selected container.
    if model.source.sha256 != digest:
        raise ValueError("Model SHA-256 mismatch")
    if model.tide_system != config.reference.tide_system:
        raise ValueError("Permanent tide-system mismatch or unknown model convention")
    return model.select(max_degree=config.max_degree)


def _channels(result, quantities):
    """Return the selected gravitational scalar and Cartesian channels."""
    unit = u.m / u.s**2
    potential = result.gravitational_potential
    channels = {}
    if any(q != "potential" for q in quantities):
        components = result.gravitational_acceleration.components
        ned = np.column_stack([c.values.nominal.m_as(unit) for c in components])
        xyz, radii = [], []
        for key, values in zip(result.ids, ned, strict=True):
            position = result.sites.points[key].position
            frame = LocalFrame(
                position, axes="NED", pole_longitude=result.pole_longitudes.get(key)
            )
            xyz.append(frame.matrix.T @ values)
            radii.append(position.xyz.nominal.m_as(u.m))
        xyz, radii = np.asarray(xyz), np.asarray(radii)
        norm = np.linalg.norm(radii, axis=1)
        if np.any(norm == 0) or not np.isfinite(norm).all():
            raise ValueError("Undefined radial direction")

        def rows(values):
            return ObservationVector(result.ids, Quantity(values * unit), result.mask)

    for q in quantities:
        if q == "potential":
            channels[q] = potential
        elif q == "gradient":
            for i, axis in enumerate("xyz"):
                channels["gradient_" + axis] = rows(xyz[:, i])
        elif q == "inward":
            channels[q] = rows(-np.sum(xyz * (radii / norm[:, None]), axis=1))
        elif q == "magnitude":
            channels[q] = rows(np.linalg.norm(xyz, axis=1))
    return channels


def _evaluate(request):
    config = _read_site_config(request)
    model = _model(config)
    ref = config.reference
    angle = {"deg": u.deg, "rad": u.rad}[config.angle_unit]
    height = {"m": u.m, "km": u.km}[config.height_unit]
    ellipsoid = {"GRS80": GRS80.surface, "WGS84": WGS84.surface}[ref.ellipsoid]
    with config.sites.open(encoding="utf-8") as stream:
        rows, sites = _point_input(
            stream,
            roles=config.roles,
            angle_unit=angle,
            height_unit=height,
            delimiter=config.delimiter,
            longitude_bounds=config.longitude_bounds,
            duplicate_ids=config.duplicate_ids,
            ellipsoid=ellipsoid,
            frame=ref.frame,
            epoch=Epoch(ref.epoch_jd, scale=ref.epoch_scale),
            missing_height=(
                None
                if config.missing_height is None
                else config.missing_height * height
            ),
            max_rows=100_000,
            line_limit=65_536,
        )
    pole_longitudes = {
        str(row.row): ((row.longitude + 180) % 360 - 180) * u.deg
        for row in rows
        if abs(row.latitude) == 90
    }
    result = model.evaluate_sites(
        sites,
        tide_system=ref.tide_system,
        mask=[False] * len(rows),
        pole_longitudes=pole_longitudes,
    )
    channels = _channels(result, config.quantities)
    units = {
        name: (
            u.m**2 / u.s**2
            if name == "potential"
            else {"mGal": u.mGal, "m/s^2": u.m / u.s**2}[config.acceleration_unit]
        )
        for name in channels
    }
    # Never overwrite any destination. Only publish a fully written file.
    destination = config.destination
    _distinct((Path(request).resolve(), config.model, config.sites, destination))
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=".pygeoid-",
            delete=False,
        ) as stream:
            temp = Path(stream.name)
            _stream_point_results(
                stream,
                rows,
                sites,
                channels,
                units=units,
                coordinates={"latitude": angle, "longitude": angle, "height": height},
                missing="NA",
                mask_reasons={},
            )
            stream.flush()
            os.fsync(stream.fileno())
        _distinct((Path(request).resolve(), config.model, config.sites, destination))
        # Link is atomic and refuses any existing destination, even after a race.
        os.link(temp, destination)
    finally:
        if temp is not None:
            temp.unlink()


def main(argv=None):
    """Execute the offline point command with one local TOML request.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments excluding the executable name. Defaults to sys.argv[1:].

    Returns
    -------
    int
        Zero on success, two on invalid input or a failed evaluation.

    Notes
    -----
    The command emits nominal gravitational potential and acceleration only.
    Gradient channels are body-fixed Cartesian x, y, z; inward is radial
    inward, not geodetic down. No tide, height-datum or rotation correction
    is inferred. The exchange IDs are original physical line numbers.
    """
    parser = argparse.ArgumentParser(prog="pygeoid")
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate = sub.add_parser("evaluate", help="evaluate labelled sites offline")
    evaluate.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    try:
        _evaluate(args.request)
    except (
        ValueError,
        TypeError,
        OSError,
        ArithmeticError,
        NotImplementedError,
    ) as exc:
        print(f"pygeoid: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
