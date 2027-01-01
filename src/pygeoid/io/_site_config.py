"""Read a single versioned offline point-evaluation request.

The version-one TOML tables are model, sites and output. Paths are
relative to the request file, never to the process working directory.
No model, coordinates or output file is opened by the reader.
"""

import os
import re
import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path, PureWindowsPath


@dataclass(frozen=True, slots=True)
class _ReferenceConfig:
    ellipsoid: str
    frame: str
    epoch_jd: float
    epoch_scale: str
    tide_system: str


@dataclass(frozen=True, slots=True)
class _SiteConfig:
    model: Path
    member: str | None
    sha256: str | None
    max_degree: int
    sites: Path
    roles: tuple[str, ...]
    angle_unit: str
    height_unit: str
    missing_height: float | None
    delimiter: str
    longitude_bounds: tuple[float, float]
    duplicate_ids: str
    quantities: tuple[str, ...]
    potential_unit: str | None
    acceleration_unit: str | None
    destination: Path
    name: str | None = None
    reference: _ReferenceConfig | None = None


def _table(data, required, optional=()):
    required = set(required)
    if (
        not isinstance(data, dict)
        or required - data.keys()
        or (data.keys() - required - set(optional))
    ):
        raise ValueError("Missing or unknown site request keys")
    return data


def _choice(value, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Expected one of {', '.join(choices)}")
    return value


def _path(value, parent):
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(c) < 32 for c in value)
        or value.startswith(("//", "\\"))
        or ":" in value
        or "\\" in value
        or PureWindowsPath(value).drive
    ):
        raise ValueError("Expected an explicit local path")
    return (parent / value).resolve()


def _distinct(paths):
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path == other:
                raise ValueError("Request paths alias")
            try:
                same = os.path.samefile(path, other)
            except FileNotFoundError:
                same = False
            if same:
                raise ValueError("Request paths alias")


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Expected a finite numeric value")
    return float(value)


def _read_site_config(path):
    """Parse a local version-one TOML request; reject unknown keys.

    Required top-level keys: version=1, model, sites, output.
    Model: path, max_degree; optional member (exact ZIP name), sha256
    (lower-case checksum of the original container), name (exact offline
    catalogue ID for a model at the local path). The executable requires
    either name or sha256; parsing alone retains compatibility with earlier
    syntax-only requests.
    Sites: path, ordered roles (latitude, longitude, optional id/height),
    angle_unit (deg/rad), height_unit (m/km), height_mode (column or
    constant). Heights are ellipsoidal. A constant mode requires height in
    the declared unit and
    forbids a height column. Optional delimiter, longitude_bounds (degrees)
    and duplicate_ids default to whitespace, [-180, 180], and reject.
    Output: path, ordered distinct quantities (potential, inward,
    magnitude, gradient). potential_unit (m^2/s^2) and acceleration_unit
    (m/s^2 or mGal) are required exactly when their channels are requested.
    Inward denotes radial inward acceleration, not gravity disturbance.

    Reference: ellipsoid (GRS80 or WGS84), frame, epoch_jd, epoch_scale
    and tide_system. The table is required for execution; the syntax-only
    reader also accepts earlier requests without it. Reference ellipsoid
    fixes the geometry, not a normal-gravity subtraction or rotation.

    All paths are local and mutually distinct, including the request
    itself. Existing symlink and hard-link aliases are rejected; the
    eventual caller must recheck paths before writing, as parsing cannot
    guard against subsequent changes. Input existence and scientific
    compatibility are not assessed here.
    """
    path = _path(os.fspath(path), Path.cwd())
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    _table(config, ("version", "model", "sites", "output"), ("reference",))
    if type(config["version"]) is not int or config["version"] != 1:
        raise ValueError("Unsupported site request version")

    model = _table(
        config["model"], ("path", "max_degree"), ("member", "sha256", "name")
    )
    name = model.get("name")
    if name is not None and (
        not isinstance(name, str) or not name.strip() or name != name.strip()
    ):
        raise ValueError("Expected a named catalogue ID")
    member = model.get("member")
    if member is not None and (
        not isinstance(member, str)
        or not member
        or member.endswith("/")
        or "\x00" in member
    ):
        raise ValueError("Expected exact non-directory member name")
    checksum = model.get("sha256")
    if checksum is not None and (
        not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum)
    ):
        raise ValueError("Expected lower-case SHA-256")
    degree = model["max_degree"]
    if type(degree) is not int or not 0 <= degree <= 2190:
        raise ValueError("Expected maximum degree in [0, 2190]")

    sites = _table(
        config["sites"],
        ("path", "roles", "angle_unit", "height_unit", "height_mode"),
        ("height", "delimiter", "longitude_bounds", "duplicate_ids"),
    )
    roles = sites["roles"]
    if (
        not isinstance(roles, list)
        or any(not isinstance(r, str) for r in roles)
        or len(roles) != len(set(roles))
        or not {"latitude", "longitude"} <= set(roles)
        or set(roles) - {"latitude", "longitude", "id", "height"}
    ):
        raise ValueError("Invalid ordered coordinate roles")
    angle = _choice(sites["angle_unit"], ("deg", "rad"))
    height_unit = _choice(sites["height_unit"], ("m", "km"))
    mode = _choice(sites["height_mode"], ("column", "constant"))
    if mode == "column":
        if "height" not in roles or "height" in sites:
            raise ValueError("Column height conflicts with declared roles/value")
        height = None
    else:
        if "height" in roles or "height" not in sites:
            raise ValueError("Constant height conflicts with declared roles/value")
        height = _number(sites["height"])
    delimiter = _choice(
        sites.get("delimiter", "whitespace"), ("whitespace", ",", ";", "\t")
    )
    duplicate = _choice(sites.get("duplicate_ids", "reject"), ("allow", "reject"))
    bounds = sites.get("longitude_bounds", [-180, 180])
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Expected two longitude bounds in degrees")
    west, east = map(_number, bounds)
    if not 0 < east - west <= 360:
        raise ValueError("Invalid longitude bounds")

    output = _table(
        config["output"],
        ("path", "quantities"),
        ("potential_unit", "acceleration_unit"),
    )
    quantities = output["quantities"]
    if (
        not isinstance(quantities, list)
        or not quantities
        or any(not isinstance(q, str) for q in quantities)
        or len(quantities) != len(set(quantities))
        or set(quantities) - {"potential", "gradient", "inward", "magnitude"}
    ):
        raise ValueError("Invalid ordered physical quantities")
    potential = "potential" in quantities
    acceleration = bool(set(quantities) - {"potential"})
    if potential != ("potential_unit" in output) or acceleration != (
        "acceleration_unit" in output
    ):
        raise ValueError("Output units must match requested quantities")
    pu = _choice(output["potential_unit"], ("m^2/s^2",)) if potential else None
    au = (
        _choice(output["acceleration_unit"], ("m/s^2", "mGal"))
        if acceleration
        else None
    )
    model_path, site_path, destination = (
        _path(item["path"], path.parent) for item in (model, sites, output)
    )
    _distinct((path, model_path, site_path, destination))
    if (path.parent / output["path"]).is_symlink():
        raise ValueError("Output path is a symlink")
    ref = None
    if "reference" in config:
        reference = _table(
            config["reference"],
            ("ellipsoid", "frame", "epoch_jd", "epoch_scale", "tide_system"),
        )
        frame = reference["frame"]
        if not isinstance(frame, str) or not frame.strip() or frame != frame.strip():
            raise ValueError("Expected an explicit body-fixed frame")
        ref = _ReferenceConfig(
            _choice(reference["ellipsoid"], ("GRS80", "WGS84")),
            frame,
            _number(reference["epoch_jd"]),
            _choice(reference["epoch_scale"], ("tt", "tai", "utc", "ut1")),
            _choice(reference["tide_system"], ("zero-tide", "mean-tide", "tide-free")),
        )
    return _SiteConfig(
        model_path,
        member,
        checksum,
        degree,
        site_path,
        tuple(roles),
        angle,
        height_unit,
        height,
        delimiter,
        (west, east),
        duplicate,
        tuple(quantities),
        pu,
        au,
        destination,
        name,
        ref,
    )
