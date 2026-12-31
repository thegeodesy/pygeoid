"""Portable declarations for the Colorado comparison in Wang et al. (2021).

The digest is the SHA-256 of the scientific record payload (kind, version
and data), encoded as ASCII JSON with sorted keys, compact separators,
escaped non-ASCII characters and finite numbers. Sequences retain order.
The checksum detects damage. Only independently supplied catalogue entries
can establish which originals to use.

See Wang et al., Table 1, https://doi.org/10.1007/s00190-021-01567-9.
"""

import re
from dataclasses import dataclass, field, fields

import thegeodesy
from thegeodesy.data import DatasetFile, DatasetManifest
from thegeodesy.data.records import load_record, save_record, scientific_record

from pygeoid import __version__

from ._catalogue import Dataset, VerifiedDataset, datasets

_INPUTS = (
    ("colorado.land", "survey"),
    ("colorado.ms05", "survey"),
    ("colorado.refb", "reference"),
    ("colorado.gpsbm", "comparison"),
)
_METADATA = tuple(f.name for f in fields(Dataset) if f.name != "file")
_SUMMARY = ("counts", "height_m", "gravity_mgal", "closed_mgal", "max_abs_change_mgal")
_GRAVITY_ATOL_MGAL = 2e-9
_MIN_THEGEODESY = (0, 0, 20)
_THEGEODESY_REQUIREMENT = "thegeodesy>=" + ".".join(map(str, _MIN_THEGEODESY))


@dataclass(frozen=True, slots=True)
class _ColoradoJob:
    """Fixed Table 1 procedure with a selectable arithmetic tolerance."""

    inputs: tuple[Dataset, ...]
    gravity_atol_mgal: float = _GRAVITY_ATOL_MGAL
    manifest: DatasetManifest = field(init=False)

    def __post_init__(self):
        if not isinstance(self.inputs, tuple) or len(self.inputs) != len(_INPUTS):
            raise ValueError("Expected land, MS05, RefB and GPSBM in order")
        for entry, (key, role) in zip(self.inputs, _INPUTS, strict=True):
            if not isinstance(entry, Dataset) or not isinstance(
                entry.file, DatasetFile
            ):
                raise TypeError(f"Expected a catalogue entry for {key}")
            if (
                entry.file.id != key
                or entry.collection != "colorado"
                or entry.role != role
            ):
                raise ValueError(f"Expected {key} with catalogue role {role}")
            for name in _METADATA:
                value = getattr(entry, name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {key} catalogue field {name}")
            if entry.file.url and "?" in entry.file.url:
                raise ValueError(f"Expected a public source without a query for {key}")

        if type(self.gravity_atol_mgal) is not float or not (
            0 < self.gravity_atol_mgal <= _GRAVITY_ATOL_MGAL
        ):
            raise ValueError("Expected a gravity tolerance in (0, 2e-9] mGal")
        manifest = DatasetManifest(tuple(entry.file for entry in self.inputs))
        object.__setattr__(self, "manifest", manifest)

    def record(self):
        """Return a detached declaration, including all effective defaults."""
        return {
            "schema": "colorado-job/1",
            "operation": "wang-table-1/1",
            "reference": "Wang et al. (2021), Table 1, doi:10.1007/s00190-021-01567-9",
            "software": {
                "python": ">=3.12",
                "packages": (
                    f"pygeoid=={__version__}",
                    _THEGEODESY_REQUIREMENT,
                    "numpy",
                    "scipy",
                ),
            },
            "manifest": self.manifest,
            "catalogue": {
                entry.file.id: {name: getattr(entry, name) for name in _METADATA}
                for entry in self.inputs
            },
            "reduction_inputs": ("colorado.land", "colorado.ms05"),
            "verification_only": ("colorado.refb", "colorado.gpsbm"),
            "work_units": ("land", "ms05", "report"),
            "units": {
                "latitude": "deg",
                "longitude": "deg",
                "height": "m",
                "gravity": "mGal",
            },
            "directions": {
                "latitude": "north",
                "longitude": "east",
                "height": "up",
                "gravity": "down",
            },
            "gravity": "observed minus normal",
            "field": "GRS80",
            "law": "latitude",
            "height_series_order": 2,
            "sensitivity_law": "closed",
            "rows": "all in file order",
            "additional_corrections": (),
            "permanent_tide": None,
            "uncertainty": None,
            "land": {
                "height": "orthometric H above mean sea level",
                "datum": None,
                "frame": None,
                "comparison": "orthometric-proxy",
                "column_4": "observed gravity despite NGS anomaly description",
                "unknown_year": "9999",
            },
            "ms05": {
                "height": "ellipsoidal h",
                "frame": "IGS08",
                "comparison": "disturbance",
                "processing": "maximum median debiasing and 1 Hz resampling by NGS",
                "identity": ("line", "time"),
                "time": "preserve 17-digit YYYYMMDDHHMMSSsss text and gaps",
                "time_scale": None,
            },
            "precision": "float64",
            "limits": {"workers": 1, "concurrent_work_units": 1},
            "statistics": {
                "columns": ("mean", "sd", "rms", "minimum", "maximum"),
                "sd": "population",
                "rms": "uncentred",
                "retain_unrounded": True,
            },
            "tolerances": {
                "gravity_atol_mgal": self.gravity_atol_mgal,
                "height_atol_m": 2e-9,
                "rtol": 0.0,
                "counts_and_decisions": "exact",
                "printed_gravity_digits": 1,
                "printed_height_digits": 0,
            },
            "outputs": {
                "land": _SUMMARY,
                "ms05": _SUMMARY,
                "report": (
                    "differences",
                    "closed_gravity_differences",
                    "matches_expected_comparison",
                ),
            },
        }

    @property
    def digest(self):
        """Return the lower-case SHA-256 of the complete declaration."""
        return scientific_record(self.record())["sha256"]


def _entries(verified):
    if not isinstance(verified, tuple) or not all(
        isinstance(item, VerifiedDataset) for item in verified
    ):
        raise TypeError("Supply a tuple of VerifiedDataset objects")
    return tuple(item.dataset for item in verified)


def prepare_job(verified, *, root):
    """Declare a Table 1 comparison after checking the four originals offline.

    Parameters
    ----------
    verified : tuple of VerifiedDataset
        Independently selected land, MS05, RefB and GPSBM entries from
        `verify_datasets`, in that order. Only the first two supply readings.
    root : path-like
        Local catalogue root containing all four unmodified files.

    Returns
    -------
    _ColoradoJob
        Immutable declaration with a portable manifest and digest. Use
        `dataclasses.replace` to tighten `gravity_atol_mgal` for a new job.
        The default 2e-9 mGal allows for binary64 subtraction near 1e6 mGal
        and rounding of the independent controls. Printed precision is fixed.

    Raises
    ------
    TypeError, ValueError, OSError
        If thegeodesy is incompatible or entries disagree with the catalogue,
        paths or original bytes.

    Examples
    --------
    An incomplete selection cannot start a comparison.

    >>> prepare_job((), root=".")
    Traceback (most recent call last):
    ...
    ValueError: Expected land, MS05, RefB and GPSBM in order
    """
    job = _ColoradoJob(_entries(verified))
    active = datasets("colorado")
    for entry in job.inputs:
        if entry not in active:
            raise ValueError(f"{entry.file.id}: expected the active catalogue entry")
    verify_job(job, verified, root=root)
    return job


def load_job(path):
    """Read a declaration without accessing the catalogue or its originals.

    Parameters
    ----------
    path : path-like
        Local scientific record written by `save_job`.

    Returns
    -------
    _ColoradoJob
        Structurally valid declaration. Call `verify_job` against independently
        resolved entries before using any input.

    Raises
    ------
    ValueError, OSError
        For invalid or unsupported declarations or unreadable files.
    """
    data = load_record(path)
    if not isinstance(data, dict):
        raise ValueError("Expected a Colorado job mapping")
    try:
        manifest = data["manifest"]
        if not isinstance(manifest, DatasetManifest):
            raise ValueError("Expected a Colorado dataset manifest")
        inputs = tuple(
            Dataset(file=file, **data["catalogue"][file.id])
            for file in manifest.entries
        )
        job = _ColoradoJob(inputs, data["tolerances"]["gravity_atol_mgal"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid Colorado job fields") from exc

    # Compare the complete typed record. Python equality conflates True, 1 and 1.0.
    if scientific_record(data)["sha256"] != job.digest:
        raise ValueError("Unsupported Colorado job schema, operation or settings")
    return job


def save_job(path, job):
    """Write a data-only job atomically without replacing earlier evidence.

    Parameters
    ----------
    path : path-like
        New file in an existing local directory.
    job : _ColoradoJob
        Declaration to preserve. Paths to the local root are never stored.

    Raises
    ------
    TypeError, OSError
        For an invalid job, existing destination or file system failure.

    Examples
    --------
    Round-trip a declaration before the originals are available. The
    reopened declaration still needs independent preflight with `verify_job`.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> declaration = _ColoradoJob(datasets("colorado"))
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "table.json"
    ...     save_job(path, declaration)
    ...     loaded = load_job(path)
    >>> loaded.digest == declaration.digest
    True
    """
    if not isinstance(job, _ColoradoJob):
        raise TypeError("Expected a Colorado job")
    save_record(path, job.record())


def _check_thegeodesy_version():
    """Compare normalised PEP 440 metadata with the required final release."""
    version = thegeodesy.__version__
    match = re.fullmatch(
        r"(?:(\d+)!)?(\d+(?:\.\d+)*)"
        r"((?:a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?"
        r"(?:\+[a-z0-9]+(?:\.[a-z0-9]+)*)?",
        version,
    )
    if match:
        epoch, release, pre, post, dev = match.groups()
        numbers = tuple(map(int, release.split(".")))
        minimum = _MIN_THEGEODESY + (0,) * (len(numbers) - len(_MIN_THEGEODESY))
        if int(epoch or 0) or numbers > minimum:
            return
        # At the same release, pre-releases and dev builds precede the
        # final version. Post-releases follow it and local labels do not matter.
        if numbers == minimum and not pre and (post or not dev):
            return
    raise ValueError(f"Expected {_THEGEODESY_REQUIREMENT}, found {version}")


def verify_job(job, verified, *, root):
    """Check the running thegeodesy version and all four originals offline.

    Parameters
    ----------
    job : _ColoradoJob
        Prepared or reopened declaration.
    verified : tuple of VerifiedDataset
        Independently trusted entries in the original order. The caller
        must resolve historical editions independently of the saved job.
    root : path-like
        Current catalogue root. All four paths must match this root exactly.

    Returns
    -------
    dict of str to pathlib.Path
        Reverified absolute paths in manifest order, keyed by dataset ID.

    Raises
    ------
    TypeError, ValueError, OSError
        For an incompatible thegeodesy version, inconsistent entries, unsafe
        paths or missing or altered originals. No file is fetched, decoded
        or changed.

    Examples
    --------
    Even a report-only restart requires all four independent entries.

    >>> job = _ColoradoJob(datasets("colorado"))
    >>> verify_job(job, (), root=".")
    Traceback (most recent call last):
    ...
    ValueError: Expected all four Colorado inputs in order
    """
    if not isinstance(job, _ColoradoJob):
        raise TypeError("Expected a Colorado job")
    entries = _entries(verified)
    if len(entries) != len(job.inputs):
        raise ValueError("Expected all four Colorado inputs in order")
    for expected, actual in zip(job.inputs, entries, strict=True):
        if actual != expected:
            raise ValueError(f"{expected.file.id}: catalogue entry differs from job")

    _check_thegeodesy_version()
    paths = job.manifest.verify(root)
    for item in verified:
        key = item.dataset.file.id
        if item.path != paths[key]:
            raise ValueError(f"{key}: expected the verified path under the given root")
    return paths
