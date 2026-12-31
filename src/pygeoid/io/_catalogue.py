"""Offline gravity catalogue and explicit acquisition of original files."""

import errno
import os
import stat
from collections.abc import Mapping, Set
from dataclasses import dataclass
from pathlib import Path

from thegeodesy.data import DatasetFile, DatasetManifest


@dataclass(frozen=True, slots=True)
class Collection:
    """Scientific collection, provider references and outstanding inputs.

    A collection can be listed before individual files are qualified.
    Only entries returned by `datasets` have pinned byte identities.
    """

    id: str
    title: str
    sources: tuple[str, ...]
    pending: str


@dataclass(frozen=True, slots=True)
class Dataset:
    """Original file, scientific role and attribution for a fixed edition.

    The `file` descriptor carries the stable ID, edition, relative cache
    name, byte count, SHA-256 and original URL. `checked` dates the
    provider transfer in UTC. A digest identifies the downloaded edition.
    It implies neither an independent scientific control nor permission
    to redistribute the data. Unspecified conventions remain unknown.
    """

    collection: str
    file: DatasetFile
    role: str
    description: str
    provider: str
    citation: str
    terms: str
    digest_source: str
    checked: str

    def verify_local(self, path):
        """Verify an existing original file under any local name, offline.

        Return its absolute Path. Size or digest mismatches raise ValueError.
        Missing files raise FileNotFoundError. No bytes are changed.
        """
        return self.file.verify_path(path)


@dataclass(frozen=True, slots=True)
class VerifiedDataset:
    """The selected catalogue entry and the verified path of its original bytes."""

    dataset: Dataset
    path: Path


@dataclass(frozen=True, slots=True)
class DatasetStatus:
    """Offline inspection result for one catalogue original.

    Attributes
    ----------
    id, edition : str
        Dataset ID and edition from the selection.
    citation : str
        Catalogue citation for this edition, even when the file is absent.
    outcome : str
        ``verified`` for matching bytes, ``missing`` for an absent original,
        ``mismatch`` for a different size or SHA-256, ``unreadable`` for an
        I/O failure or ``unsafe`` for a disallowed cache path.
    reason : str
        What matched or how to address the failure.
    """

    id: str
    edition: str
    citation: str
    outcome: str
    reason: str


_NGS = "https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/"
_ISG = "https://www.isgeoid.polimi.it/Projects/Auvergne_test.html"
_FRANCE = "https://www.isgeoid.polimi.it/Geoid/Europe/France/public/"
_COLLECTIONS = (
    Collection(
        "colorado",
        "Colorado 1 cm geoid experiment",
        (_NGS, _NGS + "readme.pdf"),
        "Terrain tiles, GSVS17 validation and published comparison grids.",
    ),
    Collection(
        "auvergne",
        "Auvergne geoid test",
        (_ISG,),
        "GPS_LEV.PTS and H_MSL_CGIAR_V3.DTM. Consult CIAT terms for terrain.",
    ),
    Collection(
        "australia",
        "Australian gravity surveys",
        (
            "https://www.ga.gov.au/about/projects/resources/geophysical-acquisition-and-processing/gravity",
            "https://github.com/icsm-au/Gravity_field_model_test_data",
        ),
        "Geoscience Australia surveys and ICSM controls require edition selection.",
    ),
    Collection(
        "new-zealand",
        "New Zealand gravity surveys",
        (
            "https://doi.org/10.21420/DRDW-VC72",
            "https://data.linz.govt.nz/layer/53531-nz-airborne-gravity-flight-lines-at-elevation-2013-2014/",
        ),
        "GNS Science, LINZ and marine survey inputs require edition selection.",
    ),
    Collection(
        "japan",
        "Japanese land and airborne gravity",
        (
            "https://doi.org/10.57499/GSI_GRAV_2026_001",
            "https://doi.org/10.57499/GSI_GRAV_2026_002",
        ),
        "Check GSI access conditions and select land and airborne releases.",
    ),
    Collection(
        "lake-superior",
        "Lake Superior gravity and bathymetry",
        (
            "https://doi.org/10.5066/F7F18X8S",
            "https://www.ncei.noaa.gov/products/great-lakes-bathymetry",
        ),
        "USGS station files and NOAA bathymetry require edition selection.",
    ),
    Collection(
        "icgem",
        "Static global Earth gravity fields",
        ("https://icgem.gfz.de/tom_longtime",),
        "Only the listed static editions have verified file identities.",
    ),
)


def _colorado(key, edition, name, size, digest, role, description):
    return Dataset(
        "colorado",
        DatasetFile(
            "colorado." + key,
            edition,
            f"colorado/{edition}/{name}",
            size,
            digest,
            _NGS + name,
        ),
        role,
        description,
        "NOAA National Geodetic Survey",
        "NGS, Colorado 1 cm Geoid Experiment, " + _NGS,
        "Public research input. Consult the NGS experiment page before reuse.",
        "Reference file SHA-256 matched a fresh NGS transfer.",
        "2026-12-28",
    )


_RETAINED_COLORADO = (
    _colorado(
        "land",
        "ngs-2021",
        "Colorado_gravity_data.dat",
        3143821,
        "d1013c51dc0d9454e9ed2afa936bed249c425a447ef46c0694f912fdb34d0b96",
        "survey",
        "Terrestrial gravity, 59,303 points. Check the gravity column "
        "convention before reduction. The NGS notes also describe anomalies.",
    ),
    _colorado(
        "ms05",
        "median-debiased-1hz",
        "GRAVD_ms05_median_debiased_1hz.txt",
        20459598,
        "08e60788a425d6937d3eb27e370ff61967ea4e58c285d644c82f99b15e904815",
        "survey",
        "GRAV-D MS05 airborne observations at 1 Hz. Preserve line endings.",
    ),
    _colorado(
        "refb",
        "v050317a",
        "Cnm_refB_v050317a_s2-2190zt_4",
        132073480,
        "318feb7f10f855fdb8dca31e06cff69791d1fc7be2211c1d478eb3cffbdcba05",
        "reference",
        "Headerless RefB coefficients, degrees 2 to 2190. No monopole.",
    ),
    _colorado(
        "gpsbm",
        "v2.2",
        "Colorado_GPSBM_v2.2_08Feb18.txt",
        36472,
        "d0a1c04d8c66e81d10925239f6dac3935ccb8510232cdf3f78fb52311060dd15",
        "comparison",
        "509 historical GPS/levelling marks, IGS08 and NAVD88 heights. "
        "Distinct from the GSVS17 profile.",
    ),
)

_DATASETS = (
    *_RETAINED_COLORADO,
    Dataset(
        "auvergne",
        DatasetFile(
            "auvergne.gravity",
            "v3",
            "auvergne/v3/GRAVI_V3.PTS",
            19764729,
            "26a4c3ad8bc3e222b2ae1c75c4c37027de629fef1abb8a195317d814d65a6fb9",
            _FRANCE + "GRAVI_V3.PTS",
        ),
        "survey",
        "244,009 BGI gravity points. RGF93/ETRS89 coordinates, IGSN71 gravity "
        "in m/s² and free-air anomalies in mGal. "
        "Westernmost longitude is -1.0011472 degrees. Preserve CRLF bytes.",
        "IGN France via the International Service for the Geoid",
        "IGN, Auvergne Test, gravity points, " + _ISG,
        "Public test data. Consult IGN, BGI and ISG for reuse and redistribution.",
        "SHA-256 computed from the ISG download. No provider checksum asserted.",
        "2026-12-28",
    ),
    Dataset(
        "icgem",
        DatasetFile(
            "icgem.egm96",
            "icgem-1996",
            "icgem/1996/EGM96.gfc",
            5_620_000,
            "5247a9e9c316dd2c8f8fd491d53be0e163cb5cb3676b021754240cc9e44cb43b",
            "https://icgem.gfz.de/getmodel/gfc/"
            "971b0a3b49a497910aad23cd85e066d4cd9af0aeafe7ce6301a696bed8570be3/"
            "EGM96.gfc",
        ),
        "gravity model",
        "EGM96 through degree 360. Tide-free with formal errors. "
        "Read with read_icgem(path, zero_degrees=(1,)) for geocentric degree one.",
        "International Centre for Global Earth Models (ICGEM), GFZ",
        "Lemoine et al. (1998), NASA/TP-1998-206861, EGM96.",
        "Consult the original authors and ICGEM before redistribution.",
        "SHA-256 calculated from the downloaded file. The URL is an identifier.",
        "2026-12-28",
    ),
)


def collections():
    """Return regional and global model collections without network access."""
    return _COLLECTIONS


def datasets(collection=None, *, provider=None):
    """Return pinned Dataset entries in catalogue order without accessing files.

    Parameters
    ----------
    collection : str, optional
        Collection ID from `collections`. Omit for all collections, including
        the global ICGEM models.
    provider : str, optional
        Exact value of `Dataset.provider`. Omit for all providers.

    Returns
    -------
    tuple of Dataset
        Entries matching both filters. The tuple is empty if the collection
        has no pinned files or the selected provider supplies none of them.

    Raises
    ------
    KeyError
        If either filter is unknown to the catalogue.

    Examples
    --------
    >>> from pygeoid.io import datasets
    >>> [d.file.id for d in datasets("auvergne")]
    ['auvergne.gravity']
    >>> provider = datasets("colorado")[0].provider
    >>> [d.file.id for d in datasets(provider=provider)]
    ['colorado.land', 'colorado.ms05', 'colorado.refb', 'colorado.gpsbm']
    >>> datasets("auvergne", provider=provider)
    ()
    """
    if collection is None and provider is None:
        return _DATASETS
    if collection is not None and collection not in {c.id for c in _COLLECTIONS}:
        error = KeyError(collection)
        error.add_note("Unknown collection. Use an ID from collections().")
        raise error
    if provider is not None and provider not in {d.provider for d in _DATASETS}:
        raise KeyError(f"Unknown provider {provider!r}. Use a Dataset.provider value.")
    return tuple(
        d
        for d in _DATASETS
        if (collection is None or d.collection == collection)
        and (provider is None or d.provider == provider)
    )


def _selection(selection):
    if isinstance(selection, str | Mapping | Set):
        raise TypeError("Supply ordered (dataset ID, edition) pairs")
    index = {(d.file.id, d.file.edition): d for d in datasets()}
    chosen = []
    for key in selection:
        if not isinstance(key, tuple) or len(key) != 2 or key not in index:
            raise KeyError(f"Unknown dataset or edition {key!r}")
        chosen.append(index[key])
    return tuple(chosen), DatasetManifest(tuple(d.file for d in chosen))


def _root_has_link_loop(root):
    # A missing component can precede a loop (missing/../loop). Conversely,
    # normalising a path first can hide a loop (loop/..).
    try:
        if hasattr(os.path, "ALLOW_MISSING"):
            os.path.realpath(root, strict=os.path.ALLOW_MISSING)
        else:
            # Older Python maintenance releases lack ALLOW_MISSING.
            try:
                root.resolve(strict=True)
            except FileNotFoundError:
                root.resolve().resolve(strict=True)
    except RuntimeError:  # Python 3.12
        return True
    except OSError as error:
        # Let the verifier handle missing and inaccessible roots as usual.
        return error.errno == errno.ELOOP
    return False


def _inspect_file(file, root):
    try:
        file.verify(root)
    except (ValueError, FileNotFoundError) as error:
        # The verifier rejects links and byte mismatches alike. On failure,
        # lstat also surfaces access errors that Path.exists() can suppress.
        # Match DatasetFile.verify's root even for paths like absent/..
        # without resolving any links in the managed filename.
        path = Path(root).resolve()
        *parents, name = Path(file.filename).parts
        for part in parents:
            path /= part
            if not stat.S_ISDIR(path.lstat().st_mode) or path.is_junction():
                return "unsafe", f"Use a directory without links for {part!r}."
        if not stat.S_ISREG((path / name).lstat().st_mode):
            return "unsafe", f"Supply {file.filename} as a regular file without links."
        if isinstance(error, FileNotFoundError):
            raise
        return "mismatch", f"{error}. Restore the original bytes for {file.edition}."
    return "verified", f"{file.filename} matches the catalogue size and SHA-256."


def inspect_datasets(selection, *, root):
    """Check each selected original offline without changing the cache.

    Parameters
    ----------
    selection : iterable of (str, str)
        One or more distinct (dataset ID, edition) pairs from `datasets`.
        The entire selection is validated before any files are checked.
    root : path-like
        Cache root. An absent root stays absent. No files are downloaded,
        repaired or renamed. A symbolic link loop in the cache root makes
        every selected path ``unsafe``.

    Returns
    -------
    tuple of DatasetStatus
        One result per pair in selection order, including failures. Only
        ``verified`` confirms the original byte count and SHA-256. Use
        `verify_datasets` to require all files or `Dataset.verify_local`
        to check a renamed original outside the cache layout.

    Raises
    ------
    KeyError
        If a dataset ID or edition is unknown.
    TypeError, ValueError
        If the selection is unordered, empty or contains repeated IDs.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io import datasets, inspect_datasets
    >>> entry = datasets("colorado")[0]
    >>> key = (entry.file.id, entry.file.edition)
    >>> with TemporaryDirectory() as root:
    ...     (result,) = inspect_datasets([key], root=root)
    >>> result.id, result.outcome
    ('colorado.land', 'missing')
    """
    chosen, _ = _selection(selection)
    if _root_has_link_loop(Path(root)):
        reason = "Choose a cache root without circular symbolic links."
        return tuple(
            DatasetStatus(d.file.id, d.file.edition, d.citation, "unsafe", reason)
            for d in chosen
        )

    results = []
    for entry in chosen:
        file = entry.file
        try:
            outcome, reason = _inspect_file(file, root)
        except FileNotFoundError:
            outcome = "missing"
            reason = f"Supply {file.filename} under the cache root."
        except NotADirectoryError:
            outcome = "unsafe"
            reason = f"Check the cache root and parent directories of {file.filename}."
        except OSError as error:
            outcome = "unreadable"
            reason = f"Check read access to {file.filename} ({error})."
        results.append(
            DatasetStatus(file.id, file.edition, entry.citation, outcome, reason)
        )
    return tuple(results)


def verify_datasets(selection, *, root):
    """Verify selected originals under a local catalogue root offline.

    Supply ordered (dataset ID, edition) pairs as for `fetch_datasets`.
    Returns a tuple of VerifiedDataset objects. An incomplete or altered
    file raises FileNotFoundError or ValueError. Use `Dataset.verify_local`
    to check a supplied file outside the catalogue layout.
    """
    chosen, manifest = _selection(selection)
    paths = manifest.verify(root)
    return tuple(VerifiedDataset(d, paths[d.file.id]) for d in chosen)


def fetch_datasets(selection, *, root, downloader=None):
    """Retrieve selected gravity inputs and return verified files in order.

    Parameters
    ----------
    selection : iterable of (str, str)
        One or more distinct (dataset ID, edition) pairs from `datasets`.
        The entire selection is checked before the first transfer.
    root : path-like
        Cache root. Each file has an edition-specific relative path.
    downloader : callable, optional
        Pooch-compatible transport. By default use the HTTPS provider URL.

    Returns
    -------
    tuple of VerifiedDataset
        Paths and catalogue metadata. A verified cache hit works offline.

    Raises
    ------
    KeyError, TypeError, ValueError
        For unknown or repeated inputs, unsupported transfers or changed
        local files. Inspect the provider citation and verify original
        bytes locally if the published edition has changed.
    ImportError, OSError
        Install the fetch extra for missing files. A failed transfer
        leaves completed files intact and publishes no partial file.

    Examples
    --------
    >>> from pygeoid.io import datasets
    >>> entry = datasets("colorado")[0]
    >>> key = (entry.file.id, entry.file.edition)
    >>> key
    ('colorado.land', 'ngs-2021')
    >>> egm, = datasets("icgem")
    >>> (egm.file.id, egm.file.edition)
    ('icgem.egm96', 'icgem-1996')
    """
    chosen, manifest = _selection(selection)
    if any(f.url is None for f in manifest.entries):
        raise ValueError("Supply local files for entries without public downloads")
    return tuple(
        VerifiedDataset(d, d.file.fetch(root, downloader=downloader)) for d in chosen
    )
