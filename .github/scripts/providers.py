"""Scheduled probes of public regional sources and original dataset editions."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from math import ceil
from pathlib import PurePosixPath
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import check_data

PROJECT = "pygeoid"

# The order follows each collection's public source list. CI pins that list
# separately so a reorder cannot silently move a probe to another provider.
_PAGES = {
    "colorado": (
        ("colorado.experiment", "Colorado 1 cm"),
        ("colorado.readme", "%PDF-"),
    ),
    "auvergne": (("auvergne.experiment", "Auvergne"),),
    "australia": (
        ("Australia", "gravity"),
        ("australia.icsm", "Gravity_field_model_test_data"),
    ),
    "new-zealand": (("New-Zealand", "gravity"), ("new-zealand.linz", "53531")),
    "japan": (("Japan", "2026_001"), ("japan.airborne", "2026_002")),
    "lake-superior": (("Lake-Superior", "gravity"), ("lake-superior.noaa", "bathymet")),
}
# An unselected edition or a restricted input must remain visible. Checking
# the parent page cannot establish that an individual file is available.
_PENDING = {
    "GRAV-D": ("NOAA NGS", "Select individual GRAV-D surveys beyond MS05"),
    "NGS-grid": ("NOAA NGS", "Select a regional comparison grid and edition"),
    "GPS_LEV.PTS": ("IGN via ISG", "Review levelling edition and permissions"),
    "H_MSL_CGIAR_V3.DTM": ("IGN via ISG", "Review CIAT terrain conditions"),
    "marine": ("New Zealand", "Identify authorised marine survey tracks"),
    "terrain": ("Regional", "Select a terrain edition and check its licence"),
}
# Expected records excluding headers. A structural check of an original file
# cannot certify its scientific interpretation.
_RECORDS = {
    "colorado.land": (0, 59303),
    "colorado.ms05": (1, 283716),
    "colorado.refb": (0, 2401336),
    "colorado.gpsbm": (1, 509),
    "auvergne.gravity": (0, 244009),
}
_PAGE_LIMIT = 262144


def _pages():
    from pygeoid.io import collections

    regions = collections()
    if {r.id for r in regions} != _PAGES.keys():
        raise ValueError("Review regional coverage")
    for region in regions:
        for (key, marker), url in zip(_PAGES[region.id], region.sources, strict=True):
            if urlsplit(url).scheme != "https":
                raise ValueError("Review the regional source")
            yield key, (url, marker)


def inventory():
    """Reconcile the dispatch identifiers with all registered pages and files."""
    from pygeoid.io import datasets

    entries = datasets()
    ids = {d.file.id for d in entries}
    if (
        len(ids) != len(entries)
        or ids != check_data._PREFIX.keys()
        or ids != _RECORDS.keys()
    ):
        raise ValueError("Review the sample and row controls for every edition")
    if sum(d.file.size for d in entries) > 180_000_000:
        raise ValueError("Review the regional transfer budget")
    resources = {
        key: dict(provider=provider, edition="pending", access="manual", reason=reason)
        for key, (provider, reason) in _PENDING.items()
    }
    for key, (url, _) in _pages():
        resources[key] = dict(
            provider=urlsplit(url).hostname,
            edition="discovery",
            access="public",
            url_sha256=sha256(url.encode()).hexdigest(),
            budget_bytes=_PAGE_LIMIT,
        )
    for d in entries:
        f = d.file
        resources[f.id] = dict(
            provider=d.provider,
            edition=f.edition,
            access="public",
            resource=PurePosixPath(f.filename).name,
            sha256=f.sha256,
            size=f.size,
            budget_bytes=f.size + 1,
        )
    return resources


def _discovery(url, marker):
    """Prove access to a recognisable page or companion without caching it."""
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with urlopen(request, timeout=20) as response:
        final = urlsplit(response.geturl())
        if response.status != 200 or final.scheme != "https":
            raise ValueError("Unexpected discovery response")
        sample = response.read(_PAGE_LIMIT)
    body = sample.lower()
    if any(
        k in body
        for k in (
            b'type="password"',
            b"type='password'",
            b"access denied",
            b"just a moment...",
        )
    ):
        raise PermissionError("Access review required")
    if marker == "%PDF-":
        matched = sample.startswith(b"%PDF-")
    else:
        matched = marker.lower().encode() in body
    if (
        not matched
        and marker == "53531"
        and final.hostname == "data.linz.govt.nz"
        and b"linz" in body
        and b"data-service" in body
    ):
        # The client-rendered portal can be reachable without proving layer access.
        return {
            "levels": {"L1": "passed", "L2": "unverified"},
            "metrics": {"sample_bytes": len(sample)},
        }
    if not matched:
        raise RuntimeError("Unexpected discovery page")
    return {
        "levels": {"L1": "passed", "L2": "passed"},
        "metrics": {"sample_bytes": len(sample)},
    }


def _records(key, path):
    header, expected = _RECORDS[key]
    with path.open("rb") as stream:
        if not _sample(key, stream.read(1024)):
            raise RuntimeError("Unexpected provider fields")
        stream.seek(0)
        rows = sum(1 for line in stream if line.strip()) - header
    if rows != expected:
        raise RuntimeError("Unexpected number of provider records")
    return rows


def _sample(key, data):
    # Published precision is preserved in strings. Compare original fields
    # without converting coordinates, interpreting gravity or reducing heights.
    lines = data.splitlines()
    try:
        if key == "colorado.land":
            return lines[0].split()[3] == b"979220.342"
        if key == "colorado.ms05":
            return lines[1].split(b",")[6].strip() == b"978431.7755"
        if key == "colorado.refb":
            return lines[3].split()[:3] == [b"2", b"0", b"-0.484169455272D-03"]
        if key == "colorado.gpsbm":
            return lines[1].split(b",")[3:5] == [b"1800.501", b"1821.679"]
        if key == "auvergne.gravity":
            return b"\r\n" in data and bool(lines[0].strip())
    except IndexError:
        return False
    raise ValueError("Missing sample control")


def _probe(key, mode):
    """Check one fixed catalogue entry, leaving user caches untouched."""
    from pygeoid.io import datasets

    if mode not in {"daily", "weekly", "monthly", "candidate"}:
        raise ValueError("Unknown monitoring cadence")
    if key in _PENDING:
        return {"levels": {}, "status": "manual"}
    pages = dict(_pages())
    if key in pages:
        return _discovery(*pages[key])
    item = {d.file.id: d for d in datasets()}[key]
    full = mode in {"monthly", "candidate"}
    metrics = {}
    if full:
        rows = check_data.check(item, True, inspect=lambda path: _records(key, path))
        metrics.update(records=rows, bytes=item.file.size)
    else:
        sample = check_data.check(item, False)
        if mode == "weekly" and not _sample(key, sample):
            raise RuntimeError("Unexpected provider fields")
        metrics["sample_bytes"] = min(item.file.size, 1024)
    levels = {"L1": "passed", "L2": "passed"}
    if full:
        levels["L3"] = "passed"
    return {"levels": levels, "metrics": metrics}


def probe(key, mode):
    """Preserve access and rate-limit semantics for the retry controller."""
    try:
        return _probe(key, mode)
    except HTTPError as error:
        error.close()
        if error.code in {401, 403, 407, 451}:
            raise PermissionError("Access review required") from None
        if error.code in {404, 410}:
            raise RuntimeError("Resource missing") from None
        retry = (error.headers or {}).get("Retry-After")
        if retry:
            try:
                wait = int(retry)
            except ValueError:
                try:
                    when = parsedate_to_datetime(retry)
                    wait = ceil((when - datetime.now(UTC)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    raise RuntimeError("Invalid Retry-After header") from None
            error.retry_after = max(0, wait)
        raise
