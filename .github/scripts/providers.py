"""Scheduled probes of public regional sources and original dataset editions."""

import json
import ssl
from pathlib import PurePosixPath
from urllib.error import URLError
from urllib.parse import urlsplit

import check_data
from thegeodesy.data import probes
from thegeodesy.data.monitoring import Resource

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
        ("Australia", "Gravity Project"),
        ("australia.icsm", "Gravity_field_model_test_data"),
    ),
    "new-zealand": (
        ("New-Zealand", "GNS Science Dataset Catalogue"),
        ("new-zealand.linz", "LINZ Data Service"),
    ),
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
_GNS_ID = "D4AA56B8-8DBD-4EC6-A292-7F90D55E751D"
_METADATA = {
    "New-Zealand": f"https://data.gns.cri.nz/metadata/srv/api/records/{_GNS_ID}/formatters/xml",
    "new-zealand.linz": "https://data.linz.govt.nz/services/api/v1/layers/53531/",
    "Japan": "https://api.japanlinkcenter.org/dois/10.57499/GSI_GRAV_2026_001",
    "japan.airborne": "https://api.japanlinkcenter.org/dois/10.57499/GSI_GRAV_2026_002",
}
_JAPAN = {
    "Japan": "JGSN2016 Land Gravity Data",
    "japan.airborne": "Airborne Gravity Data",
}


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
        key: Resource(
            project=PROJECT,
            adapter="regional-2",
            provider=provider,
            edition="pending",
            access="manual",
            capability="manual",
            budget_bytes=0,
            reason=reason,
            gates=((4, 5),),
        )
        for key, (provider, reason) in _PENDING.items()
    }
    for key, (url, _) in _pages():
        resources[key] = Resource(
            project=PROJECT,
            adapter="regional-2",
            capability="discovery",
            url=url,
            reason="Catalogue route only",
            provider=urlsplit(url).hostname,
            edition="discovery",
            access="public",
            metadata=_METADATA.get(key),
            budget_bytes=_PAGE_LIMIT * (2 if key in _METADATA else 1),
        )
    for d in entries:
        f = d.file
        resources[f.id] = Resource(
            project=PROJECT,
            adapter="regional-2",
            url=f.url,
            capability="regional",
            controls=dict(_CONTROLS[f.id], records=_RECORDS[f.id][1]),
            full=5,
            provider=d.provider,
            edition=f.edition,
            access="public",
            resource=PurePosixPath(f.filename).name,
            sha256=f.sha256,
            size_bytes=f.size,
            budget_bytes=f.size + 1,
        )
    return resources


def _request(url):
    endpoint, sample = probes.discover(url, project="PyGeoid", max_bytes=_PAGE_LIMIT)
    final = urlsplit(endpoint)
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
    return final, sample


def _metadata(key):
    url = _METADATA[key]
    final, sample = _request(url)
    if final.hostname != urlsplit(url).hostname:
        raise PermissionError("Unexpected metadata redirect")
    if key == "New-Zealand":
        if not all(
            word in sample
            for word in (
                _GNS_ID.encode(),
                b"Gravity Survey Data",
                b"10.21420/DRDW-VC72",
            )
        ):
            raise RuntimeError("Unexpected GNS record")
    elif key == "new-zealand.linz":
        layer = json.loads(sample)
        fields = {f["name"] for f in layer["data"]["fields"]}
        if (
            layer["id"] != 53531
            or layer["type"] != "layer"
            or layer["title"]
            != "NZ Airborne Gravity Flight Lines at Elevation (2013-2014)"
            or layer["data"]["feature_count"] != 947685
            or not {
                "Line_Id",
                "UTC_Time",
                "UTC_Date",
                "Relative_Gravity",
                "Ellipsoidal_Height",
            }
            <= fields
        ):
            raise RuntimeError("Unexpected LINZ layer")
    else:
        record = json.loads(sample)["data"]
        if (
            record["siteId"] != "SI/GSI"
            or record["doi"] != url.split("/dois/")[1]
            or _JAPAN[key] not in {v["title"] for v in record["title_list"]}
        ):
            raise RuntimeError("Unexpected JaLC registration")
    return len(sample)


def _discovery(key, url, marker):
    """Verify a catalogue route and bind dynamic portals to dataset metadata."""
    try:
        final, sample = _request(url)
    except URLError as error:
        # A verified DOI record cannot establish access to the GSI server.
        if (
            key not in _JAPAN
            or not isinstance(error.reason, ssl.SSLError)
            or getattr(error.reason, "reason", None)
            != "UNSAFE_LEGACY_RENEGOTIATION_DISABLED"
        ):
            raise
        return {
            "status": "access",
            "levels": {"L1": "failed", "L2": "untested"},
            "metrics": {
                "primary": "tls_incompatible",
                "registry": "JaLC",
                "metadata_bytes": _metadata(key),
            },
        }
    matched = (
        sample.startswith(b"%PDF-")
        if marker == "%PDF-"
        else marker.lower().encode() in sample.lower()
    )
    if not matched:
        raise RuntimeError("Unexpected discovery page")
    metrics = {"sample_bytes": len(sample)}
    if key == "New-Zealand" and (
        final.hostname != "data.gns.cri.nz" or _GNS_ID not in final.fragment
    ):
        raise RuntimeError("GNS DOI points to another record")
    if key == "new-zealand.linz" and (
        final.hostname != "data.linz.govt.nz"
        or not final.path.startswith("/layer/53531-")
    ):
        raise RuntimeError("Unexpected LINZ link")
    if key in _METADATA:
        metrics["metadata_bytes"] = _metadata(key)
    return {"levels": {"L1": "passed", "L2": "passed"}, "metrics": metrics}


# Independent field transcriptions from the pinned provider editions.
# Compare at printed precision and keep the height difference signed.
_CONTROLS = {
    "colorado.land": dict(gravity_mGal=979220.342, groups=137, unknown_years=32042),
    "colorado.ms05": dict(gravity_mGal=978431.7755, groups=56),
    "colorado.refb": dict(c20=-0.484169455272e-3, degree=2190),
    "colorado.gpsbm": dict(groups=509, height_difference_m=-21.178),
    "auvergne.gravity": dict(west_deg=-1.0011472, gravity_m_s2=9.80457849),
}


def _records(key, path):
    from pygeoid.io.regional import inspect_records

    fields = inspect_records(key, path)
    if fields["records"] != _RECORDS[key][1]:
        raise ValueError("Unexpected number of provider records")
    return fields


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


def probe(key, mode):
    """Check one fixed catalogue entry, leaving user caches untouched."""
    from pygeoid.io import datasets

    if mode not in {"daily", "weekly", "monthly", "candidate"}:
        raise ValueError("Unknown monitoring cadence")
    if key in _PENDING:
        return {"levels": {}, "status": "manual"}
    pages = dict(_pages())
    if key in pages:
        return _discovery(key, *pages[key])
    item = {d.file.id: d for d in datasets()}[key]
    full = mode in {"monthly", "candidate"}
    metrics = {}
    if full:

        def inspect(path):
            try:
                return _records(key, path)
            except (ValueError, RuntimeError, OSError):
                return None

        fields = check_data.check(item, True, inspect=inspect)
        metrics.update(bytes=item.file.size, sha256=item.file.sha256)
        levels = dict(L1="passed", L2="passed", L3="passed")
        if fields is None:
            return dict(
                levels=dict(levels, L4="failed"), metrics=metrics, status="format"
            )
        metrics.update(fields, control="published_fields")
        levels.update(
            L4="passed",
            L5="passed"
            if all(fields.get(k) == v for k, v in _CONTROLS[key].items())
            else "failed",
        )
        return dict(levels=levels, metrics=metrics)
    else:
        sample = check_data.check(item, False)
        if mode == "weekly" and not _sample(key, sample):
            raise RuntimeError("Unexpected provider fields")
        metrics["sample_bytes"] = min(item.file.size, 1024)
    levels = {"L1": "passed", "L2": "passed"}
    return {"levels": levels, "metrics": metrics}
