"""Scheduled probes of public gravity sources and original dataset editions."""

import json
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlsplit

import check_data
from thegeodesy.data import probes
from thegeodesy.data.monitoring import Resource

PROJECT = "pygeoid"

# The order follows each collection's public source list. CI pins that list
# separately so a reorder cannot silently move a probe to another provider.
_PAGES = {
    "icgem": (("icgem.static", "EGM96.gfc"),),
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
    "icgem.egm96": (21, 65339),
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
# Keep the public DOI as the dataset identifier. Check GSI's HTTPS
# landing page directly and require an independent JaLC registration.
_GSI_PAGES = {
    "Japan": "https://web1.gsi.go.jp/buturisokuchi/GSI_GRAV_2026_001.html",
    "japan.airborne": "https://web1.gsi.go.jp/buturisokuchi/GSI_GRAV_2026_002.html",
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
    if sum(d.file.size for d in entries) > check_data._TRANSFER_LIMIT:
        raise ValueError("Review the gravity data transfer budget")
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
        )
        for key, (provider, reason) in _PENDING.items()
    }
    for key, (url, _) in _pages():
        if key in resources or key in ids:
            raise ValueError("Duplicate discovery or dataset identifier")
        page = _GSI_PAGES.get(key, url)
        adapter = "icgem-1" if key == "icgem.static" else "regional-2"
        details = {}
        if key in _GSI_PAGES:
            if url != "https://doi.org/" + _METADATA[key].split("/dois/")[1]:
                raise ValueError("GSI DOI and JaLC registration differ")
            adapter = "gsi-1"
            details = dict(doi=url, title=_JAPAN[key])
        resources[key] = Resource(
            project=PROJECT,
            adapter=adapter,
            capability="discovery",
            url=page,
            reason="Catalogue route only",
            provider=urlsplit(page).hostname,
            edition="discovery",
            access="public",
            metadata=_METADATA.get(key),
            budget_bytes=_PAGE_LIMIT
            * (2 if key in _METADATA or key == "icgem.static" else 1),
            **details,
        )
    for d in entries:
        f = d.file
        if f.id in resources:
            raise ValueError("A selected file cannot also be pending")
        resources[f.id] = Resource(
            project=PROJECT,
            adapter="icgem-1" if d.collection == "icgem" else "regional-2",
            url=f.url,
            capability="global" if d.collection == "icgem" else "regional",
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


def diagnostic_inventories():
    """Separate future editions from the registered inputs for source checks."""
    selected = inventory()
    pending = {}
    for key in _PENDING:
        item = selected[key]
        # Never suppress a selected manual edition or an overdue level gate.
        if (
            item["edition"] != "pending"
            or item["access"] != "manual"
            or item["capability"] != "manual"
            or item["url"] is not None
            or item["sha256"] is not None
            or "L5" in item["required"]["candidate"]
        ):
            raise ValueError(f"Review the edition and access policy for {key}")
        pending[key] = selected.pop(key)
    return selected, pending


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
        # JaLC redirects the DOI separator to a twice-encoded slash.
        encoded = url.replace("10.57499/", "10.57499%252F")
        if final.geturl() not in (url, encoded):
            raise PermissionError("Unexpected JaLC registration redirect")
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
    page = _GSI_PAGES.get(key, url)
    final, sample = _request(page)
    if key in _GSI_PAGES:
        if final.geturl() != page:
            raise PermissionError("Unexpected GSI landing page redirect")
        links = _Links(page)
        links.feed(sample.decode("utf-8"))
        links.close()
        if url not in links.urls or _JAPAN[key].encode() not in sample:
            raise RuntimeError("Unexpected GSI dataset or DOI link")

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
    "icgem.egm96": dict(
        name="EGM96",
        degree=360,
        tide="tide-free",
        gm=398600441500000.0,
        radius=6378136.3,
        c20=-0.484165371736e-3,
        s360=-0.830224945525e-10,
        sigma_c20=0.35610635e-10,
    ),
    "colorado.land": dict(gravity_mGal=979220.342, groups=137, unknown_years=32042),
    "colorado.ms05": dict(gravity_mGal=978431.7755, groups=56),
    "colorado.refb": dict(
        c00=0.0, c20=-0.484169455272e-3, s2190_1099=-0.227465233530e-20, degree=2190
    ),
    "colorado.gpsbm": dict(groups=509, height_difference_m=-21.178),
    "auvergne.gravity": dict(west_deg=-1.0011472, gravity_m_s2=9.80457849),
}


def _records(key, path):
    from pygeoid.io.regional import inspect_records

    if key == "icgem.egm96":
        from pygeoid import u
        from pygeoid.io import read_icgem

        model = read_icgem(path, zero_degrees=(1,))
        fields = dict(
            name=model.name,
            degree=model.degree,
            tide=model.tide_system,
            gm=float(model.gm.m_as(u.m**3 / u.s**2)),
            radius=float(model.radius.m_as(u.m)),
            c20=float(model.coefficients.cosine[3]),
            s360=float(model.coefficients.sine[-1]),
            sigma_c20=float(model.errors["formal"].cosine[3]),
            records=len(model.coefficients.cosine) - 2,
        )
    else:
        fields = inspect_records(key, path)
    if fields["records"] != _RECORDS[key][1]:
        raise ValueError("Unexpected number of provider records")
    return fields


def _sample(key, data):
    # Published precision is preserved in strings. Compare original fields
    # without converting coordinates, interpreting gravity or reducing heights.
    lines = data.splitlines()
    try:
        if key == "icgem.egm96":
            return (
                b"modelname                   EGM96" in data
                and b"0.3986004415E+15" in data
                and b"-0.484165371736e-03" in data
            )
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


class _Links(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.urls = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a" and (href := dict(attrs).get("href")):
            self.urls.add(urljoin(self.page, href))


def probe(key, mode):
    """Check one fixed catalogue entry, leaving user caches untouched."""
    from pygeoid.io import datasets

    if mode not in {"daily", "weekly", "monthly", "candidate"}:
        raise ValueError("Unknown monitoring cadence")
    if key in _PENDING:
        return {"levels": {}, "status": "manual"}
    pages = dict(_pages())
    if key == "icgem.static":
        page, _ = pages[key]
        endpoint, html = probes.discover(
            page, project="PyGeoid", max_bytes=2 * _PAGE_LIMIT - 1, complete=True
        )
        links = _Links(page)
        links.feed(html.decode("utf-8"))
        links.close()
        if endpoint != page or datasets("icgem")[0].file.url not in links.urls:
            raise RuntimeError("ICGEM catalogue link changed")
        return dict(
            levels={"L1": "passed", "L2": "passed"}, metrics={"sample_bytes": len(html)}
        )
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
