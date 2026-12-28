"""Exercise regional checks without requesting any provider or using a cache."""

import io
import json
import ssl
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_data
import providers
from thegeodesy.data import monitoring as monitor


class Response(io.BytesIO):
    status = 200

    def geturl(self):
        return "https://example.org/endpoint"


@unittest.skipUnless(
    find_spec("thegeodesy") and find_spec("pygeoid"),
    "Run in the regional catalogue environment",
)
class RegionalChecks(unittest.TestCase):
    def test_catalogue_snapshot(self):
        from pygeoid.io import collections, datasets

        resources = providers.inventory()
        # Pin discovery links in catalogue order independently of dispatch IDs.
        urls = [url for region in collections() for url in region.sources]
        self.assertEqual(
            sha256("\n".join(urls).encode()).hexdigest(),
            "17e9fa5d8fe7cf66cefd362349caaf495797a91991dcede9870aafd1e139452d",
        )
        self.assertEqual(
            {
                sha256(r["doi"].encode()).hexdigest()
                if "doi" in r
                else r["endpoint_sha256"]
                for r in resources.values()
                if r["capability"] == "discovery"
            },
            {sha256(url.encode()).hexdigest() for url in urls},
        )
        self.assertEqual(
            {r["resource"] for r in resources.values() if "resource" in r},
            {Path(d.file.filename).name for d in datasets()},
        )
        with patch("pygeoid.io.datasets", return_value=datasets()[:-1]):
            with self.assertRaises(ValueError):
                providers.inventory()

    def test_icgem_discovery(self):
        from urllib.parse import urlsplit

        from pygeoid.io import datasets

        url = "https://icgem.gfz.de/tom_longtime"
        link = urlsplit(datasets("icgem")[0].file.url).path
        with patch.object(providers.probes, "discover") as discover:
            discover.return_value = (url, f'<a href="{link}">gfc</a>'.encode())
            assert providers.probe("icgem.static", "daily")["levels"]["L2"] == "passed"
            discover.return_value = (url, b'<a href="/changed/EGM96.gfc">gfc</a>')
            with self.assertRaises(RuntimeError):
                providers.probe("icgem.static", "weekly")

            for fake in [f'<a data-href="{link}">', f'<!-- <a href="{link}"> -->']:
                discover.return_value = (url, fake.encode())
                with self.assertRaises(RuntimeError):
                    providers.probe("icgem.static", "daily")

    def test_icgem_read_and_controls(self):
        import tarfile
        from tempfile import TemporaryDirectory

        from pygeoid.io import datasets

        key = "icgem.egm96"
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.gfc"
            data = Path(__file__).resolve().parents[3] / "tests/earth/gravity/data"
            with tarfile.open(data / "egm96.gfc.tar.gz") as archive:
                target.write_bytes(archive.extractfile("egm96.gfc").read())
            assert datasets("icgem")[0].verify_local(target) == target
            with patch.object(providers.probes, "verified_file") as fetch:
                fetch.return_value.__enter__.return_value = target
                result = providers.probe(key, "candidate")
                assert result["levels"]["L5"] == "passed"
                with patch.dict(providers._CONTROLS, {key: {"c20": 1}}):
                    assert providers.probe(key, "monthly")["levels"]["L5"] == "failed"
            sample = target.read_bytes()[:1024]
            assert providers._sample(key, sample)
            assert not providers._sample(key, b"missing")

    def test_discovery_and_manual(self):
        with patch("urllib.request.OpenerDirector.open") as fetch:
            self.assertEqual(providers.probe("terrain", "monthly")["status"], "manual")
            fetch.assert_not_called()
            fetch.return_value = Response(b"IGS Auvergne test")
            report = providers.probe("auvergne.experiment", "monthly")
            self.assertEqual(report["levels"], {"L1": "passed", "L2": "passed"})
            fetch.return_value = Response(b"<input type='password'> gravity")
            with self.assertRaises(PermissionError):
                providers.probe("Australia", "daily")
            fetch.return_value = Response(b"<html>download the PDF</html>")
            with self.assertRaises(RuntimeError):
                providers.probe("colorado.readme", "weekly")
            with self.assertRaises(KeyError):
                providers.probe("https://example.org", "daily")

    def test_linz_portal_requires_layer_controls(self):
        key = "new-zealand.linz"
        layer = dict(
            id=53531,
            type="layer",
            title="NZ Airborne Gravity Flight Lines at Elevation (2013-2014)",
            data=dict(
                feature_count=947685,
                fields=[
                    {"name": k}
                    for k in (
                        "Line_Id",
                        "UTC_Time",
                        "UTC_Date",
                        "Relative_Gravity",
                        "Ellipsoidal_Height",
                    )
                ],
            ),
        )
        for count in (947685, 0):
            layer["data"]["feature_count"] = count
            page = Response(b"LINZ Data Service")
            page.geturl = lambda: "https://data.linz.govt.nz/layer/53531-nz/"
            data = Response(json.dumps(layer).encode())
            data.geturl = lambda: providers._METADATA[key]
            with patch(
                "urllib.request.OpenerDirector.open", side_effect=[page, data]
            ) as fetch:
                if count:
                    self.assertEqual(
                        providers.probe(key, "daily")["levels"]["L2"], "passed"
                    )
                    self.assertIn(
                        "PyGeoid", fetch.call_args.args[0].get_header("User-agent")
                    )
                else:
                    with self.assertRaises(RuntimeError):
                        providers.probe(key, "daily")

    def test_gns_identifier(self):
        key = "New-Zealand"
        url = providers._METADATA[key]
        for ident in (providers._GNS_ID, "other"):
            page = Response(b"GNS Science Dataset Catalogue")
            page.geturl = lambda ident=ident: (
                "https://data.gns.cri.nz/catalog#/metadata/" + ident
            )
            data = Response(
                (providers._GNS_ID + " Gravity Survey Data 10.21420/DRDW-VC72").encode()
            )
            data.geturl = lambda: url
            with patch("urllib.request.OpenerDirector.open", side_effect=[page, data]):
                if ident == "other":
                    with self.assertRaises(RuntimeError):
                        providers.probe(key, "weekly")
                else:
                    self.assertEqual(
                        providers.probe(key, "weekly")["levels"]["L2"], "passed"
                    )

    def test_gsi_pages_match_dataset_and_registration(self):
        entries = providers.inventory()
        for key, number, title in (
            ("Japan", "001", "JGSN2016 Land Gravity Data"),
            ("japan.airborne", "002", "Airborne Gravity Data"),
        ):
            name = f"GSI_GRAV_2026_{number}"
            doi = f"10.57499/{name}"
            page = f"https://web1.gsi.go.jp/buturisokuchi/{name}.html"
            registry = f"https://api.japanlinkcenter.org/dois/{doi}"
            link = f"https://doi.org/{doi}"
            item = entries[key]
            self.assertEqual(item["url"], page)
            self.assertEqual(item["provider"], "web1.gsi.go.jp")
            self.assertEqual(item["doi"], link)
            self.assertEqual(item["title"], title)
            self.assertEqual(item["metadata"], registry)
            self.assertEqual(item["endpoint_sha256"], sha256(page.encode()).hexdigest())

            body = f'<td>{title}</td><a href="{link}">{name}</a>'.encode()
            data = dict(siteId="SI/GSI", doi=doi, title_list=[dict(title=title)])

            def check(html=body, record=data, target=page, response_url=registry):
                landing = Response(html)
                landing.geturl = lambda: target
                metadata = Response(json.dumps(dict(data=record)).encode())
                metadata.geturl = lambda: response_url
                with patch(
                    "urllib.request.OpenerDirector.open",
                    side_effect=[landing, metadata],
                ) as get:
                    result = providers.probe(key, "candidate")
                    self.assertEqual(
                        [call.args[0].full_url for call in get.call_args_list],
                        [page, registry],
                    )
                    return result

            for destination in (
                registry,
                registry.replace("10.57499/", "10.57499%252F"),
            ):
                self.assertEqual(
                    check(response_url=destination)["levels"],
                    {"L1": "passed", "L2": "passed"},
                )
            for invalid in (
                body.replace(b"href=", b"data-href="),
                body.replace(link.encode(), (link + "1").encode()),
                body.replace(title.encode(), b"Other"),
            ):
                with self.assertRaises(RuntimeError):
                    check(html=invalid)
            for change in (
                dict(doi=doi + "1"),
                dict(siteId="other"),
                dict(title_list=[]),
            ):
                with self.assertRaises(RuntimeError):
                    check(record=data | change)
            with self.assertRaises(PermissionError):
                check(target=page + "1")
            with self.assertRaises(PermissionError):
                check(response_url=registry + "1")

    def test_japanese_registry_is_only_partial_evidence(self):
        legacy = ssl.SSLError()
        legacy.reason = "UNSAFE_LEGACY_RENEGOTIATION_DISABLED"
        for error in (legacy, ssl.SSLCertVerificationError()):
            with patch(
                "urllib.request.OpenerDirector.open", side_effect=URLError(error)
            ) as get:
                with self.assertRaises(URLError):
                    providers.probe("Japan", "candidate")
                get.assert_called_once()

    def test_access_and_rate_limits(self):
        for code, expected in [(429, HTTPError), (403, PermissionError)]:
            error = HTTPError(
                "https://example.org", code, "ignored", {"Retry-After": "120"}, None
            )
            with patch("urllib.request.OpenerDirector.open", side_effect=error):
                with self.assertRaises(expected):
                    providers.probe("Australia", "daily")
            if code == 429:
                self.assertIsNone(monitor.delay(error, 1))

    def test_weekly_samples(self):
        for data, valid in [(b"1 2 0 979220.342\n", True), (b"bad sample", False)]:
            with patch("check_data.check", return_value=data):
                if valid:
                    r = providers.probe("colorado.land", "weekly")
                    self.assertNotIn("L3", r["levels"])
                else:
                    with self.assertRaises(RuntimeError):
                        providers.probe("colorado.land", "weekly")

    @unittest.skipUnless(find_spec("pooch"), "Requires the fetch extra")
    def test_full_transfer_in_fresh_cache(self):
        import pooch
        import requests

        from pygeoid.io import _catalogue, datasets

        def response(payload):
            result = requests.Response()
            result.raw = io.BytesIO(payload)
            result.headers["Content-Length"] = str(len(payload))
            result.status_code = 200
            return result

        d = datasets()[0]
        data = b"1 2 3 979220.342".ljust(1023) + b" 746 9999\n1 2 3 4 746 9999\n"
        f = replace(d.file, size=len(data), sha256=sha256(data).hexdigest())
        with (
            patch.object(_catalogue, "_DATASETS", (replace(d, file=f),)),
            patch.dict(check_data._PREFIX, {f.id: sha256(data[:1024]).hexdigest()}),
            patch.dict(providers._RECORDS, {f.id: (0, 2)}),
            patch(
                "urllib.request.OpenerDirector.open",
                side_effect=AssertionError("Full transfer used prefix transport"),
            ),
            patch("pooch.retrieve", wraps=pooch.retrieve) as retrieve,
            patch("requests.adapters.HTTPAdapter.send") as fetch,
        ):
            fetch.return_value = response(data)
            report = providers.probe(f.id, "monthly")
            self.assertEqual(report["levels"]["L3"], "passed")
            self.assertEqual(report["metrics"]["records"], 2)
            fetch.return_value = response(data[:-2] + b"!\n")
            with self.assertRaises(ValueError):
                providers.probe(f.id, "candidate")
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(retrieve.call_count, 2)
            for call in retrieve.call_args_list:
                self.assertEqual(call.kwargs["known_hash"], "sha256:" + f.sha256)
                self.assertFalse(Path(call.kwargs["path"]).exists())


def test_changed_download_endpoint_changes_identity():
    from thegeodesy.data.monitoring import contract

    from pygeoid.io import datasets

    selected = datasets()
    first = selected[0]
    old = providers.inventory()[first.file.id]
    changed = replace(
        first, file=replace(first.file, url="https://example.org/replacement")
    )
    with patch("pygeoid.io.datasets", return_value=(changed, *selected[1:])):
        new = providers.inventory()[first.file.id]
    assert contract(old) != contract(new)
