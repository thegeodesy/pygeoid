"""Exercise regional checks without requesting any provider or using a cache."""

import io
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_data
import providers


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
            "edd2e355c996a7b1d28008d8bb3ad2746f2891bb8a4821cee1f06522f5474341",
        )
        self.assertEqual(
            {r["url_sha256"] for r in resources.values() if "url_sha256" in r},
            {sha256(url.encode()).hexdigest() for url in urls},
        )
        self.assertEqual(
            {r["resource"] for r in resources.values() if "resource" in r},
            {Path(d.file.filename).name for d in datasets()},
        )
        with patch("pygeoid.io.datasets", return_value=datasets()[:-1]):
            with self.assertRaises(ValueError):
                providers.inventory()

    def test_discovery_and_manual(self):
        with patch("providers.urlopen") as fetch:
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

    def test_generic_portal_does_not_verify_layer(self):
        page = Response(b"<html>LINZ data-service</html>")
        page.geturl = lambda: "https://data.linz.govt.nz/layer/53531/"
        with patch("providers.urlopen", return_value=page):
            report = providers.probe("new-zealand.linz", "daily")
        self.assertEqual(report["levels"], {"L1": "passed", "L2": "unverified"})

    def test_access_and_rate_limits(self):
        for code, expected in [(429, HTTPError), (403, PermissionError)]:
            error = HTTPError(
                "https://example.org", code, "ignored", {"Retry-After": "120"}, None
            )
            with patch("providers.urlopen", side_effect=error):
                with self.assertRaises(expected):
                    providers.probe("Australia", "daily")
            if code == 429:
                self.assertEqual(error.retry_after, 120)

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
        from pygeoid.io import _catalogue, datasets

        d = datasets()[0]
        data = b"1 2 3 979220.342".ljust(1023) + b"\nsecond row\n"
        f = replace(d.file, size=len(data), sha256=sha256(data).hexdigest())
        with (
            patch.object(_catalogue, "_DATASETS", (replace(d, file=f),)),
            patch.dict(check_data._PREFIX, {f.id: sha256(data[:1024]).hexdigest()}),
            patch.dict(providers._RECORDS, {f.id: (0, 2)}),
            patch("check_data.urlopen") as fetch,
        ):
            fetch.return_value = Response(data)
            report = providers.probe(f.id, "monthly")
            self.assertEqual(report["levels"]["L3"], "passed")
            self.assertEqual(report["metrics"]["records"], 2)
            fetch.return_value = Response(data[:-2] + b"!\n")
            with self.assertRaises(ValueError):
                providers.probe(f.id, "candidate")
            self.assertEqual(fetch.call_count, 2)
