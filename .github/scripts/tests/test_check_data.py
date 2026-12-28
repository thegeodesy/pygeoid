"""Bound the scheduled provider checks with offline HTTP responses."""

import io
import sys
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_data import _transport, sample_prefix

URL = "https://example.org/file"
SAMPLE = b"1234" * 256
DIGEST = sha256(SAMPLE).hexdigest()


class Response(io.BytesIO):
    status = 206
    headers = {"Content-Range": "bytes 0-1023/2048"}

    def geturl(self):
        return URL


class TransferTests(unittest.TestCase):
    def test_sample_proves_first_block(self):
        for data in (b"x", b"Access denied", b"\0" * 1024, b" " * 1024):
            with (
                patch("check_data.urlopen", return_value=Response(data)),
                self.assertRaises(ValueError),
            ):
                sample_prefix(URL, size=2048, prefix=DIGEST)
        with patch("check_data.urlopen", return_value=Response(SAMPLE)):
            sample_prefix(URL, size=2048, prefix=DIGEST)
        wrong = Response(SAMPLE)
        wrong.headers = {"Content-Range": "bytes 1024-2047/2048"}
        with (
            patch("check_data.urlopen", return_value=wrong),
            self.assertRaises(ValueError),
        ):
            sample_prefix(URL, size=2048, prefix=DIGEST)

    @unittest.skipUnless(find_spec("pooch"), "Requires the fetch extra")
    def test_full_transfer_is_bounded(self):
        import pooch
        import requests

        downloader = _transport(2048)
        self.assertIsInstance(downloader, pooch.HTTPDownloader)
        self.assertFalse(downloader.kwargs["allow_redirects"])
        for headers in (
            {},
            {"Content-Length": "2049"},
            {"Content-Length": "2048", "Transfer-Encoding": "chunked"},
            {"Content-Length": "2048", "Content-Encoding": "gzip"},
        ):
            response = requests.Response()
            response.status_code = 200
            response.raw = io.BytesIO()
            response.headers.update(headers)
            with (
                patch("requests.adapters.HTTPAdapter.send", return_value=response),
                self.assertRaises(ValueError),
            ):
                downloader(URL, io.BytesIO(), None)
            self.assertTrue(response.raw.closed)

    @unittest.skipUnless(find_spec("pooch"),"Requires the fetch extra")
    def test_login_page_cannot_be_treated_as_an_archive(self):
        import requests
        response=requests.Response()
        response.raw=io.BytesIO()
        response.status_code=200
        response.headers.update({"Content-Length":"2048","Content-Type":"text/html; charset=utf-8"})
        with patch("requests.adapters.HTTPAdapter.send",return_value=response),self.assertRaises(PermissionError):
            _transport(2048)(URL,io.BytesIO(),None)
        self.assertTrue(response.raw.closed)
