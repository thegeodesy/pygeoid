"""Bound the scheduled provider checks with offline HTTP responses."""

import io
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_data import transfer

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
                transfer(URL, None, size=2048, full=False, prefix=DIGEST)
        with patch("check_data.urlopen", return_value=Response(SAMPLE)):
            transfer(URL, None, size=2048, full=False, prefix=DIGEST)
        wrong = Response(SAMPLE)
        wrong.headers = {"Content-Range": "bytes 1024-2047/2048"}
        with (
            patch("check_data.urlopen", return_value=wrong),
            self.assertRaises(ValueError),
        ):
            transfer(URL, None, size=2048, full=False, prefix=DIGEST)

    def test_full_transfer_is_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test"
            for extra in (b"", b"x"):
                response = Response(SAMPLE * 2 + extra)
                response.status = 200
                with patch("check_data.urlopen", return_value=response):
                    if extra:
                        with self.assertRaises(ValueError):
                            transfer(URL, path, size=2048, full=True, prefix=DIGEST)
                    else:
                        transfer(URL, path, size=2048, full=True, prefix=DIGEST)
                        self.assertEqual(path.read_bytes(), SAMPLE * 2)
