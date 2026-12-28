"""Bound the scheduled provider checks with offline HTTP responses."""

import io
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_data import sample_prefix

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
                patch(
                    "urllib.request.OpenerDirector.open", return_value=Response(data)
                ),
                self.assertRaises((ValueError, OSError)),
            ):
                sample_prefix(URL, size=2048, prefix=DIGEST)
        with patch("urllib.request.OpenerDirector.open", return_value=Response(SAMPLE)):
            sample_prefix(URL, size=2048, prefix=DIGEST)
        wrong = Response(SAMPLE)
        wrong.headers = {"Content-Range": "bytes 1024-2047/2048"}
        with (
            patch("urllib.request.OpenerDirector.open", return_value=wrong),
            self.assertRaises((ValueError, OSError)),
        ):
            sample_prefix(URL, size=2048, prefix=DIGEST)
