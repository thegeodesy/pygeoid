"""Bounded, explicitly invoked checks for pinned public regional inputs."""

import argparse
import tempfile
from hashlib import sha256
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# SHA-256 of the first 1024 bytes. A sample is never a full integrity check.
_PREFIX = {
    "colorado.land": (
        "7163d0f9fa080fbc6a5ded1f20c10c5976edabbda4053f3d2b1c8e073aa11a24"
    ),
    "colorado.ms05": (
        "39b6efe6ff28fc8d6984da8c2b35f89e5d91404e421c71f9fe680007cd41aed3"
    ),
    "colorado.refb": (
        "81970d034e0d71f9ee02b8ad3a368c118296d214adad2e9811f8354fc5d97a9a"
    ),
    "colorado.gpsbm": (
        "0c1e062d84232825dfe6c82d815280c8b5977e2012cc4edca7a1d01cac2c650a"
    ),
    "auvergne.gravity": (
        "dbb6ed21fa3432b3d127632c73028afae5e541ff0546cf582343ba72fc0ffc72"
    ),
}


def sample_prefix(url, *, size, prefix):
    """Request only the prefix for daily or weekly availability checks."""
    headers = {"Range": "bytes=0-1023", "Accept-Encoding": "identity"}
    with urlopen(Request(url, headers=headers), timeout=45) as response:
        if response.status not in {200, 206}:
            raise ValueError("Unexpected provider response")
        if not response.geturl().startswith("https://"):
            raise ValueError("Unexpected redirect")
        sample = response.read(min(1024, size))
        expected = f"bytes 0-{len(sample) - 1}/{size}"
        if response.status == 206 and response.headers.get("Content-Range") != expected:
            raise ValueError("Unexpected provider range")
        _validate_prefix(sample, size, prefix)
        return sample


def _validate_prefix(sample, size, prefix):
    if b'type="password"' in sample.lower() or b"access denied" in sample.lower():
        raise PermissionError("Provider authentication required")
    if len(sample) != min(size, 1024) or sha256(sample).hexdigest() != prefix:
        raise ValueError("Provider sample does not match registered bytes")


def _transport(size):
    """Use Pooch with the exact HTTP framing of the registered provider files."""
    import pooch

    def require_size(response, **kwargs):
        try:
            if response.status_code != 200:
                raise HTTPError(
                    response.url,
                    response.status_code,
                    "Provider response",
                    response.headers,
                    None,
                )
            headers = response.headers
            media = headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if media in ("text/html", "application/xhtml+xml"):
                raise PermissionError("Provider returned a web page instead of data")
            if (
                headers.get("Content-Length") != str(size)
                or headers.get("Transfer-Encoding")
                or headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise ValueError("Unexpected provider file size or encoding")
        except Exception:
            response.close()
            raise

    return pooch.HTTPDownloader(
        timeout=45,
        chunk_size=65536,
        allow_redirects=False,
        headers={"Accept-Encoding": "identity"},
        hooks={"response": require_size},
    )


def check(item, full, *, inspect=None):
    f = item.file
    if not full:
        return sample_prefix(f.url, size=f.size, prefix=_PREFIX[f.id])

    import pooch

    from pygeoid.io import fetch_datasets

    # Keep URLs and ephemeral paths out of workflow logs.
    logger = pooch.get_logger()
    disabled = logger.disabled
    with tempfile.TemporaryDirectory() as root:
        try:
            logger.disabled = True
            (verified,) = fetch_datasets(
                [(f.id, f.edition)], root=root, downloader=_transport(f.size)
            )
        except OSError as error:
            # The package wraps transport and digest errors for library users.
            # Retain the original category for the scheduler's retry policy.
            if isinstance(error.__cause__, (ValueError, OSError)):
                raise error.__cause__ from None
            raise
        finally:
            logger.disabled = disabled
        with verified.path.open("rb") as stream:
            _validate_prefix(stream.read(1024), f.size, _PREFIX[f.id])
        if inspect is not None:
            return inspect(verified.path)


def main():
    from pygeoid.io import datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", choices=["all", *(d.file.id for d in datasets())])
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    selected = [d for d in datasets() if args.entry in ("all", d.file.id)]
    if sum(d.file.size for d in selected) > 180_000_000:
        raise ValueError("Review the total monthly transfer budget")
    errors = []
    for d in selected:
        start = monotonic()
        try:
            check(d, args.full)
        except Exception as exc:
            errors.append(d.file.id)
            print(d.file.id, d.file.edition, type(exc).__name__)
        else:
            print(
                d.file.id,
                d.file.edition,
                "full digest" if args.full else "sample",
                f"{monotonic() - start:.2f} s",
            )
    if errors:
        raise SystemExit("Failed inputs: " + ", ".join(errors))


if __name__ == "__main__":
    main()
