"""Bounded, explicitly invoked checks for pinned public gravity inputs."""

import argparse
from hashlib import sha256
from time import monotonic

from thegeodesy.data import probes

_TRANSFER_LIMIT = 182_000_000
# SHA-256 of the first 1024 bytes. A sample is never a full integrity check.
_PREFIX = {
    "icgem.egm96": ("8dae3fb9f894c018171508b0c87381a5c618cda82c8f899ebeef5fa0e26d9792"),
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
    sample = probes.sample(url, project="PyGeoid", max_bytes=1024, size=size)
    _validate_prefix(sample, size, prefix)
    return sample


def _validate_prefix(sample, size, prefix):
    if b'type="password"' in sample.lower() or b"access denied" in sample.lower():
        raise PermissionError("Provider authentication required")
    if len(sample) != min(size, 1024) or sha256(sample).hexdigest() != prefix:
        raise ValueError("Provider sample does not match registered bytes")


def check(item, full, *, inspect=None):
    f = item.file
    if not full:
        return sample_prefix(f.url, size=f.size, prefix=_PREFIX[f.id])

    with probes.verified_file(f) as path:
        with path.open("rb") as stream:
            _validate_prefix(stream.read(1024), f.size, _PREFIX[f.id])
        if inspect is not None:
            return inspect(path)


def main():
    from pygeoid.io import datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", choices=["all", *(d.file.id for d in datasets())])
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    selected = [d for d in datasets() if args.entry in ("all", d.file.id)]
    if sum(d.file.size for d in selected) > _TRANSFER_LIMIT:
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
