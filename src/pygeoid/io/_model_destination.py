"""Pure selection of coefficient format and optional archive member."""

import ntpath
from pathlib import Path, PurePosixPath, PureWindowsPath

_CONTAINERS = {".gz", ".bz2", ".xz", ".tar", ".7z", ".rar", ".zip", ".tgz", ".zst"}


def _invalid_component(name):
    """Reject empty, relative or reserved member names on either platform."""
    if not name or ":" in name or name.endswith((" ", ".")):
        return True
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    # Python 3.12 only checks device names in is_reserved().
    return PureWindowsPath(name).is_reserved() or any(
        ord(c) < 32 or c in '<>"|?*' for c in name
    )


def _resolve_destination(path, *, format=None, member=None):
    """Return (format, member) without reading or modifying the destination."""
    path = Path(path)
    suffix = path.suffix.lower()
    if format is not None and (
        not isinstance(format, str) or format.lower() != "icgem"
    ):
        raise ValueError("Unsupported coefficient format")
    if suffix == ".zip":
        if (
            not isinstance(member, str)
            or not member
            or "\\" in member
            or any(_invalid_component(part) for part in member.split("/"))
        ):
            raise ValueError("ZIP output requires a safe explicit file member")
        suffix = PurePosixPath(member).suffix.lower()
    elif member is not None:
        raise ValueError("Member requires ZIP output")
    if suffix in _CONTAINERS:
        raise ValueError("Unsupported coefficient container")
    if format is None and suffix != ".gfc":
        raise ValueError("Cannot infer coefficient format")
    return "icgem", member
