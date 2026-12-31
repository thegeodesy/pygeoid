"""Private, single-writer checkpoints for the Colorado Table 1 comparison.

The caller authorises the job root and independently verifies the declaration,
inputs and scientific settings before each execution. A digest identifies bytes
only. Never resolve input names or dispatch code from a checkpoint. Reserve
``table1/`` under the root for one run. Only the caller computes the results.

Start with ``inspect_progress(root, manifest_sha256, run_id)``. Commit the
unrounded summary and decisions for each survey, then build the report from
the two verified outputs. These deterministic units need no other state.
Keep the returned checkpoint SHA-256 outside the job for rollback detection.
After moving a job call ``resume(root, manifest_sha256, run_id, checkpoint)``.
Resume records the attempt before returning, without changing the pinned
prefix. Keep the whole directory, including the unfinished unit's markers.
The report generation is itself the result inventory. Check it with
``verify_inventory(root, manifest_sha256, run_id, inventory)`` before use.

Examples
--------
>>> from hashlib import sha256
>>> from tempfile import TemporaryDirectory
>>> from time import perf_counter_ns
>>> declaration = sha256(b"synthetic Table 1 comparison").hexdigest()
>>> with TemporaryDirectory() as root:
...     state = inspect_progress(root, declaration, "trial-1")
...     start = perf_counter_ns()
...     data = b'{"synthetic": true}'
...     state = state.commit("land", data, sha256(data).hexdigest(),
...                          elapsed_ns=perf_counter_ns() - start)
...     resume(root, declaration, "trial-1", state.sha256).next_unit
'ms05'
"""

import json
import os
import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter_ns

from thegeodesy import __version__ as core_version
from thegeodesy.data import DatasetFile

from pygeoid import __version__

_VERSION = 2
_UNITS = ("land", "ms05", "report")
_SOFTWARE = {
    "python": python_version(),
    "pygeoid": __version__,
    "thegeodesy": core_version,
    "numpy": version("numpy"),
    "scipy": version("scipy"),
}


def _check_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")


def _directory(path):
    if path.is_symlink() or path.is_junction() or not path.is_dir():
        raise ValueError(f"Expected a local directory for {path.name}")
    return {p.name for p in path.iterdir()}


def _files(directory):
    """Check names and links before opening or discarding any unit files."""
    names = _directory(directory)
    markers = {name for name in names if name.startswith(("write-", "resume-"))}
    records = names - markers - {"result.json"}
    if len(records) > 1 or any(
        not re.fullmatch(r"[0-9a-f]{64}\.json", name) for name in records
    ):
        raise ValueError("Unexpected or duplicate checkpoint file")
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Expected a regular file without links for {name}")
        if name in markers and path.stat().st_size:
            raise ValueError("Corrupt attempt marker")
    return names - markers, markers


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _sync(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _duration(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Expected a nonnegative integer duration in nanoseconds")
    return value


@dataclass(frozen=True, slots=True)
class _Output:
    unit: str
    size: int
    sha256: str
    elapsed_ns: int
    write_ns: int

    @property
    def path(self):
        return f"table1/{self.unit}/result.json"

    def verify(self, directory):
        entry = DatasetFile(self.unit, "1", "result.json", self.size, self.sha256)
        entry.verify(directory)


@dataclass(frozen=True, slots=True)
class _Recovery:
    saved: int
    first_resumed: int
    checkpoint_sha256: str | None
    repeated: str | None


@dataclass(frozen=True, slots=True)
class Progress:
    """Verified prefix, relative outputs and recovery history for one run.

    A torn unit stays unfinished through retries until its directory is
    published. The checkpoint digest always names the completed prefix.
    """

    root: Path
    manifest_sha256: str
    run_id: str
    outputs: tuple[_Output, ...] = ()
    history: tuple[_Recovery, ...] = ()
    sha256: str | None = None
    torn: bool = False
    _last_marker: str = ""

    @property
    def _writing(self):
        """A write requires an explicit restart before another write."""
        return self._last_marker.startswith("write-")

    @property
    def next_unit(self):
        """Return the first uncommitted unit, or None after the report."""
        if len(self.outputs) < len(_UNITS):
            return _UNITS[len(self.outputs)]
        return None

    def _marker(self, action):
        # Create an empty file atomically for each write or resume. Chaining
        # the names orders retries without overwriting earlier evidence.
        identity = (
            _VERSION,
            _SOFTWARE,
            _UNITS,
            self.manifest_sha256,
            self.run_id,
            self.sha256,
            self.next_unit,
            self._last_marker,
            action,
        )
        digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return f"{action}-{digest}"

    def _persist(self, marker):
        directory = self.root / "table1"
        staging = directory / f".{self.next_unit}.tmp"
        staging.mkdir(exist_ok=True)
        _write(staging / marker, b"")
        _sync(staging)
        _sync(directory)
        return staging

    def _restart(self, marker):
        saved = len(self.outputs)
        if not saved and not self.torn:
            raise ValueError("No interrupted run to resume")
        recovery = _Recovery(
            saved, saved + 1, self.sha256, self.next_unit if self.torn else None
        )
        return replace(self, history=(*self.history, recovery), _last_marker=marker)

    def _advance(self, output):
        state = replace(
            self, outputs=(*self.outputs, output), torn=False, _last_marker=""
        )
        record = {
            "version": _VERSION,
            "manifest_sha256": self.manifest_sha256,
            "run_id": self.run_id,
            "units": _UNITS,
            "previous_sha256": self.sha256,
            "outputs": [dict(asdict(item), path=item.path) for item in state.outputs],
            "next_unit": state.next_unit,
            "complete": state.next_unit is None,
            "history": [asdict(event) for event in state.history],
            "software": _SOFTWARE,
        }
        data = json.dumps(record, sort_keys=True, allow_nan=False).encode("ascii")
        return replace(state, sha256=sha256(data).hexdigest()), data

    def commit(self, unit, data, expected_sha256, *, elapsed_ns):
        """Verify and atomically publish one result and its checkpoint.

        Parameters
        ----------
        unit : {'land', 'ms05', 'report'}
            Must match `next_unit`. Each result lives at
            ``table1/<unit>/result.json`` relative to the job root.
        data : bytes
            Caller-prepared result. Its scientific interpretation and JSON
            encoding belong to the caller.
        expected_sha256 : str
            Lowercase SHA-256 of the intended result bytes.
        elapsed_ns : int
            Measured elapsed time for this unit through result preparation,
            in nanoseconds. The record also gives each result size in bytes
            and the time to write and sync those bytes in nanoseconds.

        Returns
        -------
        Progress
            Updated prefix with the SHA-256 of the new record. Publication
            requires atomic directory rename on a single filesystem.

        Raises
        ------
        ValueError, OSError
            For stale progress, invalid data or a failed write. Inspect the
            job again before restarting. Never reuse a temporary result.
        """
        prefix, current = _inspect(self.root, self.manifest_sha256, self.run_id)
        if not isinstance(unit, str) or unit != current.next_unit:
            raise ValueError(f"Expected next unit {current.next_unit!r}")
        if self != current or current._writing:
            raise ValueError("Stale progress or interrupted write, resume explicitly")
        _check_digest(expected_sha256)
        if not isinstance(data, bytes) or sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Result bytes do not match expected SHA-256")

        _duration(elapsed_ns)
        directory = self.root / "table1"
        directory.mkdir(exist_ok=True)
        _sync(self.root)
        staging = self._persist(self._marker("write"))
        if self.torn:
            # Only discard unfinished data. Keep every durable attempt marker.
            files, _ = _files(staging)
            for name in files:
                (staging / name).unlink()

        start = perf_counter_ns()
        _write(staging / "result.json", data)
        write_ns = perf_counter_ns() - start
        output = _Output(unit, len(data), expected_sha256, elapsed_ns, write_ns)
        after, record = self._advance(output)
        _write(staging / f"{after.sha256}.json", record)
        if _read_unit(prefix, staging) != after:
            raise ValueError("Checkpoint changed before publication")
        _sync(staging)
        staging.rename(directory / unit)
        _sync(directory)
        return after


def _attempts(state, directory):
    """Replay only transitions possible from the verified prefix."""
    files, markers = _files(directory)
    while markers:
        write = state._marker("write")
        restart = state._marker("resume")
        if write in markers and not state._writing:
            markers.remove(write)
            state = replace(state, torn=True, _last_marker=write)
        elif restart in markers:
            markers.remove(restart)
            state = state._restart(restart)
        else:
            raise ValueError("Stale or incompatible attempt markers")
    if files and not state.torn:
        raise ValueError("Unbound unit files")
    return state, files


def _read_unit(before, directory):
    before, names = _attempts(before, directory)
    if not before._writing:
        raise ValueError("Missing final write marker")
    if len(names) != 2:
        raise ValueError("Incomplete committed result")
    name = (names - {"result.json"}).pop()
    # Allow space for each independently verified recovery in a long retry run.
    limit = 16384 + 256 * len(before.history)
    with (directory / name).open("rb") as stream:
        data = stream.read(limit)
    if name != f"{sha256(data).hexdigest()}.json" or len(data) == limit:
        raise ValueError("Corrupt checkpoint")

    # Reconstruct the canonical record from trusted identity, the verified
    # prefix and this unit only. Never follow a path supplied by the record.
    try:
        record = json.loads(data)
        item = record["outputs"][-1]
        output = _Output(
            before.next_unit,
            item["size"],
            item["sha256"],
            _duration(item["elapsed_ns"]),
            _duration(item["write_ns"]),
        )
    except (KeyError, IndexError, TypeError, RecursionError) as exc:
        raise ValueError("Invalid checkpoint structure") from exc
    after, expected = before._advance(output)
    if data != expected:
        raise ValueError("Stale or incompatible checkpoint")
    output.verify(directory)
    return after


def inspect_progress(root, manifest_sha256, run_id):
    """Read and verify the committed prefix without changing the job.

    Supply an existing authorised root, a verified lowercase SHA-256 and
    a distinct portable run label. Use the same software versions to resume.
    Any incomplete committed directory is an error. Only the next unit may
    have a temporary directory. Verify its attempt markers without using
    any unpublished result or checkpoint bytes.
    """
    return _inspect(root, manifest_sha256, run_id)[1]


def _inspect(root, manifest_sha256, run_id):
    """Return the committed prefix and progress including pending attempts."""
    _check_digest(manifest_sha256)
    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id)
        or run_id == manifest_sha256
    ):
        raise ValueError("Expected a distinct run ID")
    root = Path(root)
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("Expected a local job directory")
    state = Progress(root.resolve(strict=True), manifest_sha256, run_id)
    directory = state.root / "table1"
    try:
        directory.lstat()
    except FileNotFoundError:
        return state, state

    names = _directory(directory)
    for unit in _UNITS:
        if unit not in names:
            break
        names.remove(unit)
        state = _read_unit(state, directory / unit)
    if names:
        temporary = f".{state.next_unit}.tmp"
        if state.next_unit is None or names != {temporary}:
            raise ValueError("Unexpected unit or hole in checkpoint sequence")
        pending, _ = _attempts(state, directory / temporary)
        return state, pending
    return state, state


def resume(root, manifest_sha256, run_id, checkpoint_sha256):
    """Verify the pinned prefix and persist this restart before returning.

    Supply the last independently retained checkpoint SHA-256. Use None only
    for a torn first unit. A complete job has no unit left to resume.
    The returned progress includes all attempts at the next unit. Keep the
    same pin through further interruptions until a commit succeeds.
    """
    state = inspect_progress(root, manifest_sha256, run_id)
    if state.next_unit is None:
        raise ValueError("No interrupted run to resume")
    if state.sha256 != checkpoint_sha256:
        raise ValueError("Stale checkpoint")
    marker = state._marker("resume")
    restarted = state._restart(marker)
    state._persist(marker)
    return restarted


def verify_inventory(root, manifest_sha256, run_id, inventory_sha256):
    """Verify the pinned report generation and all three outputs before use."""
    state = inspect_progress(root, manifest_sha256, run_id)
    if state.next_unit is not None or state.sha256 != inventory_sha256:
        raise ValueError("Incomplete or stale result inventory")
    return state
