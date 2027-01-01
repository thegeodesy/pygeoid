"""Reconcile explicit missing order intervals with indexed occupancy."""

from thegeodesy.numerics import harmonic_index

from ._sparse_support import _sparse_support


def _published_support(index, *, degree, packed_limit, absent_ranges):
    """Each range is (degree, first order, last order), inclusive."""
    summary = _sparse_support(index, degree=degree, packed_limit=packed_limit)
    if summary["duplicates"]:
        raise ValueError("Duplicate coefficient records")
    # Validate ranges before building any per-order structures.
    by_degree = {}
    for n, lo, hi in absent_ranges:
        if (
            any(type(v) is not int for v in (n, lo, hi))
            or not 0 <= lo <= hi <= n <= degree
        ):
            raise ValueError("Invalid declared missing range")
        by_degree.setdefault(n, []).append((lo, hi))
    for n, ranges in by_degree.items():
        ranges.sort()
        if any(a[1] >= b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("Conflicting absent ranges")
    for n in range(degree + 1):
        intervals = iter(by_degree.get(n, ()))
        current = next(intervals, None)
        for m in range(n + 1):
            if current is not None and m > current[1]:
                current = next(intervals, None)
            absent = current is not None and current[0] <= m <= current[1]
            if absent == bool(summary["first"][harmonic_index(n, m)]):
                raise ValueError("Declared support disagrees with measured occupancy")
    return summary, tuple(
        (n, lo, hi) for n in sorted(by_degree) for lo, hi in by_degree[n]
    )
