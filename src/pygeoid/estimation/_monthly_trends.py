"""Sitewise dated trend adjustment without a dense covariance."""

from thegeodesy.analysis import RankError

from ._annual_trend import _dated_trend, _InsufficientSupport


def _monthly_trends(rows, *, months, epochs, windows, reference, max_sites):
    """Each row is (site ID, observations, weights, valid mask)."""
    if type(max_sites) is not int or max_sites < 1:
        raise ValueError("Invalid site budget")
    months, epochs, windows = tuple(months), tuple(epochs), tuple(windows)
    seen = set()
    for i, (key, obs, weights, valid) in enumerate(rows):
        if (
            i >= max_sites
            or key in seen
            or key is None
            or (isinstance(key, str) and not key.strip())
        ):
            raise ValueError("Duplicate site or site budget exceeded")
        seen.add(key)
        try:
            result = _dated_trend(
                months,
                epochs,
                obs,
                reference=reference,
                weights=weights,
                valid=valid,
                windows=windows,
            )
        except _InsufficientSupport:
            yield key, None, "insufficient support"
        except RankError:
            yield key, None, "rank deficient"
        else:
            yield key, result, None
