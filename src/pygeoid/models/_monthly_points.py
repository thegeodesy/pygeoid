"""Sample each dated map independently on the same labelled locations."""

from ._gravity import _ids
from ._topographic_samples import _topographic_samples


def _monthly_points(
    rows,
    *,
    latitudes,
    longitudes,
    latitude,
    longitude,
    ids,
    registration,
    periodic,
    unit,
):
    """Sample nodal monthly height maps, keeping gaps and missing corners."""
    ids = _ids(ids)
    if latitude.shape != (len(ids),) or longitude.shape != (len(ids),):
        raise ValueError("Invalid target identities")
    seen = set()
    for month, values, missing in rows:
        if month in seen:
            raise ValueError("Duplicate month")
        seen.add(month)
        if values is None:
            if missing is not None:
                raise ValueError("Gap month cannot have a raster mask")
            yield month, ids, None, None
        else:
            val, mask = _topographic_samples(
                latitudes,
                longitudes,
                values,
                latitude,
                longitude,
                registration=registration,
                periodic=periodic,
                missing=missing,
            )
            yield month, ids, val.to(unit), mask
