"""Bounded terrain interpolation using a verified local raster decoder."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._topographic_samples import _topographic_samples

from ._topography_nodes import _topography_nodes
from ._verified_coefficients import _verified_coefficients


def _real(value, unit):
    raw = magnitude_in(value, unit)
    if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
        raise ValueError("Expected unmasked real raster values")
    return np.asarray(raw, dtype=float)


def _mask(value, shape):
    a = np.asarray(value)
    if np.ma.is_masked(value) or a.dtype != bool or a.shape != shape:
        raise ValueError("Expected explicit aligned Boolean missing mask")
    return a


def _terrain_window(
    dataset,
    path,
    decode_window,
    blocks,
    *,
    bounds,
    shape,
    spacing,
    registration,
    vertical_reference,
    seam,
    source_limit,
    block_limit,
    window_limit,
):
    """Sample registered terrain through bounded windows of a verified raster.

    Parameters
    ----------
    dataset, path : Dataset, path-like
        Pinned local raster and its original bytes, as for the existing
        verified topography reader.
    decode_window : callable
        Receives (verified seekable stream, row_slice, column_slice).
        Return the requested rectangle as (length quantity, Boolean
        nodata mask, vertical reference). Slices use original file
        row/column order, including descending axes and the duplicate
        seam. The decoder must read just those cells, not decode the
        whole raster on each call. It receives no original filename.
    blocks : iterable of mappings
        Existing grid node blocks with paired latitude, unwrapped east
        longitude and missing flag. The original block is retained.
    bounds, shape, spacing, registration, vertical_reference, seam
        Original raster metadata for the existing one-arcminute
        topography reader. Pixel bounds describe edges; gridline
        bounds describe nodes. Only geoid-relative heights are sampled.
    source_limit, block_limit, window_limit : int
        Positive source byte, evaluation-block node and decoded-window
        cell limits. At least four cells are needed for bilinear sampling.

    Yields
    ------
    tuple
        Verified original source SHA-256, original block object,
        interpolated signed terrain heights in metres and missing mask.
        Terrain is kept separate from existing evaluation heights.

    Notes
    -----
    Group a block's active queries by bracketing 2-by-2 raster cells and
    delegate interpolation to the existing nodal sampler. Out-of-range
    or explicitly omitted queries are missing; never extrapolate beyond
    the raster's centre/node axes. Nodata invalidates only nonzero-weight
    neighbours. For a duplicate seam, wrap to the same physical interval
    as the full sampler, retain original column indices, and verify both
    seam copies on accessed rows (once per row). Validate a touched
    polar row across all its meridians in bounded chunks. Other raster
    rows and the interiors of unused cells are not globally validated.
    The verified source is hashed and privately snapshotted as in the
    existing reader; bounded decoding does not mean that verification
    reads only selected bytes. Memory for interpolating a block is
    bounded by its nodes, the coordinate axes and bounded rectangles;
    no complete height array or inferred datum is created.
    """
    if (
        type(block_limit) is not int
        or block_limit < 1
        or type(window_limit) is not int
        or window_limit < 4
        or not callable(decode_window)
    ):
        raise ValueError("Expected positive block and four-cell window budgets")
    original_y, original_x = _topography_nodes(
        bounds,
        shape,
        spacing,
        registration=registration,
        vertical_reference=vertical_reference,
        seam=seam,
    )
    y, x = original_y.m_as(u.deg), original_x.m_as(u.deg)
    ny, nx = len(y), len(x)
    reverse_y, reverse_x = y[0] > y[-1], x[0] > x[-1]
    ys, xs = (y[::-1] if reverse_y else y), (x[::-1] if reverse_x else x)
    periodic = seam == "duplicate"
    with _verified_coefficients(
        dataset, path, source_limit=source_limit, content_limit=source_limit
    ) as (stream, source, _, _):

        def read(rows, columns):
            expected = (rows.stop - rows.start, columns.stop - columns.start)
            if expected[0] * expected[1] > window_limit:
                raise ValueError("Decoded terrain window exceeds cell budget")
            stream.seek(0)
            heights, missing, reference = decode_window(stream, rows, columns)
            if reference != vertical_reference:
                raise ValueError("Mismatched raster vertical reference")
            z = _real(heights, u.m)
            m = _mask(missing, expected)
            if z.shape != expected or not np.isfinite(z[~m]).all():
                raise ValueError("Invalid decoded terrain rectangle")
            # The decoder may use reusable buffers; retain this window.
            return z.copy(), m.copy()

        verified_seam_rows = set()
        verified_poles = set()

        def check_support(rows):
            if periodic:
                for i in range(rows.start, rows.stop):
                    if i in verified_seam_rows:
                        continue
                    one = slice(i, i + 1)
                    left, lm = read(one, slice(0, 1))
                    right, rm = read(one, slice(nx - 1, nx))
                    if not np.array_equal(lm, rm) or not np.array_equal(
                        left[~lm], right[~rm]
                    ):
                        raise ValueError("Inconsistent periodic seam")
                    verified_seam_rows.add(i)
            for i in range(rows.start, rows.stop):
                if abs(y[i]) != 90 or i in verified_poles:
                    continue
                # Every longitude on a polar row is the same physical
                # point, including on a nonperiodic crop.
                one = slice(i, i + 1)
                first, fm = read(one, slice(0, 1))
                for start in range(0, nx, window_limit):
                    z, m = read(one, slice(start, min(nx, start + window_limit)))
                    if np.any(m != fm[0, 0]) or (
                        not fm[0, 0] and np.any(z != first[0, 0])
                    ):
                        raise ValueError("Inconsistent pole heights or masks")
                verified_poles.add(i)

        for block in blocks:
            py = _real(block["latitude"], u.deg)
            px = _real(block["unwrapped"], u.deg)
            if (
                py.ndim != 1
                or px.shape != py.shape
                or len(py) > block_limit
                or not np.isfinite(py).all()
                or not np.isfinite(px).all()
            ):
                raise ValueError("Invalid or excessive paired terrain requests")
            absent = _mask(block["missing"], py.shape)
            if periodic:
                px = (px - xs[0]) % 360 + xs[0]
            outside = (py < ys[0]) | (py > ys[-1]) | (px < xs[0]) | (px > xs[-1])
            missing = absent | outside
            out = np.full(py.shape, np.nan)
            # Bracket in ascending coordinates exactly as the full nodal
            # sampler does, then translate to original raster slices.
            groups = {}
            for q in np.flatnonzero(~missing):
                i = int(
                    np.clip(np.searchsorted(ys, py[q], side="right") - 1, 0, ny - 2)
                )
                j = int(
                    np.clip(np.searchsorted(xs, px[q], side="right") - 1, 0, nx - 2)
                )
                i = ny - 2 - i if reverse_y else i
                j = nx - 2 - j if reverse_x else j
                groups.setdefault((i, j), []).append(q)
            for (i, j), selected in groups.items():
                rows, columns = slice(i, i + 2), slice(j, j + 2)
                check_support(rows)
                z, m = read(rows, columns)
                values, mask = _topographic_samples(
                    original_y[rows],
                    original_x[columns],
                    z * u.m,
                    py[selected] * u.deg,
                    px[selected] * u.deg,
                    registration="node",
                    periodic=False,
                    missing=m,
                )
                out[selected] = values.m_as(u.m)
                missing[selected] = mask
            yield source, block, out * u.m, missing
