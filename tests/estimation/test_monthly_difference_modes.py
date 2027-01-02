"""Independent signed adjacent-difference covariance fixtures."""

import numpy as np
import pytest

from pygeoid.estimation._monthly_difference_modes import _monthly_difference_modes


def test_negative_neighbour_covariance_and_cancelled_shared_unknown():
    months = ((2023, 12), (2024, 1), (2024, 2))
    # Three independent local errors and a common unknown calibration.
    matrices = [[1, 0, 0, 9], [0, 2, 0, 9], [0, 0, 3, 9]]
    formal = np.diag([1, 1, 1, np.nan])
    calibrated = np.diag([4, 4, 4, np.nan])
    result = _monthly_difference_modes(
        [(m, [r]) for m, r in zip(months, matrices, strict=True)],
        channels=["C"],
        source_ids=["Dec", "Jan", "Feb", "common"],
        formal=formal,
        calibrated=calibrated,
    )
    # Independent D=C_later-C_earlier: Jan's response of 2 enters
    # neighbouring rows with opposite sign, hence -4 covariance.
    np.testing.assert_array_equal(result.response, [[-1, 2, 0, 0], [0, -2, 3, 0]])
    np.testing.assert_allclose(result.formal, [[5, -4], [-4, 13]], rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        result.calibrated, [[20, -16], [-16, 52]], rtol=0, atol=8e-14
    )
    assert result.rows == ((months[0], months[1], "C"), (months[1], months[2], "C"))
    assert result.month_states == ("available",) * 3


def test_multi_channel_joint_covariance_and_unresolved_source():
    m1, m2 = (2024, 1), (2024, 2)
    result = _monthly_difference_modes(
        [(m1, [[1, 5], [0, 1]]), (m2, [[2, 5], [3, 2]])],
        channels=["C", "S"],
        source_ids=["known", "unknown"],
        formal=[[4, 0], [0, np.nan]],
        calibrated=None,
    )
    np.testing.assert_array_equal(result.response, [[1, 0], [3, 1]])
    np.testing.assert_array_equal(result.formal, [[4, 12], [12, np.nan]])
    assert result.calibrated is None
    assert result.rows == ((m1, m2, "C"), (m1, m2, "S"))


def test_explicit_gap_and_mask_do_not_bridge():
    months = tuple((2024, m) for m in range(1, 8))
    values = [[[1]], [[2]], None, [[4]], [[5]], [[6]], [[8]]]
    result = _monthly_difference_modes(
        list(zip(months, values, strict=True)),
        channels=["C"],
        source_ids=["s"],
        formal=[[1]],
        calibrated=None,
        masked=[months[4]],
    )
    assert result.month_states == (
        "available",
        "available",
        "missing",
        "available",
        "masked",
        "available",
        "available",
    )
    assert result.pair_states == (
        "available",
        "missing",
        "missing",
        "masked",
        "masked",
        "available",
    )
    assert result.rows == ((months[0], months[1], "C"), (months[5], months[6], "C"))
    np.testing.assert_array_equal(result.response, [[1], [2]])
    np.testing.assert_array_equal(result.formal, [[1, 2], [2, 4]])


@pytest.mark.parametrize(
    "rows",
    [
        [((2024, 1), [[1]]), ((2024, 3), [[2]])],
        [((2024, 2), [[1]]), ((2024, 1), [[2]])],
        [((2024, 1), [[1]]), ((2024, 1), [[2]])],
        [((2024, 13), [[1]])],
        [((2024, 1), [[np.nan]])],
        [((2024, 1), [[1, 2]])],
    ],
)
def test_invalid_labels_and_responses(rows):
    with pytest.raises(ValueError):
        _monthly_difference_modes(
            rows, channels=["C"], source_ids=["s"], formal=[[1]], calibrated=None
        )


def test_empty_output_and_invalid_covariance_even_without_pairs():
    result = _monthly_difference_modes(
        [((9999, 12), [[0]])],
        channels=["C"],
        source_ids=["s"],
        formal=[[0]],
        calibrated=None,
    )
    assert result.rows == () and result.response.shape == (0, 1)
    assert result.formal.shape == (0, 0)
    with pytest.raises(ValueError):
        _monthly_difference_modes(
            [], channels=["C"], source_ids=["s"], formal=[[-1]], calibrated=None
        )
    with pytest.raises(ValueError, match="Masked"):
        _monthly_difference_modes(
            [((2024, 1), None)],
            channels=["C"],
            source_ids=["s"],
            formal=[[1]],
            calibrated=None,
            masked=[(2024, 1)],
        )


def test_unrepresentable_factor_cannot_erase_an_unknown_mode():
    small = np.finfo(np.longdouble).tiny
    if float(small) != 0:
        pytest.skip("Long double has the binary64 exponent range")
    with pytest.raises(ValueError, match="Unrepresentable"):
        _monthly_difference_modes(
            [((2025, 1), [[small]]), ((2025, 2), [[0]])],
            channels=["C"],
            source_ids=["source"],
            formal=[[np.nan]],
            calibrated=None,
        )
