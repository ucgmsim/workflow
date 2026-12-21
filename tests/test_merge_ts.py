"""Tests for workflow.scripts.merge_ts."""

import numpy as np

from workflow.scripts.merge_ts import quantise_array


def test_quantise_array_nan_maps_to_fill_value() -> None:
    """NaN should map to 65535 and large finite values clip to 65534."""
    data = np.array([[[0.0, 1.0, np.nan, 1e9, -5.0]]], dtype=np.float32)
    quantised = quantise_array(data, 0.1)
    assert quantised.dtype == np.uint16
    assert quantised.ravel().tolist() == [0, 10, 65535, 65534, 0]
