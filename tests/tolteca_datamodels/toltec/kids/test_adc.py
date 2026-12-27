"""Regression tests for decoded Header.Toltec.AdcSnapData counts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tolteca_datamodels.toltec.kids.adc import adc_snap_frac

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@pytest.mark.parametrize("dtype", ["int16", ">i2", "int32", "float32"])
def test_adc_rail_to_rail(dtype: str) -> None:
    # A second four-bit shift would incorrectly report only 6.25% usage.
    snapshots = np.array([[-2048, 2047], [2047, -2048]], dtype=dtype)
    assert adc_snap_frac(snapshots) == 4095 / 4096


def test_adc_averages_snapshot_spans() -> None:
    # Each snapshot has its own DC offset. Pooling would yield 4095 counts.
    snapshots = [[-2048, -1024], [2047, -1]]
    assert adc_snap_frac(snapshots) == 0.375
    assert adc_snap_frac([[-500, -500], [500, 500]]) == 0.0


@pytest.mark.parametrize(
    "snapshots",
    [
        [0, 1],
        [[], []],
        [[0, 1]],
        [[-32768, 32752], [0, 0]],
        [[0, 2048], [0, 0]],
        [[0, -2049], [0, 0]],
        [[0, np.nan], [0, 0]],
        [[0, 0.5], [0, 0]],
        np.ma.masked_equal([[0, 1], [2, 3]], 1),
    ],
)
def test_adc_invalid_snapshots(snapshots: ArrayLike) -> None:
    with pytest.raises(ValueError, match="ADC"):
        adc_snap_frac(snapshots)
