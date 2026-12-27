"""Regression tests for decoded Header.Toltec.AdcSnapData counts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from tolteca_datamodels.toltec.kids.adc import adc_snap_frac

if TYPE_CHECKING:
    from pathlib import Path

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


def test_adc_accessor_optional() -> None:
    acc = xr.Dataset().toltec_kids
    assert acc.adc_snap is None
    assert acc.adc_snap_frac is None


def test_adc_accessor_from_netcdf(tmp_path: Path) -> None:
    path = tmp_path / "adc.nc"
    field = "Header.Toltec.AdcSnapData"
    counts = np.array([[-2048, 2047], [0, 1024]], dtype=np.int16)
    ds = xr.Dataset(
        {
            field: (("adcSnapDim", "adcSnapDataDim"), counts),
            "Data.Toltec.Is": (("time", "iqlen"), np.zeros((2, 4))),
        },
    )
    ds.to_netcdf(path)
    with xr.open_dataset(path) as raw:
        acc = raw.toltec_kids
        assert acc.adc_snap is not None
        assert not acc.adc_snap.variable._in_memory
        assert acc.adc_snap_frac == (4095 + 1024) / (2 * 4096)
        assert not raw["Data.Toltec.Is"].variable._in_memory
