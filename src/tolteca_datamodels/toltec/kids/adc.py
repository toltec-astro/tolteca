"""Full-scale usage from TolTEC ADC snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

_ADC_CODES = 2**12
_N_SNAPSHOTS = 2


def adc_snap_frac(adc_snap: ArrayLike) -> float:
    """Return the mean peak-to-peak span as a fraction of ADC full scale.

    Each row of Header.Toltec.AdcSnapData is one interleaved I/Q snapshot
    at file open or close. Tlaloc's adc_read already shifts the hardware words
    right by four bits. Use the stored signed 12-bit counts directly.

    A rail-to-rail span is 4095/4096. This is distinct from the fraction of
    samples at a rail. Decode legacy packed words before calling this function.
    """
    counts = np.asarray(adc_snap)
    if counts.shape[:-1] != (_N_SNAPSHOTS,) or not counts.size:
        msg = "Expected two nonempty ADC snapshots (open and close)"
        raise ValueError(msg)
    if np.ma.is_masked(adc_snap) or counts.dtype.kind not in "iuf":
        msg = "Expected unmasked numeric ADC counts"
        raise ValueError(msg)

    # Convert values numerically so wider or byte-swapped storage is safe.
    counts = counts.astype(np.float64, copy=False)
    if not np.all(
        (counts >= -_ADC_CODES // 2)
        & (counts < _ADC_CODES // 2)
        & (counts == np.trunc(counts))
    ):
        msg = "Expected decoded signed 12-bit ADC counts"
        raise ValueError(msg)
    return float(np.ptp(counts, axis=1).mean() / _ADC_CODES)
