"""Passive sweep diagnostics. No detector or gain decisions are made here."""

from __future__ import annotations

import warnings

import numpy as np
import xarray as xr

_ADC_MIN = -2048
_ADC_MAX = 2047
_MIN_TONES = 8
_MIN_SPLIT_READS = 4
_COMMON_RMS_DB = 0.03
_REPEAT_RATIO = 8.0


def _median(values, axis):
    # A missing repeat or a fully masked tone is unknown, never a zero residual.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _adc(snapshot):
    """Acquisition snapshots, interleaved signed ADC counts already right aligned."""
    stats = {}
    if snapshot is None:
        return stats
    codes = np.asarray(snapshot, dtype=float)
    if codes.ndim != 2 or not codes.size or codes.shape[1] % 2:  # noqa: PLR2004
        return stats
    valid = np.all(
        np.isfinite(codes)
        & (codes >= _ADC_MIN)
        & (codes <= _ADC_MAX)
        & (codes == np.trunc(codes)),
        axis=1,
    )
    stats["adc_valid"] = ("snapshot", valid)
    for name, samples in (("i", codes[:, ::2]), ("q", codes[:, 1::2])):
        for key, values in (
            ("rail_low", (samples == _ADC_MIN).sum(axis=1)),
            ("rail_high", (samples == _ADC_MAX).sum(axis=1)),
            (
                "headroom",
                np.minimum(
                    samples.min(axis=1) - _ADC_MIN, _ADC_MAX - samples.max(axis=1)
                ),
            ),
            ("rms", np.sqrt(np.mean(samples**2, axis=1))),
        ):
            stats[f"adc_{name}_{key}"] = ("snapshot", np.where(valid, values, np.nan))
    i, q = (a - a.mean(axis=1, keepdims=True) for a in (codes[:, ::2], codes[:, 1::2]))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (i * q).mean(axis=1) / (i.std(axis=1) * q.std(axis=1))
    stats["adc_iq_corr"] = ("snapshot", np.where(valid, rho, np.nan))
    return stats


def _record_halves(j, z, mean, iq_cov, odd, even):  # noqa: PLR0913 -- output arrays share the step index
    """Record the unbiased covariance of the mean and independent read halves."""
    iq_cov[j] = ((z.real - mean.real) * (z.imag - mean.imag)).mean(axis=0) / (
        len(z) - 1
    )
    if len(z) >= _MIN_SPLIT_READS:
        odd[j] = z[::2].mean(axis=0)
        even[j] = z[1::2].mean(axis=0)


def repeat_quality(  # noqa: C901, PLR0913 -- acquisition arrays and their metadata
    i_data,
    q_data,
    slices,
    frequency,
    enabled,
    expected,
    snapshot,
    counter,
    *,
    timestamps=None,
    period=None,
    response_repeats=False,
):
    """Measure complex scatter and common read fluctuations before discarding repeats.

    Inputs are sample-major, frequency is nominal RF in Hz. The common-mode
    reference omits the February interference band and a guard band on each side.
    Keep continuous scores so thresholds can be replayed without modifying fits.
    """
    enabled = np.asarray(enabled, bool)
    reference = enabled & ((frequency < 820e6) | (frequency > 835e6))  # noqa: PLR2004
    counts = np.array([s.stop - s.start for s in slices])
    noise = np.full((len(slices), len(enabled)), np.nan)
    common = np.full(len(slices), np.nan)
    phase = common.copy()
    bad = np.zeros(len(slices), dtype=int)
    deviations = []
    if response_repeats:
        iq_cov = np.full_like(noise, np.nan)
        odd = np.full_like(noise, np.nan + 1j * np.nan, dtype=complex)
        even = odd.copy()
    for j, part in enumerate(slices):
        z = np.asarray(i_data[part], dtype=float) + 1j * np.asarray(
            q_data[part], dtype=float
        )
        good = np.isfinite(z).all(axis=0)
        bad[j] = np.sum(enabled & ~good)
        if counts[j] < 2:  # noqa: PLR2004
            continue
        z[:, ~good] = np.nan
        mean = z.mean(axis=0)
        if response_repeats:
            _record_halves(j, z, mean, iq_cov, odd, even)
        delta = abs(z - mean)
        deviations.append(delta)
        use = reference & good & (abs(mean) > 0) & (abs(z) > 0).all(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            noise[j] = z.std(axis=0, ddof=1) / abs(mean) / np.sqrt(counts[j])
            noise[j, abs(mean) == 0] = np.nan
        if use.sum() >= _MIN_TONES:
            rel = z[:, use] / mean[use]
            common[j] = np.median(20 * np.log10(abs(rel)), axis=1).std()
            phase[j] = np.median(np.angle(rel, deg=True), axis=1).std()
    peak = np.full(len(enabled), np.nan)
    if deviations:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            peak = np.nanpercentile(np.concatenate(deviations), 99, axis=0)
    scale = _median(peak[enabled], 0) if enabled.any() else np.nan
    ratio = peak / scale if scale > 0 else np.full_like(peak, np.nan)
    stats = {
        "reads": ("probe", counts),
        "expected_reads": int(expected or -1),
        "count_mismatch": (
            "probe",
            counts != expected if expected else np.full(len(counts), np.nan),
        ),
        "nonfinite_tones": ("probe", bad),
        "common_rms_db": ("probe", common),
        "common_phase_rms_deg": ("probe", phase),
        "repeat_fraction": (("chan", "probe"), noise.T),
        "repeat_p99_ratio": ("chan", ratio),
        "rf_hz": ("chan", frequency),
        "enabled": ("chan", enabled),
        "common_reference": ("chan", reference),
        **_adc(snapshot),
    }
    if response_repeats:
        for key, values in (
            ("mean_iq_cov", iq_cov),
            ("odd_i", odd.real),
            ("odd_q", odd.imag),
            ("even_i", even.real),
            ("even_q", even.imag),
        ):
            stats[key] = (("chan", "probe"), values.T)
    if counter is not None:
        diff = np.diff(np.asarray(counter, dtype=np.int64)) % 2**32
        jumps = np.r_[False, diff != 1]
        stats["packet_breaks"] = (
            "probe",
            [int(jumps[s.start + 1 : s.stop].sum()) for s in slices],
        )
    if timestamps is not None and period is not None:
        stats["max_cadence_error_s"] = (
            "probe",
            [
                np.max(abs(np.diff(timestamps[s]) - period))
                if s.stop - s.start > 1
                else np.nan
                for s in slices
            ],
        )
    # Empirical February reference thresholds. These are never fit vetoes.
    stats["common_above_003_db"] = (
        "probe",
        np.where(np.isfinite(common), common > _COMMON_RMS_DB, np.nan),
    )
    stats["repeat_above_8x"] = (
        "chan",
        np.where(np.isfinite(ratio) & enabled, ratio > _REPEAT_RATIO, np.nan),
    )
    return xr.Dataset(stats, attrs={"schema": "tolteca_kids.repeat_quality/1"})


def network_trace(signal, enabled):
    """Median tone-relative level and median signed per-tone increments."""
    usable = np.isfinite(signal) & (abs(signal) > 0) & enabled[:, None]
    db = 20 * np.log10(np.where(usable, abs(signal), np.nan))
    rel = db - _median(db, 1)[:, None]
    count = usable.sum(axis=0)
    level = _median(rel, 0)
    level[count < _MIN_TONES] = np.nan
    level -= _median(level, 0)
    pairs = usable[:, 1:] & usable[:, :-1]
    jumps = _median(np.diff(db, axis=1), 0)
    angles = np.angle(signal[:, 1:] * np.conj(signal[:, :-1]), deg=True)
    angles = _median(np.where(pairs, angles, np.nan), 0)
    few = pairs.sum(axis=0) < _MIN_TONES
    jumps[few] = np.nan
    angles[few] = np.nan
    return xr.Dataset(
        {
            "usable_tones": ("probe", count),
            "level_db": ("probe", level),
            "delta_db": ("probe", np.r_[np.nan, jumps]),
            "delta_deg": ("probe", np.r_[np.nan, angles]),
        }
    )


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def vna_intervals(trace, threshold):
    """Record consecutive low settings and identify runs with two measured anchors."""
    trace.attrs["vna_drop_db"] = threshold
    level = trace.level_db.values
    low = level < -threshold
    length = np.zeros(len(low), dtype=int)
    closed = np.zeros_like(low)
    for a, b in _runs(low):
        length[a:b] = b - a
        closed[a:b] = a > 0 and b < len(low) and np.isfinite(level[[a - 1, b]]).all()
    trace["lo_low"] = ("probe", low)
    trace["lo_run_length"] = ("probe", length)
    trace["lo_bracketed"] = ("probe", closed)


def repair_vna(signal, frequency, trace):
    """Interpolate only between immediately bracketing good samples on the same tone."""
    output = signal.copy()
    filled = np.zeros(signal.shape, bool)
    closed = trace.lo_bracketed.values
    for a, b in _runs(closed):
        grid = frequency[:, a - 1 : b + 1]
        good = np.isfinite(signal[:, [a - 1, b]]).all(axis=1) & (
            abs(signal[:, [a - 1, b]]) > 0
        ).all(axis=1)
        good &= np.isfinite(grid).all(axis=1) & (np.diff(grid, axis=1) > 0).all(axis=1)
        f = grid[good]
        w = (f[:, 1:-1] - f[:, 0, None]) / (f[:, -1, None] - f[:, 0, None])
        output[good, a:b] = (1 - w) * signal[good, a - 1, None] + w * signal[
            good, b, None
        ]
        filled[good, a:b] = True
    return output, filled


def candidate_quality(centers, frequency, trace):
    """Nearest flagged RF sample across overlapping probes, with its run provenance."""
    low = trace.lo_low.values
    rows, cols = np.nonzero(
        np.broadcast_to(low, frequency.shape) & np.isfinite(frequency)
    )
    shape = len(centers)
    if not rows.size:
        return {
            "lo_distance_hz": np.full(shape, np.nan),
            "lo_run_length": np.zeros(shape, int),
            "lo_edge": np.zeros(shape, bool),
            "lo_repaired": np.zeros(shape, bool),
        }
    freq = frequency[rows, cols]
    order = np.argsort(freq)
    pos = np.searchsorted(freq[order], centers)
    left = order[np.maximum(0, pos - 1)]
    right = order[np.minimum(pos, len(order) - 1)]
    idx = np.where(abs(freq[left] - centers) <= abs(freq[right] - centers), left, right)
    col = cols[idx]
    return {
        "lo_distance_hz": abs(freq[idx] - centers),
        "lo_run_length": trace.lo_run_length.values[col],
        "lo_edge": ~trace.lo_bracketed.values[col],
        "lo_repaired": trace.lo_filled.values[rows[idx], col]
        if "lo_filled" in trace
        else np.zeros(shape, bool),
    }
