"""Local complex response at a measured tone. All scores are advisory."""

from __future__ import annotations

import numpy as np

_HISTORICAL_THRESHOLD = 5.0
_MIN_SECOND_DIFFERENCES = 4
_MIN_POINTS = 3
_MAX_GAP = 1.8
_RADIUS = 2.55


def _segments(f, good, step):
    idx = np.flatnonzero(good)
    breaks = (np.diff(idx) != 1) | (np.diff(f[idx]) > _MAX_GAP * step)
    return np.split(idx, np.flatnonzero(breaks) + 1) if len(idx) else []


def _noise_floor(f, residual, good, step, sigma):
    """Reproduce the comparison's descriptive scores, never change fit weights."""
    parts = [np.diff(residual[idx], n=2) for idx in _segments(f, good, step)]
    diff = np.concatenate(parts) if parts else np.empty(0, complex)
    result = np.full(sigma.shape, np.nan)
    for k, delta in enumerate((diff.real, diff.imag)):
        floor = 0.0
        if len(delta) >= _MIN_SECOND_DIFFERENCES:
            floor = np.median(abs(delta - np.median(delta))) / (0.67448975 * np.sqrt(6))
        valid = np.isfinite(sigma[:, k]) & (sigma[:, k] > 0)
        fallback = floor if floor > 0 else np.nan
        if not floor and (valid & good).any():
            fallback = np.median(sigma[valid & good, k])
        result[:, k] = np.where(valid, np.maximum(sigma[:, k], floor), fallback)
    return result


def _operators(f, rf, step):
    h = (f - rf) / step
    tangent = np.linalg.pinv(np.vander(h, 3, increasing=True))[1] / step
    upper = np.searchsorted(h, 0.0)
    pos = np.zeros(len(f))
    if h[upper] == 0:
        pos[upper] = 1.0
    else:
        pos[upper] = -h[upper - 1] / (h[upper] - h[upper - 1])
        pos[upper - 1] = 1 - pos[upper]
    return np.stack([pos, tangent])


def split_response(frequency, rf, repeats):
    """Compare interleaved read means independently of any selection or model."""
    out = {"repeat_status": "unavailable"}
    if repeats is None or not np.isfinite(rf) or rf <= 0:
        return out
    order = np.argsort(frequency, kind="stable")
    f = np.asarray(frequency)[order]
    diff = np.diff(f)
    steps = diff[np.isfinite(diff) & (diff > 0)]
    if not steps.size:
        return out
    step = np.median(steps)
    pick = abs(f - rf) <= _RADIUS * step
    z = np.asarray(repeats)[order[pick]]
    local = f[pick]
    if (
        len(local) < _MIN_POINTS
        or not local[0] < rf < local[-1]
        or np.any(np.diff(local) > _MAX_GAP * step)
        or np.any(np.diff(local) <= 0)
        or not np.isfinite(z).all()
    ):
        return {"repeat_status": "insufficient_local_repeats"}
    weights = _operators(local, rf, step)[1]
    first, second = z.T @ weights
    tol = np.finfo(float).eps * np.linalg.norm(weights, 1)
    if abs(second) <= tol * abs(z[:, 1]).max():
        return {"repeat_status": "zero_reference_slope"}
    return {
        "repeat_status": "measured",
        "repeat_slope_error": abs(first - second) / abs(second),
        "repeat_slope_angle_deg": np.angle(first / second, deg=True)
        if abs(first)
        else np.nan,
    }


def _propagate(out, op, covariance):
    if covariance is not None and np.isfinite(covariance).all():
        # Independent LO steps. No matrix inversion or fabricated noise floor.
        for name, values in zip(("position", "slope"), op**2 @ covariance, strict=True):
            for key, value in zip(("var_i", "cov_iq", "var_q"), values, strict=True):
                out[f"{name}_{key}"] = value


def local_response(  # noqa: PLR0913 -- measured and modeled arrays, masks, errors and RF
    frequency, observed, predicted, rf, *, usable, inside, sigma, covariance=None
):
    """Measure both tangents on identical contiguous support around RF (Hz).

    Sigma has separate I and Q standard errors. Optional columns give
    the II, IQ, QQ covariance of each measured mean.
    The historical discrepancy score is separate from propagated covariance.
    """
    out = {"status": "no_contiguous_support"}
    if not np.isfinite(rf) or rf <= 0:
        return dict(out, status="missing_rf")
    order = np.argsort(frequency, kind="stable")
    f, z, p, good, span, unc = [
        np.asarray(x)[order]
        for x in (frequency, observed, predicted, usable, inside, sigma)
    ]
    inc = np.diff(f)
    valid = inc[np.isfinite(inc) & (inc > 0)]
    if not valid.size:
        return out
    step = np.median(valid)
    duplicate = np.r_[inc == 0, False] | np.r_[False, inc == 0]
    good = (
        good & np.isfinite(f) & (f > 0) & ~duplicate & np.isfinite(z) & np.isfinite(p)
    )
    noise = _noise_floor(f, z - p, good, step, unc)
    supported = good & np.all(np.isfinite(noise) & (noise > 0), axis=1)
    for idx in _segments(f, supported, step):
        pick = idx[abs(f[idx] - rf) <= _RADIUS * step]
        if len(pick) < _MIN_POINTS or not f[pick[0]] < rf < f[pick[-1]]:
            continue
        op = _operators(f[pick], rf, step)
        measured, slope = op @ z[pick]
        model, predicted_slope = op @ p[pick]
        error = np.array([measured - model, slope - predicted_slope])
        scale = np.sqrt(op**2 @ noise[pick] ** 2)
        scores = np.hypot(error.real / scale[:, 0], error.imag / scale[:, 1])
        domain = "in_fit_span" if span[pick].all() else "off_fit_span"
        if span[pick].any() and not span[pick].all():
            domain = "crosses_fit_span"
        out.update(
            domain=domain,
            n_samples=len(pick),
            local_low_hz=f[pick[0]],
            local_high_hz=f[pick[-1]],
            measured_i=measured.real,
            measured_q=measured.imag,
            predicted_i=model.real,
            predicted_q=model.imag,
            measured_slope_i_per_hz=slope.real,
            measured_slope_q_per_hz=slope.imag,
            predicted_slope_i_per_hz=predicted_slope.real,
            predicted_slope_q_per_hz=predicted_slope.imag,
            offset_noise_units=scores[0],
            slope_discrepancy_noise_units=scores[1],
            review=bool((scores >= _HISTORICAL_THRESHOLD).any()),
        )
        original = order[pick]
        _propagate(out, op, None if covariance is None else covariance[original])
        # A constant trace can acquire a roundoff-sized slope from the SVD.
        tol = np.finfo(float).eps * np.linalg.norm(op[1], 1)
        if (
            abs(slope) <= tol * abs(z[pick]).max()
            or abs(predicted_slope) <= tol * abs(p[pick]).max()
        ):
            return dict(out, status="zero_slope")
        ratio = slope / predicted_slope
        projected = error[0] * np.conj(slope) / abs(slope)
        out.update(
            status="measured",
            slope_ratio=abs(ratio),
            slope_angle_deg=np.angle(ratio, deg=True),
            model_slope_error=abs(slope - predicted_slope) / abs(slope),
            offset_parallel=projected.real,
            offset_perpendicular=projected.imag,
            slope_snr=abs(slope) / np.linalg.norm(scale[1]),
        )
        return out
    if good.any() and not supported.any():
        out["status"] = "missing_noise"
    return out
