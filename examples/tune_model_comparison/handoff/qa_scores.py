"""Advisory checks on full complex tune sweeps, expressed in measured sweep units."""
# ruff: noqa: INP001 -- Script modules are imported by the standalone handoff driver.

import numpy as np

# These are review-list settings, not calibrated statistical significance or cuts.
REVIEW_SCORE = 5.0
WINDOW_WIDTHS = (3, 5, 9)
EDGE_WIDTHS = (5, 9)
QUADRATIC_TERMS = 3
MIN_SECOND_DIFFERENCES = 4


def _segments(mask, frequency, spacing):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    breaks = (np.diff(indices) > 1) | (np.diff(frequency[indices]) > 1.8 * spacing)
    return np.split(indices, np.flatnonzero(breaks) + 1)


def _arrays(trace):
    f = np.asarray(trace["frequency_hz"], dtype=float)
    if f.ndim != 1:
        msg = "Expected one independent sweep-frequency axis per probe"
        raise ValueError(msg)
    order = np.argsort(f, kind="stable")
    f = f[order]

    def field(key, dtype, default):
        value = trace.get(key)
        if value is None:
            value = default
        arr = np.asarray(value, dtype=dtype)
        return np.broadcast_to(arr, f.shape)[order]

    observed = field("measured", complex, np.nan)
    model = field("predicted", complex, np.nan)
    inside = field("valid", bool, default=False)
    outside = field("extrapolated_valid", bool, default=False)
    measured = field("measured_valid", bool, default=True) & np.isfinite(observed)
    # Repeated coordinates do not add independent support for a feature.
    duplicate = np.zeros(len(f), dtype=bool)
    duplicate[:-1] |= f[:-1] == f[1:]
    duplicate[1:] |= f[:-1] == f[1:]
    usable = (
        (inside | outside) & measured & np.isfinite(f) & np.isfinite(model) & ~duplicate
    )
    increments = np.diff(f[np.isfinite(f)])
    increments = increments[increments > 0]
    spacing = float(np.median(increments)) if len(increments) else np.nan
    segments = _segments(usable, f, spacing)
    residual = np.full(observed.shape, complex(np.nan, np.nan))
    np.subtract(observed, model, out=residual, where=usable)
    # An empirical per-quadrature noise floor resists under-reported repeat errors.
    # Second differences remove a linear local trend; sqrt(6) converts white-noise
    # differences to per-point units. The resulting scores are descriptive.
    parts = [np.diff(residual[g], n=2) for g in segments]
    noise = []
    for key, part in (("sigma_i", "real"), ("sigma_q", "imag")):
        sigma = field(key, float, np.nan)
        delta = getattr(np.concatenate(parts), part) if parts else np.empty(0)
        floor = 0.0
        if len(delta) >= MIN_SECOND_DIFFERENCES:
            floor = np.median(abs(delta - np.median(delta))) / (0.67448975 * np.sqrt(6))
        formal = np.isfinite(sigma) & (sigma > 0)
        if floor > 0:
            fallback = floor
        elif np.any(formal & usable):
            fallback = np.median(sigma[formal & usable])
        else:
            fallback = np.nan
        noise.append(np.where(formal, np.maximum(sigma, floor), fallback))
    sigma = np.stack(noise, axis=1)
    scale_ok = np.isfinite(sigma).all(axis=1) & (sigma > 0).all(axis=1)
    return (
        f,
        observed,
        model,
        inside,
        measured,
        sigma,
        spacing,
        _segments(usable & scale_ok, f, spacing),
    )


def _local_features(frequency, z, sigma, inside, spacing):
    """Three neighboring windows compare the center with a line between its flanks."""
    features = []
    residual = np.column_stack((z.real, z.imag))
    for width in WINDOW_WIDTHS:
        if len(frequency) < 3 * width:
            continue
        # (candidate center, measured frequency sample, I/Q component)
        windows = np.lib.stride_tricks.sliding_window_view(residual, 3 * width, axis=0)
        windows = np.moveaxis(windows, 1, 2)
        left = np.median(windows[:, :width], axis=1)
        right = np.median(windows[:, -width:], axis=1)
        frequencies = np.lib.stride_tricks.sliding_window_view(frequency, 3 * width)
        lrf = np.median(frequencies[:, :width], axis=1)
        rrf = np.median(frequencies[:, -width:], axis=1)
        fraction = (frequencies[:, width : 2 * width] - lrf[:, None]) / (rrf - lrf)[
            :, None
        ]
        contrast = windows[:, width : 2 * width] - (
            left[:, None] + fraction[..., None] * (right - left)[:, None]
        )
        # Normalize by a typical *per-sample* measured noise. Do not infer an
        # independent-sample significance gain from averaging neighboring bins.
        local_sigma = np.lib.stride_tricks.sliding_window_view(sigma, 3 * width, axis=0)
        scale = np.sqrt(np.mean(local_sigma**2, axis=-1))
        contrast /= scale[:, None]
        average = contrast.mean(axis=1)
        score = np.linalg.norm(average, axis=1)
        centers = np.flatnonzero(score >= REVIEW_SCORE)
        for n in centers:
            direction = average[n] / score[n]
            if (
                np.count_nonzero(contrast[n] @ direction >= REVIEW_SCORE / 2)
                < (2 * width + 2) // 3
            ):
                continue
            support = slice(n, n + 3 * width)
            core = frequency[n + width : n + 2 * width]
            domain = "in_fit_span" if inside[support].all() else "off_fit_span"
            if inside[support].any() and not inside[support].all():
                domain = "crosses_fit_span"
            features.append(
                {
                    "kind": "localized_contrast",
                    "frequency_hz": float(core[width // 2]),
                    "low_hz": float(core[0]),
                    "high_hz": float(core[-1]),
                    "spacing_hz": spacing,
                    "score": float(score[n]),
                    "n_samples": width,
                    "domain": domain,
                    "neighbor_channels": [],
                    "repeat_channels": [],
                }
            )
    return features


def _sustained_edges(frequency, z, sigma, inside, spacing):
    """Locate a jump between adjacent bins that persists on both sides.

    Estimate a separate linear trend on either side from the median of
    within-side differences. Both the immediate jump and the sustained offset,
    extrapolated to the same midpoint, must agree along the same I/Q direction.
    """
    values = np.column_stack((z.real, z.imag))
    diff = np.diff(values, axis=0) / (np.diff(frequency)[:, None] / spacing)
    features = []
    for width in EDGE_WIDTHS:
        if len(frequency) < 2 * width:
            continue
        rf = np.lib.stride_tricks.sliding_window_view(frequency, 2 * width)
        midpoint = (rf[:, width - 1] + rf[:, width]) / 2
        h = (rf - midpoint[:, None]) / spacing
        signal = np.lib.stride_tricks.sliding_window_view(values, 2 * width, axis=0)
        slopes = np.lib.stride_tricks.sliding_window_view(diff, 2 * width - 1, axis=0)
        left_slope = np.median(slopes[:, :, : width - 1], axis=-1)
        right_slope = np.median(slopes[:, :, width:], axis=-1)
        left = signal[:, :, :width] - left_slope[:, :, None] * h[:, None, :width]
        right = signal[:, :, width:] - right_slope[:, :, None] * h[:, None, width:]
        level = np.median(right, axis=-1) - np.median(left, axis=-1)
        jump = right[:, :, 0] - left[:, :, -1]
        errors = np.lib.stride_tricks.sliding_window_view(sigma, 2 * width, axis=0)
        scale = np.sqrt(np.mean(errors**2, axis=-1))
        level_norm = level / scale
        magnitude = np.linalg.norm(level_norm, axis=1)
        direction = np.divide(
            level_norm,
            magnitude[:, None],
            out=np.zeros_like(level_norm),
            where=magnitude[:, None] > 0,
        )
        jump_scale = np.hypot(errors[:, :, width - 1], errors[:, :, width])
        projected_jump = np.sum(direction * jump / jump_scale, axis=1)
        scores = np.minimum(magnitude, projected_jump)
        for i in np.flatnonzero(scores >= REVIEW_SCORE):
            # A glitch in one bin can bias a short local trend estimate.
            # Away from its two edge bins the change must still be present.
            sustained = np.median(right[i, :, 1:], axis=-1) - np.median(
                left[i, :, :-1], axis=-1
            )
            if np.sum(direction[i] * sustained / scale[i]) < REVIEW_SCORE:
                continue
            support = inside[i : i + 2 * width]
            domain = "crosses_fit_span" if support.any() else "off_fit_span"
            if support.all():
                domain = "in_fit_span"
            features.append(
                {
                    "kind": "sustained_edge",
                    "frequency_hz": float(midpoint[i]),
                    "low_hz": float(rf[i, width - 1]),
                    "high_hz": float(rf[i, width]),
                    "spacing_hz": spacing,
                    "score": float(scores[i]),
                    "n_samples": 2 * width,
                    "domain": domain,
                    "neighbor_channels": [],
                    "repeat_channels": [],
                }
            )
    return features


def _separate_features(candidates):
    # Keep multiple disjoint features and merge overlapping signatures/scale choices.
    selected = []
    for feature in sorted(candidates, key=lambda item: -item["score"]):
        if all(
            feature["kind"] != old["kind"]
            or feature["high_hz"] < old["low_hz"]
            or feature["low_hz"] > old["high_hz"]
            for old in selected
        ):
            selected.append(feature)
    return selected


def _tone(arrays, probe):
    f, observed, model, inside, _, sigma, spacing, segments = arrays
    tone = {
        "status": "no_contiguous_support",
        "probe_hz": None,
        "review": False,
        "repeat": [],
    }
    if probe is None or not np.isfinite(probe):
        tone["status"] = "missing_probe"
        return tone
    tone["probe_hz"] = float(probe)
    for segment in segments:
        if not f[segment[0]] <= probe <= f[segment[-1]]:
            continue
        # Only interpolate and estimate a local slope across measured, contiguous
        # samples bracketing the actual probe. Comparing identical local derivative
        # estimators on the data and model avoids a curvature-dependent mismatch.
        pick = segment[np.abs(f[segment] - probe) <= 2.55 * spacing]
        if len(pick) < QUADRATIC_TERMS or not (f[pick[0]] < probe < f[pick[-1]]):
            continue
        h = (f[pick] - probe) / spacing
        design = np.vander(h, QUADRATIC_TERMS, increasing=True)
        operator = np.linalg.pinv(design)
        measured_slope = operator[1] @ observed[pick]
        predicted_slope = operator[1] @ model[pick]
        # Prefer the original value at coincident RF; otherwise linearly
        # interpolate between only the two immediately bracketing measurements.
        upper = np.searchsorted(h, 0.0)
        interp = np.zeros(len(pick))
        if h[upper] == 0:
            interp[upper] = 1.0
        else:
            interp[upper] = -h[upper - 1] / (h[upper] - h[upper - 1])
            interp[upper - 1] = 1.0 - interp[upper]
        observed_at = interp @ observed[pick]
        model_at = interp @ model[pick]
        # Slope initially uses one sweep-bin as the frequency unit.
        errors = np.sqrt((np.stack([interp, operator[1]]) ** 2) @ (sigma[pick] ** 2))
        delta = np.array([observed_at - model_at, measured_slope - predicted_slope])
        mismatch = np.hypot(delta.real / errors[:, 0], delta.imag / errors[:, 1])
        ratio = measured_slope / predicted_slope if abs(predicted_slope) > 0 else None
        domain = "in_fit_span" if inside[pick].all() else "off_fit_span"
        if inside[pick].any() and not inside[pick].all():
            domain = "crosses_fit_span"
        tone.update(
            status="measured",
            domain=domain,
            n_samples=len(pick),
            measured_i=float(observed_at.real),
            measured_q=float(observed_at.imag),
            predicted_i=float(model_at.real),
            predicted_q=float(model_at.imag),
            measured_slope_i_per_hz=float(measured_slope.real / spacing),
            measured_slope_q_per_hz=float(measured_slope.imag / spacing),
            predicted_slope_i_per_hz=float(predicted_slope.real / spacing),
            predicted_slope_q_per_hz=float(predicted_slope.imag / spacing),
            slope_ratio=float(abs(ratio)) if ratio is not None else None,
            slope_angle_deg=float(np.angle(ratio, deg=True))
            if ratio is not None and abs(ratio)
            else None,
            offset_noise_units=float(mismatch[0]),
            slope_discrepancy_noise_units=float(mismatch[1]),
            review=bool(np.any(mismatch >= REVIEW_SCORE)),
        )
        return tone
    return tone


def score_trace(trace):
    """Score all valid frequencies for one fitted group and probe."""
    arrays = _arrays(trace)
    f, observed, model, inside, measured, sigma, spacing, segments = arrays
    candidates = []
    for segment in segments:
        residual = observed[segment] - model[segment]
        samples = (f[segment], residual, sigma[segment], inside[segment], spacing)
        candidates.extend(_local_features(*samples))
        candidates.extend(_sustained_edges(*samples))
    n = sum(len(segment) for segment in segments)
    n_inside = sum(int(inside[segment].sum()) for segment in segments)
    return {
        "status": "assessed"
        if any(len(s) >= 3 * min(WINDOW_WIDTHS) for s in segments)
        else "insufficient_support",
        "n_measured": int(measured.sum()),
        "n_scored": n,
        "n_in_fit_span": n_inside,
        "n_off_fit_span": n - n_inside,
        "spacing_hz": spacing if np.isfinite(spacing) else None,
        "features": _separate_features(candidates),
        "tone": _tone(arrays, trace.get("probe_hz")),
    }


def _overlapping_pairs(events):
    events.sort(key=lambda entry: entry[0]["low_hz"])
    tolerance = max(feature["spacing_hz"] for feature, _ in events)
    for i, (left, a) in enumerate(events):
        for j in range(i + 1, len(events)):
            right, b = events[j]
            gap = right["low_hz"] - left["high_hz"]
            if gap > tolerance:
                break
            if gap <= max(left["spacing_hz"], right["spacing_hz"]):
                yield left, a, right, b


def _match_features(rows):
    """Match in absolute RF, allowing different signs and I/Q phase on each probe."""
    networks = {}
    for row in rows:
        for feature in row["features"]:
            feature.update(
                neighbor_channels=[],
                repeat_channels=[],
                neighbor_in_fit_span_channels=[],
                repeat_in_fit_span_channels=[],
            )
            networks.setdefault(row["nw"], []).append((feature, row))
    for events in networks.values():
        for left, a, right, b in _overlapping_pairs(events):
            comparable = (
                left["domain"] == right["domain"] == "in_fit_span"
                and left["kind"] == right["kind"]
            )
            for this, other, other_row in ((left, right, b), (right, left, a)):
                if a["block"] == b["block"]:
                    if a["channel"] == b["channel"]:
                        continue
                    kind = "neighbor"
                    entry = int(other_row["channel"])
                else:
                    kind = "repeat"
                    entry = {
                        "block": int(other_row["block"]),
                        "channel": int(other_row["channel"]),
                        "frequency_hz": other["frequency_hz"],
                        "association": "same_rf",
                    }
                this[f"{kind}_channels"].append(entry)
                if comparable:
                    this[f"{kind}_in_fit_span_channels"].append(entry)
        for feature, _ in events:
            feature["neighbor_channels"] = sorted(set(feature["neighbor_channels"]))
            feature["neighbor_in_fit_span_channels"] = sorted(
                set(feature["neighbor_in_fit_span_channels"])
            )


def _association(row, trace, other, other_trace, probe):
    uid, other_uid = row.get("physical_uid"), other.get("physical_uid")
    if uid is not None and other_uid is not None:
        return "physical_uid" if uid == other_uid else None

    # In the absence of a physical identity, require a common fitted resonance.
    # An overlapping sweep index is insufficient.
    def nearest(t):
        rf = np.asarray(t.get("resonance_hz", []), dtype=float)
        rf = rf[np.isfinite(rf)]
        return rf[np.argmin(abs(rf - probe))] if len(rf) else np.nan

    resolution = max(row.get("spacing_hz") or 0, other.get("spacing_hz") or 0)
    if resolution > 0 and abs(nearest(trace) - nearest(other_trace)) <= 2 * resolution:
        return "unique_rf_overlap"
    return None


def _compare_slopes(tone, other, alternate, association):
    result = {
        "block": int(other["block"]),
        "channel": int(other["channel"]),
        "association": association,
        "probe_hz": tone["probe_hz"],
    }
    for label in ("measured", "predicted"):
        i, q = f"{label}_slope_i_per_hz", f"{label}_slope_q_per_hz"
        z = complex(tone[i], tone[q])
        ref = complex(alternate[i], alternate[q])
        result[f"{label}_slope_amplitude_ratio"] = (
            float(abs(z / ref)) if abs(ref) else None
        )
        result[f"{label}_slope_angle_deg"] = (
            float(np.angle(z / ref, deg=True)) if abs(z) and abs(ref) else None
        )
    return result


def _repeat_tones(rows, traces):
    """Compare each probe's slopes at its actual RF in independently measured sweeps."""
    span = np.full((len(traces), 2), np.nan)
    for idx, trace in enumerate(traces):
        f = np.asarray(trace["frequency_hz"])
        inside = trace.get("valid")
        if inside is not None and np.any(inside):
            v = f[np.asarray(inside, dtype=bool)]
            span[idx] = np.min(v), np.max(v)
    nets = np.array([r["nw"] for r in rows])
    blocks = np.array([r["block"] for r in rows])
    for n, row in enumerate(rows):
        tone = row["tone"]
        tone.update(repeat=[], repeat_status="no_match")
        if tone["status"] != "measured" or tone["domain"] != "in_fit_span":
            tone["repeat_status"] = "tone_unavailable_or_extrapolated"
            continue
        probe = tone["probe_hz"]
        candidates = np.flatnonzero(
            (nets == row["nw"])
            & (blocks != row["block"])
            & (span[:, 0] <= probe)
            & (probe <= span[:, 1])
        )
        matches = {}
        for idx in candidates:
            other = rows[idx]
            association = _association(row, traces[n], other, traces[idx], probe)
            if association is None:
                continue
            alternate = _tone(_arrays(traces[idx]), probe)
            if (
                alternate["status"] == "measured"
                and alternate["domain"] == "in_fit_span"
            ):
                matches.setdefault(other["block"], []).append(
                    (other, alternate, association)
                )
        for choices in matches.values():
            verified = [entry for entry in choices if entry[2] == "physical_uid"]
            accepted = verified or choices
            if len(accepted) != 1:
                tone["repeat_status"] = "ambiguous_match"
                continue
            tone["repeat"].append(_compare_slopes(tone, *accepted[0]))
            tone["repeat_status"] = "compared"


def correlate_traces(rows, traces=None):
    """Annotate review records in place with cross-probe/second-sweep evidence.

    Frequency coincidence alone establishes no detector identity. Matched slope
    ratios divide this sweep's slope by the other sweep's slope at the same RF.
    """
    if traces is not None and len(rows) != len(traces):
        msg = "Tune trace and result counts differ"
        raise ValueError(msg)
    _match_features(rows)
    if traces is not None:
        _repeat_tones(rows, traces)
    return rows
