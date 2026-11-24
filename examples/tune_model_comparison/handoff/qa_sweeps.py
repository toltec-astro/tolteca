"""Reconstruct V3 sweep responses on the original acquired frequency samples."""

# ruff: noqa: INP001 -- executable comparison recipe, outside the package

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import xarray as xr

from tolteca_kids.model_fit import ModelFit
from tolteca_kids.sweep import ReducedSweepView
from tolteca_kids.sweep_check import SweepCheck
from tolteca_kidsproc.analysis import KidsModelAnalysis
from tolteca_kidsproc.calibration import evaluate_calibration

_CHANNEL_BY_STEP_NDIM = 2


def _observations(block, config):
    sweep = ReducedSweepView(block.tree["sweep"])
    real, imag = sweep.I, sweep.Q
    freq = sweep.frequency
    if real is None or imag is None or freq is None or real.dims != imag.dims:
        msg = "Tune QA requires aligned measured I/Q and frequency"
        raise ValueError(msg)
    channels = np.asarray(real.coords[real.dims[0]], dtype=int)
    frequency = np.asarray(freq.u.to("Hz").values, dtype=float)
    signal = real.values + 1j * imag.values
    if frequency.shape != signal.shape or frequency.ndim != _CHANNEL_BY_STEP_NDIM:
        msg = "Expected a channel-by-step reduced sweep"
        raise ValueError(msg)
    axis = block.chan_axis_table
    positions = {int(chan): pos for pos, chan in enumerate(axis["chan"])}
    if len(positions) != len(axis) or len(set(channels)) != len(channels):
        msg = "Duplicate acquired channel identities"
        raise ValueError(msg)
    axis = axis[[positions[int(chan)] for chan in channels]]
    probe = axis["f_chan"].to_value("Hz")
    valid = np.isfinite(frequency) & (frequency > 0) & np.isfinite(signal)
    valid &= np.asarray(axis["tone_mask"], dtype=bool)[:, None]
    alias = config.get("check_alias")
    if SweepCheck.result_path(alias=alias) in block.tree.children:
        check = SweepCheck.view(block.tree, alias=alias)
        spikes = np.asarray(check.mask_spike, dtype=bool)
        bad_channels = np.asarray(check.mask_chan_bad, dtype=bool)
        if spikes.shape != valid.shape or bad_channels.shape != channels.shape:
            msg = "SweepCheck masks do not align with acquired channel/step axes"
            raise ValueError(msg)
        valid &= ~spikes & ~bad_channels[:, None]
    elif alias is not None:
        msg = f"Selected SweepCheck result is absent: {alias}"
        raise ValueError(msg)

    sigma_i = sigma_q = np.full(frequency.shape, np.nan)
    if sweep.unc_I is not None and sweep.unc_Q is not None:
        axis = block.probe_axis
        mapper = axis.mapper
        counts = (
            mapper.get_arr(axis.data_source, mapper.schema.sample_end).values
            - mapper.get_arr(axis.data_source, mapper.schema.sample_start).values
        )
        if counts.shape != (frequency.shape[1],) or np.any(counts < 1):
            msg = "Repeat counts do not align with the measured sweep steps"
            raise ValueError(msg)
        sigma_i = sweep.unc_I.values / np.sqrt(counts)
        sigma_q = sweep.unc_Q.values / np.sqrt(counts)
    if config.get("use_uncertainty"):
        valid &= np.isfinite(sigma_i) & (sigma_i > 0)
        valid &= np.isfinite(sigma_q) & (sigma_q > 0)
    return channels, probe, frequency, signal, valid, sigma_i, sigma_q


def _rows_by_response(table):
    rows = defaultdict(list)
    if table is not None:
        keys = zip(table.group_id.values, table.chan.values, strict=True)
        for i, (gid, chan) in enumerate(keys):
            rows[str(gid), int(chan)].append(i)
    return dict(rows)


def _full_predictions(tables, fit_rows, channel_index, frequency):
    """Evaluate each group's released model with its recorded sweep history."""
    if not fit_rows:
        return {}
    groups, channels = zip(*fit_rows, strict=True)
    grid = frequency[[channel_index[c] for c in channels]]
    g, c, _ = np.broadcast_arrays(
        np.asarray(groups)[:, None], np.asarray(channels)[:, None], grid
    )
    positive = np.isfinite(grid) & (grid > 0)
    predicted = np.full(grid.shape, np.nan + 1j * np.nan)
    if positive.any():
        predicted[positive] = evaluate_calibration(
            tables, g[positive], c[positive], grid[positive]
        )
    return dict(zip(fit_rows, predicted, strict=True))


def _sample_masks(samples, rows, frequency, measured):
    """Recover fit selection on the original measured frequency grid."""
    selected = np.zeros(len(frequency), bool)
    if rows:
        idx = samples.sample_index.values[rows]
        if np.any((idx < 0) | (idx >= len(selected))) or len(np.unique(idx)) != len(
            idx
        ):
            msg = "Saved fit sample indices are outside or repeated within a response"
            raise ValueError(msg)
        fields = ((frequency, "frequency"), (measured.real, "I"), (measured.imag, "Q"))
        for raw, field in fields:
            if not np.array_equal(
                raw[idx], samples[field].values[rows], equal_nan=True
            ):
                msg = f"Saved fit {field} does not match the measured sweep"
                raise ValueError(msg)
        selected[idx] = samples.fit_selected.values[rows]
    return selected


def _span(frequency, plan, plan_rows, fit, fit_rows):
    if fit_rows:
        low = np.min(fit.f_min.values[fit_rows])
        high = np.max(fit.f_max.values[fit_rows])
        if np.isfinite(low) and np.isfinite(high) and low <= high:
            return low, high
        msg = "Saved fit has invalid measured frequency bounds"
        raise ValueError(msg)
    if plan_rows:
        start, stop = (
            plan.sample_start.values[plan_rows],
            plan.sample_stop.values[plan_rows],
        )
        if np.any(start < 0) or np.any(stop > len(frequency)) or np.any(start >= stop):
            msg = "Saved plan segment outside the measured sweep"
            raise ValueError(msg)
        covered = np.concatenate(
            [frequency[a:b] for a, b in zip(start, stop, strict=True)]
        )
        covered = covered[np.isfinite(covered) & (covered > 0)]
        if covered.size:
            return float(covered.min()), float(covered.max())
    return np.nan, np.nan


def _masks_by_group(frequency, spans):
    """Associate each measured frequency with its uniquely nearest fitted span."""
    distance = np.array(
        [
            np.maximum(np.maximum(low - frequency, frequency - high), 0.0)
            for low, high in spans.values()
        ]
    )
    distance[~np.isfinite(distance)] = np.inf
    nearest = np.min(distance, axis=0)
    unique = np.sum(distance == nearest, axis=0) == 1
    for gid, d in zip(spans, distance, strict=True):
        inside = d == 0
        owned = np.isfinite(d) & (d == nearest) & unique
        yield gid, inside, owned


def _fit_inputs(block, root):
    """Load the fit plan and its companion tables once per measured sweep."""
    plan = plan_quality = None
    if root is not None and "plan" in root.children:
        plan = root["plan"].to_dataset().load()
        if "plan_quality" in root.children:
            plan_quality = root["plan_quality"].to_dataset().load()
            for field in ("chan", "resonator_id", "group_id"):
                if not np.array_equal(plan[field].values, plan_quality[field].values):
                    msg = "Stored plan quality is not aligned with the fit plan"
                    raise ValueError(msg)
    fit = samples = tables = None
    if root is not None and KidsModelAnalysis.__module__ in root.children:
        view = ModelFit.view(block.tree)
        datasets = {
            key: getattr(view, key).load()
            for key in ("fit", "samples", "joint", "chan_prop")
        }
        tables = xr.DataTree.from_dict(datasets)
        fit, samples = datasets["fit"], datasets["samples"]
    return plan, plan_quality, tables, fit, samples


def _unavailable_reason(has_fit, has_prediction, planned_rows, plan_quality):
    if has_fit:
        return "" if has_prediction else "no_valid_in_span_prediction"
    if not planned_rows:
        return "no_modeled_response"
    if plan_quality is not None:
        statuses = set(plan_quality.fit_plan_status.values[planned_rows])
        if statuses and "eligible" not in statuses:
            return ",".join(sorted(statuses))
    return "planned_without_fit"


def iter_sweep_traces(block):
    """Yield one full raw-frequency I/Q trace per planned/fitted group and probe.

    `probe_hz` is the acquired tune block's tone. `measured_valid` applies the
    recorded acquisition/fit masks. `fit_selected` is the exact optimizer mask.
    `valid` also requires a finite prediction and a unique group spanning the
    frequency between the first and last fitted measurements. Thus gaps between
    two fitted windows can reveal a missed resonance. `extrapolated_valid`
    identifies other measured points uniquely nearest this response outside
    its fitted span. Group predictions in those wings are extrapolations.
    `sigma_i` and `sigma_q` are standard errors of the repeat means in raw IQ
    units. Missing uncertainties are NaN. No fit yields an unavailable row.
    """
    root_path = ModelFit.result_path()
    root = block.tree[root_path] if root_path in block.tree.children else None
    config = json.loads(root.attrs.get("config", "{}")) if root is not None else {}
    observations = _observations(block, config)
    channels, probes, frequencies, signals, masks, sigma_i, sigma_q = observations
    channel_index = {int(chan): i for i, chan in enumerate(channels)}
    plan, plan_quality, tables, fit, samples = _fit_inputs(block, root)
    planned, fitted, sampled = map(_rows_by_response, (plan, fit, samples))
    by_channel = defaultdict(list)
    for gid, chan in dict.fromkeys([*planned, *fitted]):
        if chan not in channel_index:
            msg = f"Model references a channel absent from the sweep: {chan}"
            raise ValueError(msg)
        by_channel[chan].append(gid)
    predicted = _full_predictions(tables, fitted, channel_index, frequencies)
    group_flags, channel_flags = {}, {}
    if root is not None and "quality" in root.children:
        quality = root["quality"].to_dataset().load()
        group_flags = dict(
            zip(
                map(str, quality.group_id.values),
                map(int, quality.group_flag.values),
                strict=True,
            )
        )
        channel_flags = dict(
            zip(
                map(int, quality.chan.values),
                map(int, quality.channel_flag.values),
                strict=True,
            )
        )

    for channel, ci in channel_index.items():
        frequency, measured = frequencies[ci], signals[ci]
        spans = {}
        for gid in by_channel[channel] or [""]:
            key = (gid, channel)
            spans[gid] = _span(frequency, plan, planned.get(key), fit, fitted.get(key))
        for gid, inside, owned in _masks_by_group(frequency, spans):
            key = (gid, channel)
            rows = fitted.get(key)
            selection = _sample_masks(samples, sampled.get(key), frequency, measured)
            prediction = (
                predicted[key]
                if rows
                else np.full(frequency.shape, np.nan + 1j * np.nan)
            )
            usable = masks[ci] & np.isfinite(prediction) & owned
            reason = _unavailable_reason(
                bool(rows), (usable & inside).any(), planned.get(key), plan_quality
            )
            if rows:
                components = dict(
                    zip(
                        map(str, fit.resonator_id.values[rows]),
                        fit.fr.values[rows],
                        strict=True,
                    )
                )
                status = str(fit.fit_status.values[rows[0]])
            else:
                components = {}
                status = ""
            planned_ids = []
            if key in planned:
                planned_ids = list(
                    dict.fromkeys(map(str, plan.resonator_id.values[planned[key]]))
                )
            yield {
                "group_id": gid,
                "channel": channel,
                "frequency_hz": frequency,
                "measured": measured,
                "predicted": prediction,
                "measured_valid": masks[ci],
                "valid": usable & inside,
                "extrapolated_valid": usable & ~inside,
                "in_fit_span": inside,
                "fit_selected": selection,
                "probe_hz": float(probes[ci]),
                "sigma_i": sigma_i[ci],
                "sigma_q": sigma_q[ci],
                "resonator_ids": list(components),
                "planned_resonator_ids": planned_ids,
                "resonance_hz": list(map(float, components.values())),
                "fit_status": status,
                "group_flag": group_flags.get(gid),
                "channel_flag": channel_flags.get(channel),
                "available": not reason,
                "reason": reason,
            }
