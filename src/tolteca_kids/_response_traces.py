"""Reconstruct V3 sweep responses on the original acquired frequency samples."""

# Adapted from the frozen examples/tune_model_comparison/handoff/qa_sweeps.py.

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import xarray as xr

from tolteca_kids.sweep import ReducedSweepView
from tolteca_kidsproc.analysis import KidsModelAnalysis
from tolteca_kidsproc.calibration import evaluate_calibration

from ._model_fit import measured_inputs


def _observations(block, root):
    config = json.loads(root.attrs["config"])
    sweep = ReducedSweepView(block.tree["sweep"])
    f, z, axis, mask, sigma, spikes = measured_inputs(
        block,
        sweep,
        check_alias=config.get("check_alias"),
        weighted=config.get("use_uncertainty", True),
        diagnostics=True,
    )
    channels = np.asarray(axis["chan"])
    if "input_mask" in root.children:
        saved = root["input_mask"]
        if not np.array_equal(saved.chan.values, channels) or not np.array_equal(
            saved.usable.values, mask
        ):
            msg = "Saved fit mask does not match the supplied sweep and check"
            raise ValueError(msg)
    if sigma is None:
        sigma = np.full((*f.shape, 2), np.nan)
    return channels, axis["f_chan"].to_value("Hz"), f, z, mask, sigma, spikes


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
    if "plan" in root.children:
        plan = root["plan"].to_dataset().load()
        if "plan_quality" in root.children:
            plan_quality = root["plan_quality"].to_dataset().load()
            for field in ("chan", "resonator_id", "group_id"):
                if not np.array_equal(plan[field].values, plan_quality[field].values):
                    msg = "Stored plan quality is not aligned with the fit plan"
                    raise ValueError(msg)
    fit = samples = tables = None
    if KidsModelAnalysis.__module__ in root.children:
        view = root.kids.model_fit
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


def iter_sweep_traces(block, root):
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
    channels, probes, frequencies, signals, masks, sigma, spikes = _observations(
        block, root
    )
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
    if "quality" in root.children:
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
            yield {
                "group_id": gid,
                "channel": channel,
                "frequency_hz": frequency,
                "measured": measured,
                "predicted": prediction,
                "measured_valid": masks[ci],
                "spikes": spikes[ci],
                "valid": usable & inside,
                "extrapolated_valid": usable & ~inside,
                "in_fit_span": inside,
                "fit_selected": selection,
                "probe_hz": float(probes[ci]),
                "sigma_i": sigma[ci, :, 0],
                "sigma_q": sigma[ci, :, 1],
                "resonator_ids": list(components),
                "fit_status": status,
                "group_flag": group_flags.get(gid),
                "channel_flag": channel_flags.get(channel),
                "reason": reason,
            }
