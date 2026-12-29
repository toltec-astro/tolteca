"""Adapt measured TolTEC sweep blocks to the generic fixed-group fitter."""

from __future__ import annotations

import numpy as np
import xarray as xr

from tolteca_kidsproc.analysis import KidsModelAnalysis
from tolteca_kidsproc.models import MIN_WINDOW_SAMPLES, KidsSweepModel
from tolteca_kidsproc.segmentation import group_intervals

from ._model_history import bind_analysis
from ._model_peak_links import make_peak_links
from .kids_find import KidsFind
from .model_fit_quality import model_fit_quality
from .power_setup import power_setup_diagnostics
from .sweep import ReducedSweepView
from .sweep_check import SweepCheck

_SWEEP_NDIM = 2
_MIN_SAMPLES = 3


def _sweep_arrays(sweep):
    """Read aligned I/Q and frequency while retaining acquired channel labels."""
    frequency, real, imag = sweep.frequency, sweep.I, sweep.Q
    if frequency is None or real is None or imag is None:
        msg = "Model fitting requires reduced I/Q and frequency arrays"
        raise ValueError(msg)
    return (
        frequency.u.to("Hz").values,
        real.values + 1j * imag.values,
        real.coords[real.dims[0]].values,
    )


def _plan_inputs(sweep, finding, fit_n_fwhm, mask):
    """Validate inputs independently of group iteration."""
    if not np.isfinite(fit_n_fwhm) or fit_n_fwhm <= 0:
        msg = "fit_n_fwhm must be finite and positive"
        raise ValueError(msg)
    frequency, signal, channels = _sweep_arrays(sweep)
    if frequency.ndim != _SWEEP_NDIM or frequency.shape != signal.shape:
        msg = "Plan construction requires channel-by-sample sweep arrays"
        raise ValueError(msg)
    usable = np.isfinite(frequency) & (frequency > 0) & np.isfinite(signal)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != frequency.shape:
            msg = "Plan mask must be boolean with the sweep shape"
            raise ValueError(msg)
        usable &= mask
    detected = finding.detected
    fr = detected["f"].to_value("Hz")
    qr = np.asarray(detected["Qr"])
    res_ids, groups = np.asarray(detected["idx"]), np.asarray(detected["group"])
    if len(set(res_ids)) != len(res_ids) or not np.all(
        np.isfinite(fr) & (fr > 0) & np.isfinite(qr) & (qr > 0)
    ):
        msg = "Finding candidates require unique IDs and positive fr/Qr"
        raise ValueError(msg)
    return frequency, usable, channels, fr, qr, res_ids, groups


def make_plan(sweep, finding, *, fit_n_fwhm, mask, frequency_bounds=None):
    """Close finding groups over support before selecting recorded channel samples."""
    frequency, usable, channels, fr, qr, res_ids, initial_groups = _plan_inputs(
        sweep, finding, fit_n_fwhm, mask
    )
    channel_min = np.min(np.where(usable, frequency, np.inf), axis=1)
    channel_max = np.max(np.where(usable, frequency, -np.inf), axis=1)
    half_widths = fit_n_fwhm * fr / qr
    bounds = (
        np.column_stack((fr - half_widths, fr + half_widths))
        if frequency_bounds is None
        else np.asarray(frequency_bounds, dtype=float)
    )
    groups = group_intervals(bounds, initial_groups)
    if np.any((fr < bounds[:, 0]) | (fr > bounds[:, 1])):
        msg = "Frequency support must contain each candidate's initial position"
        raise ValueError(msg)
    rows = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        candidates = np.flatnonzero(
            (channel_min <= np.max(bounds[members, 1]))
            & (channel_max >= np.min(bounds[members, 0]))
        )
        for ci in candidates:
            chan = channels[ci]
            segments = []
            union = np.zeros(frequency.shape[1], dtype=bool)
            for j in members:
                inside = (
                    (frequency[ci] >= bounds[j, 0])
                    & (frequency[ci] <= bounds[j, 1])
                    & usable[ci]
                )
                # A component with no usable samples in its own window does not
                # establish a measured channel association.
                if not np.any(inside & usable[ci]):
                    continue
                union |= inside
                edges = np.diff(np.r_[False, inside, False].astype(int))
                for start, stop in zip(
                    np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
                ):
                    segments.append(
                        {
                            "group_id": str(group),
                            "chan": chan,
                            "resonator_id": str(res_ids[j]),
                            "sample_start": start,
                            "sample_stop": stop,
                            "fr_initial": fr[j],
                            "r_initial": 1 / (2 * qr[j]),
                            "finding_group_id": str(initial_groups[j]),
                            "frequency_min": bounds[j, 0],
                            "frequency_max": bounds[j, 1],
                        }
                    )
            if np.count_nonzero(union & usable[ci]) >= _MIN_SAMPLES:
                rows.extend(segments)
    columns = {
        "group_id": str,
        "chan": channels.dtype,
        "resonator_id": str,
        "sample_start": int,
        "sample_stop": int,
        "fr_initial": float,
        "r_initial": float,
        "finding_group_id": str,
        "frequency_min": float,
        "frequency_max": float,
    }
    plan = xr.Dataset(
        {
            key: ("row", np.asarray([r[key] for r in rows], dtype=dtype))
            for key, dtype in columns.items()
        }
    )
    plan.fr_initial.attrs["units"] = "Hz"
    plan.r_initial.attrs["units"] = ""
    for name in ("frequency_min", "frequency_max"):
        plan[name].attrs["units"] = "Hz"
    plan.attrs.update(
        segmentation="overlapping_support",
        support_source="finding_linewidth" if frequency_bounds is None else "supplied",
        fit_n_fwhm=fit_n_fwhm,
        status="available"
        if rows
        else "no_usable_samples"
        if len(fr)
        else "no_candidates",
    )
    return plan


def _repeat_sigma(block, sweep, steps):
    """Return the standard errors used by the existing weighted fit."""
    probe = block.probe_axis
    mapper = probe.mapper
    counts = (
        mapper.get_arr(probe.data_source, mapper.schema.sample_end).values
        - mapper.get_arr(probe.data_source, mapper.schema.sample_start).values
    )
    if counts.shape != (steps,) or np.any(counts < 1):
        msg = "Sweep uncertainties require aligned positive repeat counts"
        raise ValueError(msg)
    sigma = np.stack((sweep.unc_I.values, sweep.unc_Q.values), axis=-1)
    return sigma / np.sqrt(counts)[None, :, None]


def measured_inputs(block, sweep, *, check_alias, weighted, diagnostics=False):
    """Use exactly the same measurements, channel IDs and masks for fitting and QA."""
    frequency, signal, channels = _sweep_arrays(sweep)
    if (
        frequency.shape != signal.shape
        or frequency.ndim != _SWEEP_NDIM
        or sweep.I.dims != sweep.Q.dims
    ):
        msg = "Expected channel-by-step measured I/Q and frequencies"
        raise ValueError(msg)
    mask = np.isfinite(frequency) & (frequency > 0) & np.isfinite(signal)
    spikes = np.zeros_like(mask)
    if SweepCheck.result_path(alias=check_alias) in block.tree.children:
        check = SweepCheck.view(block.tree, alias=check_alias)
        spikes = np.asarray(check.mask_spike, dtype=bool)
        bad = np.asarray(check.mask_chan_bad, dtype=bool)
        if spikes.shape != mask.shape or bad.shape != channels.shape:
            msg = "SweepCheck masks do not align with acquired channels and steps"
            raise ValueError(msg)
        mask &= ~spikes & ~bad[:, None]
    elif check_alias is not None:
        msg = "The selected SweepCheck result is absent"
        raise ValueError(msg)
    axis = sweep.chan_axis_table
    if not np.array_equal(channels, axis["chan"]) or len(set(channels)) != len(
        channels
    ):
        msg = "Measured and acquired channels require matching unique identities"
        raise ValueError(msg)
    mask &= np.asarray(axis["tone_mask"], bool)[:, None]
    sigma = None
    if (
        (weighted or diagnostics)
        and sweep.unc_I is not None
        and sweep.unc_Q is not None
    ):
        sigma = _repeat_sigma(block, sweep, signal.shape[-1])
    if weighted:
        if sigma is None:
            msg = "Weighted ModelFit requires sweep repeat uncertainties"
            raise ValueError(msg)
        mask &= np.all(np.isfinite(sigma) & (sigma > 0), axis=-1)
    return frequency, signal, axis, mask, sigma, spikes


def fit_python(block, config, plan):
    """Compute first, then return a self-contained result for atomic installation."""
    sweep = ReducedSweepView(block.tree["sweep"])
    frequency, signal, axis, mask, sigma, _ = measured_inputs(
        block, sweep, check_alias=config.check_alias, weighted=config.use_uncertainty
    )
    result = xr.DataTree()
    result.attrs.update(
        config=config.model_dump_json(),
        uid_raw_obs=str(block.meta.uid_raw_obs),
        network=int(block.meta.roach),
        block=int(block.meta.block),
    )
    result["input_mask"] = xr.Dataset(
        {"usable": (("chan", "step"), mask)}, coords={"chan": np.asarray(axis["chan"])}
    )
    if plan is None:
        path = KidsFind.result_path(alias=config.finding_alias)
        if (
            path in block.tree.children
            and "unavailable_reason" in block.tree[path].attrs
        ):
            result.attrs.update(
                plan_source="kids_find",
                unavailable_reason=block.tree[path].attrs["unavailable_reason"],
            )
            return result
        finding = KidsFind.view(block.tree, alias=config.finding_alias)
        plan = make_plan(sweep, finding, fit_n_fwhm=config.fit_n_fwhm, mask=mask)
        origin = "kids_find"
    else:
        origin = "supplied"
    analysis, history = bind_analysis(block, config.analysis or KidsModelAnalysis())
    screened = screen_plan(
        plan, frequency, signal, axis["chan"], mask=mask, analysis=analysis
    )
    result.attrs.update(sweep_history=history, plan_source=origin)
    result["plan"] = xr.DataTree(dataset=plan.copy(deep=True))
    result["plan_quality"] = screened[
        [
            "group_id",
            "chan",
            "resonator_id",
            "fit_eligible",
            "fit_residual_dof",
            "fit_plan_status",
        ]
    ]
    if not screened.fit_eligible.values.any():
        result.attrs["unavailable_reason"] = (
            "no_eligible_groups"
            if plan.sizes["row"]
            else plan.attrs.get("status", "empty_plan")
        )
        return result
    # Preserve measured IQ units and phase. No normalized or interpolated
    # quality-check samples are used as independent measurements.
    payload = sweep.data_source.assign_coords(frequency=sweep.frequency)
    analysis(
        payload.kids.sweep,
        plan.isel(row=np.flatnonzero(screened.fit_eligible.values)),
        mask=mask,
        sigma=sigma,
        probe_frequency=axis["f_chan"].to_value("Hz"),
        output=result,
    )
    if origin == "kids_find":
        result["peak_links"] = make_peak_links(finding, result.kids.model_fit.fit)
    power = None
    if config.power_setup is not None:
        power = power_setup_diagnostics(
            axis["f_chan"].to_value("Hz"),
            axis["f_tone"].to_value("Hz"),
            axis["tone_amp"],
            axis["tone_phase"],
            axis["tone_mask"],
            meta=block.meta,
            config=config.power_setup,
            channels=axis["chan"],
        )
        power.attrs["purpose"] = "acquired_sweep"
        result["power"] = power
    result["quality"] = model_fit_quality(result.kids.model_fit, config.quality, power)
    return result


def screen_plan(  # noqa: PLR0913 -- measured plan, samples, identity, mask and model
    plan, frequency, signal, channels, *, mask, analysis
):
    """Retain undersampled groups as unattempted instead of aborting a network.

    Parameter counts come from the same physical model used by the fitter.
    There is no refit with fewer parameters and no change to the fit windows.
    The original plan retains every group and its residual degrees of freedom;
    channels without another usable model receive the usual no-model flag.
    """
    plan = plan.copy(deep=True)
    eligible = np.ones(plan.sizes["row"], dtype=bool)
    dof = np.zeros(plan.sizes["row"], dtype=int)
    invalid_start = np.zeros_like(eligible)
    unsupported = np.zeros_like(eligible)
    if len(np.unique(channels)) != len(channels):
        msg = "Duplicate acquired channels in fit input"
        raise ValueError(msg)
    lookup = {int(c): i for i, c in enumerate(channels)}
    for gid in dict.fromkeys(plan.group_id.values.tolist()):
        rows = np.flatnonzero(plan.group_id.values == gid)
        selected = plan.isel(row=rows)
        chans = list(dict.fromkeys(selected.chan.values.tolist()))
        resonators = list(dict.fromkeys(selected.resonator_id.values.tolist()))
        frequencies = []
        for channel in chans:
            if channel not in lookup:
                msg = "Fit plan refers to a channel absent from the measured sweep"
                raise ValueError(msg)
            ci = lookup[channel]
            keep = np.zeros(frequency.shape[1], dtype=bool)
            for row in rows[plan.chan.values[rows] == channel]:
                start, stop = int(plan.sample_start[row]), int(plan.sample_stop[row])
                if not 0 <= start < stop <= len(keep):
                    msg = "Fit plan segment outside the acquired samples"
                    raise ValueError(msg)
                keep[start:stop] = True
            keep &= mask[ci] & np.isfinite(signal[ci]) & np.isfinite(frequency[ci])
            keep &= frequency[ci] > 0
            frequencies.append(frequency[ci, keep])
        if any(len(f) < MIN_WINDOW_SAMPLES or np.ptp(f) == 0 for f in frequencies):
            unsupported[rows] = True
            eligible[rows] = False
            continue
        first = [
            int(np.flatnonzero(selected.resonator_id.values == r)[0])
            for r in resonators
        ]
        associations = np.array(
            [
                [
                    bool(
                        np.any(
                            (selected.chan.values == c)
                            & (selected.resonator_id.values == r)
                        )
                    )
                    for r in resonators
                ]
                for c in chans
            ]
        )
        model = KidsSweepModel(
            selected.fr_initial.values[first],
            1 / (2 * selected.r_initial.values[first]),
            frequencies,
            associations=associations,
            gain_family=analysis.gain_family,
            nonlinear=analysis.nonlinear,
            nonlinear_branch=analysis.nonlinear_branch,
        )
        degrees = 2 * sum(map(len, frequencies)) - len(model.names)
        dof[rows] = degrees
        qr = 1 / (2 * selected.r_initial.values)
        lo, hi = analysis.qr_bounds
        invalid_start[rows] = not np.all(np.isfinite(qr) & (qr >= lo) & (qr <= hi))
        eligible[rows] = (degrees > 0) & ~invalid_start[rows]
    plan["fit_eligible"] = ("row", eligible)
    plan["fit_residual_dof"] = ("row", dof)
    plan["fit_plan_status"] = (
        "row",
        np.select(
            [unsupported, invalid_start, eligible],
            ["insufficient_frequency_support", "initial_qr_out_of_bounds", "eligible"],
            default="insufficient_residual_dof",
        ),
    )
    return plan
