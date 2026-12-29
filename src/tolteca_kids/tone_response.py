"""Advisory response diagnostics on the acquired Tune channel roster."""

from __future__ import annotations

import json
from collections import Counter
from itertools import groupby

import numpy as np
import xarray as xr
from astropy.table import Table

from tolteca_kidsproc.calibration import evaluate_calibration
from tolteca_kidsproc.model_flags import ModelFitFlag
from tolteca_kidsproc.tone_response import local_response, split_response

from ._response_traces import iter_sweep_traces

_SEVERE_ANGLE_DEG = 30
_RATIO_LIMIT = 2.0
_REVIEW_THRESHOLD = 5.0
_FLOATS = [
    "local_low_hz",
    "local_high_hz",
    "measured_i",
    "measured_q",
    "predicted_i",
    "predicted_q",
    "measured_slope_i_per_hz",
    "measured_slope_q_per_hz",
    "predicted_slope_i_per_hz",
    "predicted_slope_q_per_hz",
    "analytic_slope_i_per_hz",
    "analytic_slope_q_per_hz",
    "offset_noise_units",
    "slope_discrepancy_noise_units",
    "slope_ratio",
    "slope_angle_deg",
    "model_slope_error",
    "offset_parallel",
    "offset_perpendicular",
    "slope_snr",
    "repeat_slope_error",
    "repeat_slope_angle_deg",
    "position_var_i",
    "position_cov_iq",
    "position_var_q",
    "slope_var_i",
    "slope_cov_iq",
    "slope_var_q",
]


def _repeat_inputs(block):
    if "quality" not in block.tree["sweep"].children:
        return {}
    ds = block.tree["sweep/quality"].to_dataset(inherit=False)
    if "odd_i" not in ds:
        return {}
    halves = np.stack(
        (
            ds.odd_i.values + 1j * ds.odd_q.values,
            ds.even_i.values + 1j * ds.even_q.values,
        ),
        axis=-1,
    )
    return {
        int(c): (h, iq, ds.reads.values)
        for c, h, iq in zip(ds.chan.values, halves, ds.mean_iq_cov.values, strict=True)
    }


def _select(traces, rf):
    choices, reasons = [], set()
    for t in traces:
        if not t["resonator_ids"]:
            reasons.add(t["reason"] or "no_fit")
            continue
        f = t["frequency_hz"][t["in_fit_span"]]
        if len(f) and f.min() <= rf <= f.max():
            choices.append(t)
        else:
            reasons.add("probe_outside_fit_span")
    if len(choices) == 1:
        return choices[0], ""
    if choices:
        return None, "multiple_containing_fit_groups"
    return None, ",".join(sorted(reasons))


def _measure(t, rf, repeat):
    sigma = np.column_stack((t["sigma_i"], t["sigma_q"]))
    covariance = None
    if repeat is not None:
        _, iq, n = repeat
        scale = np.divide(n, n - 1, out=np.full(len(n), np.nan), where=n > 1)
        covariance = np.column_stack(
            (sigma[:, 0] ** 2 * scale, iq, sigma[:, 1] ** 2 * scale)
        )
    return local_response(
        t["frequency_hz"],
        t["measured"],
        t["predicted"],
        rf,
        usable=t["valid"] | t["extrapolated_valid"],
        inside=t["in_fit_span"],
        sigma=sigma,
        covariance=covariance,
    )


def _row(traces, rf, reason, repeat):
    first = traces[0]
    row = dict.fromkeys(_FLOATS, np.nan)
    row.update(
        chan=first["channel"],
        recorded_hz=first["probe_hz"],
        evaluation_hz=rf,
        n_valid=int(first["measured_valid"].sum()),
        n_spikes=int(first["spikes"].sum()),
        channel_quality_flag=first["channel_flag"]
        if first["channel_flag"] is not None
        else -1,
        group_quality_flag=-1,
        model_flag=-1,
        group_id="",
        n_fit=0,
        n_components=0,
        fit_status="unattempted",
        repeat_status="unavailable",
        domain="unavailable",
        review=False,
        severe=False,
        n_samples=0,
        status=reason,
        candidate_groups=json.dumps(
            [t["group_id"] for t in traces if t["resonator_ids"]]
        ),
        component_ids="[]",
    )
    if repeat is not None:
        row.update(split_response(first["frequency_hz"], rf, repeat[0]))
    if reason and reason != "no_eligible_groups":
        return row
    if not np.isfinite(rf) or rf <= 0:
        return dict(row, status="missing_rf")
    t, status = _select(traces, rf)
    if t is None:
        return dict(row, status=status)
    row.update(
        group_id=t["group_id"],
        fit_status=t["fit_status"],
        n_fit=int(t["fit_selected"].sum()),
        n_components=len(t["resonator_ids"]),
        component_ids=json.dumps(t["resonator_ids"]),
        group_quality_flag=t["group_flag"] if t["group_flag"] is not None else -1,
    )
    if t["fit_status"] != "optimizer_converged":
        return dict(row, status="optimizer_failed")
    row.update(_measure(t, rf, repeat))
    if row["status"] == "measured":
        row["status"] = "scored"
        row["severe"] = (
            not 1 / _RATIO_LIMIT < row["slope_ratio"] < _RATIO_LIMIT
            or abs(row["slope_angle_deg"]) >= _SEVERE_ANGLE_DEG
        )
    return row


def _analytic(table, result):
    use = table["fit_status"] == "optimizer_converged"
    if not use.any():
        return
    view = result.kids.model_fit
    tree = xr.DataTree.from_dict(
        {
            name: getattr(view, name).load()
            for name in ("fit", "samples", "joint", "chan_prop")
        }
    )
    slope = evaluate_calibration(
        tree,
        table["group_id"][use],
        table["chan"][use],
        table["evaluation_hz"][use],
        derivative=True,
    )
    table["analytic_slope_i_per_hz"][use] = slope.real
    table["analytic_slope_q_per_hz"][use] = slope.imag


def response_table(block, result, *, science_hz=None, report=None):
    """Return one row per acquired channel, with no changes to fitted products.

    Pass the block and its Python ModelFit result tree. Supply the row-matched
    calibration report for exported flags. Optional science_hz maps acquired
    channel IDs to verified science frequencies in Hz. An omitted channel in
    that mapping has no score. With no mapping, use the recorded Tune bank.
    """
    meta = block.meta
    for key, value in (
        ("uid_raw_obs", str(meta.uid_raw_obs)),
        ("network", int(meta.roach)),
        ("block", int(meta.block)),
    ):
        if result.attrs.get(key, value) != value:
            msg = "Model and measured block identities differ"
            raise ValueError(msg)
    repeat = _repeat_inputs(block)
    reason = result.attrs.get("unavailable_reason", "")
    rows = []
    for chan, group in groupby(
        iter_sweep_traces(block, result), key=lambda t: t["channel"]
    ):
        traces = list(group)
        rf = (
            traces[0]["probe_hz"]
            if science_hz is None
            else science_hz.get(chan, np.nan)
        )
        rows.append(
            _row(
                traces,
                float(rf) if rf is not None else np.nan,
                reason,
                repeat.get(chan),
            )
        )
    table = Table(rows=rows)
    if repeat and set(repeat) != set(table["chan"]):
        msg = "Repeat and measured channel identities differ"
        raise ValueError(msg)
    if science_hz is not None and set(science_hz).difference(table["chan"]):
        msg = "Science binding contains unknown channels"
        raise ValueError(msg)
    if report is not None:
        if not np.array_equal(report["chan"], table["chan"]) or not np.array_equal(
            report["f_in"], table["recorded_hz"]
        ):
            msg = "Calibration report and Tune channel identities differ"
            raise ValueError(msg)
        table["model_flag"] = np.asarray(report["flag"])
    if "quality" in result.children:
        props = result.kids.model_fit.chan_prop.sel(chan=np.asarray(table["chan"]))
        table["recovery_reason"] = props.recovery_reason.values.astype(str)
        table["calibration_group_id"] = props.group_id.values.astype(str)
    else:
        table["recovery_reason"] = "unavailable"
        table["calibration_group_id"] = ""
    table["warning"] = np.select(
        [
            table["status"] != "scored",
            (table["offset_noise_units"] >= _REVIEW_THRESHOLD)
            & (table["slope_discrepancy_noise_units"] >= _REVIEW_THRESHOLD),
            table["offset_noise_units"] >= _REVIEW_THRESHOLD,
            table["slope_discrepancy_noise_units"] >= _REVIEW_THRESHOLD,
        ],
        ["unavailable", "position_and_slope", "position_only", "slope_only"],
        default="unwarned",
    )
    table.meta.update(
        schema="tone_response/1",
        ratio_direction="measured/predicted",
        angle_direction="arg(measured/predicted) in degrees",
        repeat_direction="odd/even",
        missing_flag=-1,
        covariance="repeat mean, independent LO steps, no regularization",
        iq_units="raw reduced IQ",
        slope_units="raw reduced IQ/Hz",
        obsnum=int(meta.obsnum),
        network=int(meta.roach),
        block=int(meta.block),
        uid_raw_obs=str(meta.uid_raw_obs),
        frequency_source="acquired_tone" if science_hz is None else "science",
        internal_flags=result["quality"].attrs["flag_definitions"]
        if "quality" in result.children
        else "{}",
        model_flags=json.dumps({f.name: int(f) for f in ModelFitFlag}),
        acceptance="not_assessed",
    )
    _analytic(table, result)
    return table


def compare_passes(first, second, *, matches):
    """Compare two response tables using independently matched tone identities.

    Each match is (first channel, second channel, verified equal power). Both
    tables must have been evaluated at the same RF for each proposed pair.
    Return an explicit status for every proposed match. No channel numbers
    are implicitly paired. A shifted bank is recorded even at matched RF.
    """
    if (
        any(first.meta[key] != second.meta[key] for key in ("uid_raw_obs", "network"))
        or first.meta["block"] == second.meta["block"]
    ):
        msg = "Expected different passes of the same acquisition and network"
        raise ValueError(msg)
    a, b = ({int(row["chan"]): row for row in t} for t in (first, second))
    if len(a) != len(first) or len(b) != len(second):
        msg = "Duplicate measured channel identities"
        raise ValueError(msg)
    matches = list(matches)
    ca = Counter(i for i, _, _ in matches)
    cb = Counter(j for _, j, _ in matches)
    rows = []
    for i, j, power in matches:
        if power is not None and not isinstance(power, (bool, np.bool_)):
            msg = "Power agreement must be True, False, or None"
            raise ValueError(msg)
        x, y = a[i], b[j]
        row = {
            "first_chan": i,
            "second_chan": j,
            "first_hz": x["evaluation_hz"],
            "second_hz": y["evaluation_hz"],
            "bank_shift_hz": y["recorded_hz"] - x["recorded_hz"],
            "status": "compared",
            "slope_error": np.nan,
            "slope_angle_deg": np.nan,
            "first_model_error": np.nan,
        }
        if ca[i] != 1 or cb[j] != 1:
            row["status"] = "ambiguous_match"
        elif power is None or not power:
            row["status"] = "power_unverified" if power is None else "power_changed"
        elif (
            not np.isfinite(x["evaluation_hz"])
            or x["evaluation_hz"] != y["evaluation_hz"]
        ):
            row["status"] = "unmatched_rf"
        elif any(
            r["status"] != "scored" or r["domain"] != "in_fit_span" for r in (x, y)
        ):
            row["status"] = "unsupported_response"
        else:
            g, h = (
                complex(r["measured_slope_i_per_hz"], r["measured_slope_q_per_hz"])
                for r in (x, y)
            )
            p = complex(x["predicted_slope_i_per_hz"], x["predicted_slope_q_per_hz"])
            row.update(
                slope_error=abs(g - h) / abs(h),
                slope_angle_deg=np.angle(g / h, deg=True),
                first_model_error=abs(p - h) / abs(h),
            )
        rows.append(row)
    return Table(
        rows=rows,
        meta={
            "first_block": first.meta["block"],
            "second_block": second.meta["block"],
            "network": first.meta["network"],
            "uid_raw_obs": first.meta["uid_raw_obs"],
            "direction": "first/second",
        },
    )
