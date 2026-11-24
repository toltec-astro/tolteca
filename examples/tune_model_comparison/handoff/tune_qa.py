"""Inspect recorded tune sweeps against their exact bound models before mapmaking."""

# ruff: noqa: INP001 -- standalone handoff script

import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import astropy.units as u
import numpy as np
from qa_plots import curve, group_link, write_block, write_pages
from qa_scores import (
    EDGE_WIDTHS,
    REVIEW_SCORE,
    WINDOW_WIDTHS,
    correlate_traces,
    score_trace,
)
from qa_sweeps import iter_sweep_traces

from tolteca_datamodels.raw_obs_context import ArtifactBinding
from tolteca_datamodels.toltec import open_toltec_kids
from tolteca_datamodels.toltec.types import ToltecDataKind
from tolteca_kids.product import open_kids_product


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _clean(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_clean(v) for v in value]
    return value


def _science_lo(recorded, probe):
    """Return one block-wide RF reference and its provenance, or an explicit gap."""
    if not len(probe):
        return None, "missing_science_lo"
    if recorded is None:
        if "f_lo" not in probe.colnames:
            return None, "missing_science_lo"
        values = probe["f_lo"].to_value(u.Hz)
        source = "header_center"
    elif np.ndim(recorded) == 0:
        unit = recorded.u.unit if hasattr(recorded, "u") else u.Hz
        values = u.Quantity(np.asarray(recorded), unit or u.Hz).to_value(u.Hz)
        source = "recorded_scalar"
    else:
        # The fast probe table may sample only the start and end of a
        # nominal observation. Verify the actual LO for this whole block.
        start = int(min(probe["sample_start"]))
        end = int(max(probe["sample_end"]))
        if not 0 <= start < end <= recorded.size:
            msg = "Science LO sample bounds disagree with the acquired block"
            raise ValueError(msg)
        data = recorded.isel({recorded.dims[0]: slice(start, end)})
        values = u.Quantity(data.to_numpy(), recorded.u.unit or u.Hz).to_value(u.Hz)
        source = "recorded_samples"
    if not np.isfinite(values).all():
        return None, "nonfinite_science_lo"
    lo = np.unique(values)
    if len(lo) != 1:
        return None, "variable_science_lo"
    return float(lo[0]), source


def _science_tones(path, item, target_uid):
    """Absolute science RF uses the acquired tone and the observation's LO."""
    with open_toltec_kids(path) as raw:
        kids = raw.toltec_kids
        if kids.meta.interface != item.interface or kids.meta.uid_raw_obs != target_uid:
            msg = (
                f"Science acquisition disagrees with tune binding for {item.interface}"
            )
            raise ValueError(msg)
        tones = kids.get_chan_axis_table(block=int(item.block))
        probe = kids.get_probe_axis_table(block=int(item.block))
        lo, source = _science_lo(kids.f_lo, probe)
        channels = list(map(int, tones["chan"]))
        if len(set(channels)) != len(channels):
            msg = f"Ambiguous science channel IDs in {path}"
            raise ValueError(msg)
        if lo is None or "f_tone" not in tones.colnames:
            return dict.fromkeys(channels), lo, source
        freq = tones["f_tone"].to_value(u.Hz) + lo
        values = [float(f) if np.isfinite(f) else None for f in freq]
        return dict(zip(channels, values, strict=True)), lo, source


def _admission(rows):
    eligible = sum(row["eligible"] for row in rows)
    return {
        "detectors": len(rows),
        "eligible": eligible,
        "excluded": len(rows) - eligible,
        "by_status": dict(sorted(Counter(row["status"] for row in rows).items())),
    }


def _block_binding(model, cal, sweep, item, block):
    # The selected binding can explicitly choose an artifact storage copy.
    binding = (
        cal.model
        if block == cal.block
        else cal.model.model_copy(update={"source": None})
    )
    binding.resolve(model, raw_obs=sweep.raw_obs, interface=item.interface, block=block)
    ref = ArtifactBinding(
        **binding.model_dump(), interface=item.interface, scope=f"blocks/{block}"
    )
    path = ref.resolve_path(model)
    return {
        "block": block,
        "artifact": ref.model_dump(mode="json"),
        "path": str(path),
        "sha256": _digest(path),
    }


def _network(model, item, acq, target, detector_rows, bindings, directory):  # noqa: C901, PLR0913 -- ordered identity checks
    [sweep] = item.cal_items
    [cal] = sweep.data_items
    nw = int(item.interface.removeprefix("toltec"))
    selected = int(cal.block)
    tones, lo, lo_source = _science_tones(acq["timestream"], item, target.uid)
    detector = {row["channel"]: row for row in detector_rows}
    if len({r["apt_uid"] for r in detector_rows}) != len(detector_rows):
        msg = f"Ambiguous detector UIDs for {item.interface}"
        raise ValueError(msg)
    if not detector or set(tones) != set(detector):
        msg = f"APT channel IDs disagree with science acquisition on {item.interface}"
        raise ValueError(msg)
    with open_toltec_kids(acq["tune"]) as raw:
        if (
            raw.toltec_kids.meta.interface != item.interface
            or raw.toltec_kids.meta.uid_raw_obs != sweep.raw_obs.uid
        ):
            msg = f"{item.interface} tune acquisition differs from bound calibration"
            raise ValueError(msg)

    rows, traces, blocks = [], [], []
    with open_kids_product(model, interface=item.interface) as product:
        for block in product.toltec_kids.blocks:
            if not block.data_kind & ToltecDataKind.sweep:
                continue
            index = int(block.meta.block)
            science = index == selected
            blocks.append(_block_binding(model, cal, sweep, item, index))
            observed = set()
            for trace in iter_sweep_traces(block):
                channel = int(trace["channel"])
                tune_probe = trace["probe_hz"]
                if science:
                    if channel not in detector:
                        msg = f"Unacquired channel {channel} in {item.interface} fit"
                        raise ValueError(msg)
                    trace["probe_hz"] = tones[channel]
                result = score_trace(trace)
                result.update(
                    nw=nw,
                    block=index,
                    group_id=str(trace["group_id"]),
                    channel=channel,
                    available=bool(trace["available"]),
                    reason=trace["reason"],
                    probe_hz=trace["probe_hz"],
                    sweep_probe_hz=tune_probe,
                    probe_role=(
                        "Header-based science tone"
                        if lo_source == "header_center"
                        else "Science tone"
                    )
                    if science
                    else "Sweep center",
                    physical_uid=detector[channel]["apt_uid"] if science else None,
                    admission=detector[channel]["status"] if science else None,
                    eligible=detector[channel]["eligible"] if science else None,
                    resonator_ids=trace["resonator_ids"],
                    resonance_hz=trace["resonance_hz"],
                    fit_status=trace.get("fit_status"),
                    group_flag=trace.get("group_flag"),
                    channel_flag=trace.get("channel_flag"),
                )
                observed.add(channel)
                rows.append(result)
                traces.append(trace)
            if not observed:
                msg = f"No measured probes in {item.interface} sweep block {index}"
                raise ValueError(msg)
            if science and observed != set(detector):
                msg = f"Missing measured traces for acquired {item.interface} channels"
                raise ValueError(msg)
    ids = [block["block"] for block in blocks]
    if selected not in ids or len(ids) != len(set(ids)):
        msg = f"Missing or ambiguous selected tune block in {item.interface}"
        raise ValueError(msg)
    correlate_traces(rows, traces=traces)
    groups = _collect_groups(nw, selected, rows, traces, detector, bindings, directory)
    return {
        "nw": nw,
        "interface": item.interface,
        "tune": sweep.raw_obs.model_dump(mode="json"),
        "acquisition": acq,
        "science_block": int(item.block),
        "science_lo_hz": lo,
        "science_lo_source": lo_source,
        "selected_block": selected,
        "blocks": blocks,
        "admission": _admission(detector_rows),
    }, groups


def _collect_groups(nw, selected, rows, traces, detector, bindings, directory):  # noqa: PLR0913
    grouped, by_block = {}, defaultdict(dict)
    for result, trace in zip(rows, traces, strict=True):
        row = _clean(result)
        block, group, ch = row["block"], row["group_id"], row["channel"]
        # Preserve the absent group ID on each unmodeled channel's drill-down.
        key = json.dumps([group, ch] if not group else [group], separators=(",", ":"))
        identity = (block, key)
        if identity not in grouped:
            grouped[identity] = {
                "nw": nw,
                "block": block,
                "group_id": group,
                "channels": [],
                "traces": [],
                "selected": block == selected,
                "component_bindings": bindings.get((nw, block, group), []),
                "plot": group_link(nw, block, key),
            }
        group_row = grouped[identity]
        if ch in group_row["channels"]:
            msg = f"Duplicate probe {ch} in NW{nw}, block {block}, group {group}"
            raise ValueError(msg)
        group_row["channels"].append(ch)
        group_row["traces"].append(row)
        panel = by_block[block].setdefault(
            key,
            {
                "group_id": group,
                "traces": [],
                "component_bindings": group_row["component_bindings"],
            },
        )
        panel["traces"].append(curve(trace, row))
    for block, curves in by_block.items():
        write_block(directory, nw, block, curves)
    for group in grouped.values():
        _review(group)
        if group["selected"]:
            for row in group["traces"]:
                det = detector[row["channel"]]
                det["groups"].append(
                    {
                        "group_id": group["group_id"],
                        "plot": group["plot"],
                        "advisory": group["advisory"],
                        "unassessable": group["unassessable"],
                    }
                )
    return list(grouped.values())


_TIERS = (
    "In-span residual on multiple probes and sweeps",
    "In-span residual on multiple probes",
    "In-span residual repeated across sweeps",
    "In-span residual on one probe",
    "Tone or other residual advisory",
    "No scored advisory",
)
_OTHER_ADVISORY = 5


def _feature_tier(feature):
    if feature["domain"] != "in_fit_span":
        return _OTHER_ADVISORY
    if feature["neighbor_in_fit_span_channels"]:
        return 1 if feature["repeat_in_fit_span_channels"] else 2
    return 3 if feature["repeat_in_fit_span_channels"] else 4


def _review(group):  # noqa: C901 -- independent and overlapping review reasons
    scores, reasons = [], set()
    features = [f for r in group["traces"] for f in r["features"]]
    if features:
        reasons.add("structured_residual")
        scores.extend(f["score"] for f in features)
    if any(f["neighbor_channels"] for f in features):
        reasons.add("neighbor_at_same_rf")
    if any(f["repeat_channels"] for f in features):
        reasons.add("repeat_sweep_at_same_rf")
    if any(f.get("kind") == "sustained_edge" for f in features):
        reasons.add("sustained_edge")
    unassessable = False
    advisory = bool(features)
    for row in group["traces"]:
        tone = row["tone"]
        if row["status"] != "assessed" or not row["available"]:
            reasons.add("sweep_unassessable")
            unassessable = True
        if tone["status"] != "measured":
            reasons.add("tone_unassessable")
            unassessable = True
        if tone.get("domain") in ("off_fit_span", "crosses_fit_span"):
            reasons.add("tone_outside_fit_support")
            advisory = True
        scores.extend(
            v
            for v in (
                tone.get("offset_noise_units"),
                tone.get("slope_discrepancy_noise_units"),
            )
            if v is not None
        )
        if tone["review"]:
            reasons.add("tone_disagreement")
            advisory = True
    tier = min((_feature_tier(f) for f in features), default=5 if advisory else 6)
    score = max(scores, default=None)
    ranking_score = max(
        (f["score"] for f in features if _feature_tier(f) == tier), default=None
    )
    if tier >= _OTHER_ADVISORY:
        ranking_score = score
    group.update(
        channels=sorted(group["channels"]),
        reviews=sorted(reasons),
        advisory=advisory,
        unassessable=unassessable,
        score=score,
        evidence_tier=tier,
        evidence=_TIERS[tier - 1],
        ranking_score=ranking_score,
        eligible_channels=sum(bool(r["eligible"]) for r in group["traces"])
        if group["selected"]
        else None,
    )


def _report(model, context, channels, components, directory, manifest, model_index):  # noqa: C901, PLR0913
    rows = [_clean({k: row[k] for k in channels.colnames}) for row in channels]
    for row in rows:
        row["groups"] = []
    if len({(r["nw"], r["channel"]) for r in rows}) != len(rows):
        msg = "Duplicate acquired network/channel in detector admission ledger"
        raise ValueError(msg)
    bindings = defaultdict(list)
    for row in components:
        bindings[
            (int(row["nw"]), int(row["calibration_block"]), str(row["group_id"]))
        ].append(_clean(row))
    acqs = {a["interface"]: a for a in manifest}
    items = {item.interface: item for item in context.data_items}
    if (
        not items
        or set(items) != set(acqs)
        or len(acqs) != len(manifest)
        or len(items) != len(context.data_items)
    ):
        msg = "Target context and acquisition manifest must select identical networks"
        raise ValueError(msg)
    if {r["nw"] for r in rows} != {int(k.removeprefix("toltec")) for k in items}:
        msg = "Detector ledger and target context networks differ"
        raise ValueError(msg)
    networks, groups = [], []
    for interface, item in items.items():
        nw = int(interface.removeprefix("toltec"))
        network, members = _network(
            model,
            item,
            acqs[interface],
            context.raw_obs,
            [r for r in rows if r["nw"] == nw],
            bindings,
            directory,
        )
        networks.append(network)
        groups.extend(members)
    for row in rows:
        if not row["groups"]:
            msg = f"Missing selected tune group record for detector {row['apt_uid']}"
            raise ValueError(msg)
    groups.sort(
        key=lambda g: (
            g["score"] is None,
            -(g["score"] or 0),
            g["nw"],
            g["block"],
            g["group_id"],
            g["channels"],
        )
    )
    for rank, group in enumerate(groups, 1):
        group["raw_score_rank"] = rank
    groups.sort(
        key=lambda g: (
            g["evidence_tier"],
            g["ranking_score"] is None,
            -(g["ranking_score"] or 0),
            g["raw_score_rank"],
        )
    )
    tier_sizes = Counter()
    for rank, group in enumerate(groups, 1):
        tier_sizes[group["evidence_tier"]] += 1
        group["rank"] = rank
        group["rank_in_tier"] = tier_sizes[group["evidence_tier"]]
    index = Path(model_index).absolute()
    return {
        "schema": "toltec.tune_qa/1",
        "target": context.raw_obs.model_dump(mode="json"),
        "model": {
            "product": model.product.reference.model_dump(mode="json"),
            "run_uid": str(model.run.uid),
            "index_path": str(index),
            "index_sha256": _digest(index),
        },
        "score_settings": {
            "review_noise_units": REVIEW_SCORE,
            "window_widths": list(WINDOW_WIDTHS),
            "edge_widths": list(EDGE_WIDTHS),
            "tiers": list(_TIERS),
            "ranking": "Evidence tier, within-tier feature score, maximum discrepancy",
        },
        "admission": _admission(rows),
        "arrays": {
            str(a): _admission([r for r in rows if r["array"] == a])
            for a in sorted({r["array"] for r in rows})
        },
        "networks": networks,
        "detectors": rows,
        "groups": groups,
    }


def write_tune_qa(  # noqa: PLR0913 -- bound inputs and exact model index
    model, context, channels, components, output, *, manifest, model_index
):
    """Write a complete portable report or propagate the failure before mapmaking."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".tune-qa-") as tmp:
        directory = Path(tmp) / "report"
        directory.mkdir()
        report = _report(
            model, context, channels, components, directory, manifest, model_index
        )
        write_pages(directory, report)
        path = directory / "report.json"
        path.write_text(
            json.dumps(
                report, ensure_ascii=True, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        )
        receipt = {
            "report": f"{output.name}/report.json",
            "index": f"{output.name}/index.html",
            "report_sha256": _digest(path),
            "groups": len(report["groups"]),
            "review_groups": sum(g["advisory"] for g in report["groups"]),
            "unassessable_groups": sum(g["unassessable"] for g in report["groups"]),
            "eligible_detectors": report["admission"]["eligible"],
        }
        directory.rename(output)
    return receipt
