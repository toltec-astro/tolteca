"""Regression tests for advisory checks before Citlali."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "examples/tune_model_comparison/handoff/qa_scores.py"
)
SPEC = importlib.util.spec_from_file_location("qa_scores", SOURCE)
QA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QA)


def trace():
    rf = np.arange(201, dtype=float) * 1000 + 611e6
    band = np.ones(len(rf), dtype=bool)
    model = (1 + 2j) * ((rf - rf.mean()) / 1000)
    return {
        "frequency_hz": rf,
        "measured": model.copy(),
        "predicted": model,
        "measured_valid": band.copy(),
        "valid": band.copy(),
        "extrapolated_valid": ~band,
        "sigma_i": np.ones(len(rf)),
        "sigma_q": np.ones(len(rf)),
        "probe_hz": rf[100],
        "resonance_hz": [rf[90]],
    }


def record(t, block=1, channel=425, group="196"):
    return dict(nw=2, block=block, channel=channel, group_id=group, **QA.score_trace(t))


def test_localized_features_survive_constant_or_linear_baseline_and_offspan():
    t = trace()
    f = t["frequency_hz"]
    residual = (f - f.mean()) * 0.04 - 900j
    residual[30:34] += 45j
    residual[164:169] -= 28
    t["measured"] += residual
    t["valid"][:50] = False
    t["extrapolated_valid"][:50] = True
    result = QA.score_trace(t)
    loc = result["features"]
    assert any(
        f[28] <= c["frequency_hz"] <= f[35] and c["domain"] == "off_fit_span"
        for c in loc
    )
    assert any(
        f[162] <= c["frequency_hz"] <= f[170] and c["domain"] == "in_fit_span"
        for c in loc
    )
    assert not any(f[65] < c["frequency_hz"] < f[140] for c in loc)
    # A smooth local discrepancy still appears in the independent tone test.
    assert result["tone"]["status"] == "measured"
    assert result["tone"]["review"]


def test_tone_estimates_use_same_local_operator_and_skip_invalid_gap():
    t = trace()
    t["measured"] *= 2j
    f = t["frequency_hz"]
    t["probe_hz"] = (f[95] + f[96]) / 2
    score = QA.score_trace(t)["tone"]
    assert score["slope_ratio"] == pytest.approx(2)
    assert score["slope_angle_deg"] == pytest.approx(90)
    assert score["measured_i"] == pytest.approx(t["measured"][95:97].real.mean())
    t["measured_valid"][94:97] = False
    assert QA.score_trace(t)["tone"]["status"] == "no_contiguous_support"


def test_masked_bands_and_duplicate_bins_supply_no_false_support():
    t = trace()
    t["measured"][40:48] += 100
    t["measured_valid"][40:48] = False
    t["measured"][79:83] += 100
    t["frequency_hz"][79:83] = t["frequency_hz"][79]
    result = QA.score_trace(t)
    assert result["features"] == []


def test_probe_crossconfirmation_allows_opposite_sign_and_reindexed_second_sweep():
    one, neighbor, earlier = trace(), trace(), trace()
    one["measured"][50:54] += 24j
    neighbor["measured"][50:54] -= 42j
    earlier["measured"][50:54] += 31
    # A changed probe in block zero can still measure block one's operating RF.
    earlier["probe_hz"] += 15000
    earlier["measured"] *= 2
    rows = [
        record(one),
        record(neighbor, channel=424),
        record(earlier, block=0, channel=427),
    ]
    QA.correlate_traces(rows, [one, neighbor, earlier])
    assert any(
        424 in f["neighbor_channels"]
        and any(x["channel"] == 427 for x in f["repeat_channels"])
        for f in rows[0]["features"]
    )
    (comp,) = rows[0]["tone"]["repeat"]
    assert comp["association"] == "unique_rf_overlap"
    assert comp["probe_hz"] == one["probe_hz"]
    assert comp["measured_slope_amplitude_ratio"] == pytest.approx(0.5)
    # Both later probes see the same resonance. The frequency-only match is ambiguous.
    assert rows[2]["tone"]["repeat"] == []
    assert rows[2]["tone"]["repeat_status"] == "ambiguous_match"


def test_two_fits_on_same_probe_are_not_independent_confirmations():
    one = trace()
    one["measured"][50:54] += 24j
    rows = [record(one), record(one, group="197")]
    QA.correlate_traces(rows)
    assert rows[0]["features"]
    assert all(not f["neighbor_channels"] for r in rows for f in r["features"])


def test_sustained_edge_localizes_adjacent_bins_independently_of_phase_and_slope():
    source, neighbor, other_block = trace(), trace(), trace()
    f = source["frequency_hz"]
    edge = (f[66] + f[67]) / 2
    for t, jump in ((source, 40j), (neighbor, -20 - 18j), (other_block, 29)):
        t["measured"] += (f - edge) * (0.02 - 0.01j)
        t["measured"][67:] += jump
    other_block["valid"][:] = False
    other_block["extrapolated_valid"][:] = True
    rows = [record(source), record(neighbor, channel=424), record(other_block, block=0)]
    QA.correlate_traces(rows)
    (found,) = [
        feature
        for feature in rows[0]["features"]
        if feature["kind"] == "sustained_edge"
    ]
    assert found["frequency_hz"] == edge
    assert found["low_hz"] == f[66] and found["high_hz"] == f[67]
    assert found["neighbor_in_fit_span_channels"] == [424]
    assert found["repeat_channels"] and not found["repeat_in_fit_span_channels"]
    # The flank-contrast response on the same step is retained as separate evidence.
    assert any(
        feature["kind"] == "localized_contrast" for feature in rows[0]["features"]
    )


def test_sustained_edge_rejects_one_bin_glitches_and_jumps_across_a_gap():
    t = trace()
    f = t["frequency_hz"]
    t["measured"] += 34 + (f - f[100]) * (0.01 + 0.03j)
    t["measured"][66] += 900 - 130j
    t["measured"][115:] += 40j
    t["measured_valid"][115] = False
    assert not [
        x for x in QA.score_trace(t)["features"] if x["kind"] == "sustained_edge"
    ]
