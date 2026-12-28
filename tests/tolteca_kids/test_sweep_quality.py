"""Tests for repeat diagnostics, observation isolation and VNA reconstruction."""

import numpy as np
import pytest
import xarray as xr

from tolteca_kids import SweepCheck
from tolteca_kids.sweep_quality import (
    candidate_quality,
    network_trace,
    repair_vna,
    repeat_quality,
    vna_intervals,
)


def test_raw_repeats_and_adc():
    rng = np.random.default_rng(8)
    i = 1000 + rng.normal(size=(25, 16))
    i[6:10] += np.arange(4)[:, None] * 10
    i[2, 0] += 800
    q = rng.normal(size=i.shape)
    counter = np.arange(25)
    counter[5:] += 10  # Retuning between steps is expected.
    counter[8:] += 1
    ts = counter * 0.002
    snapshots = np.array([[-2048, 5, 2047, 20], [8192, 0, 0, 0]])
    qa = repeat_quality(
        i,
        q,
        [slice(j, j + 5) for j in range(0, 25, 5)],
        np.r_[826e6, np.full(15, 700e6)],
        np.ones(16, bool),
        5,
        snapshots,
        counter,
        timestamps=ts,
        period=0.002,
    )
    assert qa.packet_breaks.values.tolist() == [0, 1, 0, 0, 0]
    assert qa.max_cadence_error_s.values[1] == pytest.approx(0.002)
    assert qa.common_rms_db.values[1] > 0.03
    assert qa.common_rms_db.values[0] < 0.03
    assert qa.repeat_p99_ratio.values[0] > 8
    assert qa.adc_i_rail_high.values[0] == qa.adc_i_rail_low.values[0] == 1
    assert qa.adc_i_headroom.values[0] == 0
    assert np.isnan(qa.adc_q_headroom.values[1])
    assert not qa.count_mismatch.any()


def test_missing_evidence_is_unknown():
    i = np.ones((3, 2))
    qa = repeat_quality(
        i, i, [slice(0, 1), slice(1, 3)], np.ones(2), np.ones(2, bool), 2, None, None
    )
    assert "adc_valid" not in qa and "packet_breaks" not in qa
    assert qa.count_mismatch.values.tolist() == [True, False]
    assert np.isnan(qa.repeat_fraction.values[:, 0]).all()
    assert np.isnan(qa.common_rms_db).all()
    assert np.isnan(qa.repeat_p99_ratio).all()


def test_complex_interpolation_on_physical_axis_and_provenance():
    f = np.array([0, 1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15])
    freq = f[None, :] + 100 * np.arange(16)[:, None]
    z = np.ones(freq.shape, complex)
    z[:, 4] = 1j
    z[:, [0, 2, 3, -1]] = 0.93 * np.exp(0.4j)
    z[0, 1] = np.nan
    trace = network_trace(z, np.ones(len(z), bool))
    vna_intervals(trace, 0.4)
    out, mask = repair_vna(z, freq, trace)
    trace["lo_filled"] = (("chan", "probe"), mask)
    assert mask.sum() == 30
    np.testing.assert_equal(out[~mask], z[~mask])
    np.testing.assert_allclose(out[1:, 2], (6 + 1j) / 7)
    np.testing.assert_allclose(out[1:, 3], (4 + 3j) / 7)
    qa = candidate_quality(np.array([100, 102, 104.5]), freq, trace)
    np.testing.assert_equal(qa["lo_run_length"], [1, 2, 2])
    np.testing.assert_equal(qa["lo_edge"], [True, False, False])
    np.testing.assert_equal(qa["lo_repaired"], [False, True, True])
    np.testing.assert_equal(qa["lo_distance_hz"], [0, 0, 0.5])


@pytest.mark.parametrize("kind", ["targ", "tune", "unknown", "vna"])
def test_only_explicit_vna_can_repair(kind, tmp_path):
    rng = np.random.default_rng(42)
    z = 1 + 0.001 * rng.normal(size=(16, 301)) + 0.001j * rng.normal(size=(16, 301))
    z[:, 80:83] *= 0.94
    z[:, 0] *= 0.93
    ds = xr.Dataset(
        {
            key: (("chan", "sweep"), a)
            for key, a in {
                "I": z.real,
                "Q": z.imag,
                "unc_I": np.full(z.shape, 0.001),
                "unc_Q": np.full(z.shape, 0.001),
            }.items()
        },
        coords={
            "sweep": np.arange(301) * 2000.0,
            "chan": np.arange(16),
            "f_chan": ("chan", 600e6 + np.arange(16) * 4e5),
        },
        attrs={"kids_node_type": "sweep"},
    )
    if kind != "unknown":
        ds.attrs["obs_type"] = kind
    tree = xr.DataTree()
    tree["sweep"] = xr.DataTree(dataset=ds)
    for repair in (False, True):
        SweepCheck(despike=False, readout_power=None, repair_vna=repair)(tree)
        check = SweepCheck.get_context(tree).data
        assert ("lo_low" in check.network) == (kind == "vna")
        np.testing.assert_equal(check.S21_orig, z)
        np.testing.assert_equal(check.sweep.unc_Q.values, ds.unc_Q.values)
        actual = check.sweep.I.values + 1j * check.sweep.Q.values
        if kind == "vna" and repair:
            assert check.network.lo_filled.values.sum() == 48
            assert (abs(actual[:, 80:83]) > 0.99).all()
            np.testing.assert_equal(actual[:, 0], z[:, 0])
        else:
            np.testing.assert_equal(actual, z)
    np.testing.assert_equal(ds.I.values, z.real)
    if kind == "vna":
        path = tmp_path / "qa.zarr"
        check.data_source.to_zarr(path, zarr_format=2, consolidated=True)
        with xr.open_datatree(path, engine="zarr") as saved:
            xr.testing.assert_equal(saved["network"].to_dataset(), check.network)


def test_insufficient_support_cannot_create_or_bridge_a_gap():
    z = np.ones((12, 10), complex)
    z[:, 2:4] *= 0.9
    z[:6, 4] = np.nan
    trace = network_trace(z, np.ones(12, bool))
    vna_intervals(trace, 0.4)
    assert np.isnan(trace.level_db.values[4])
    assert trace.lo_low.sum() == 2
    assert not trace.lo_bracketed.any()
    assert not trace.delta_db[4:6].notnull().any()


def test_excluded_tones_and_phase_diagnostics():
    z = np.ones((24, 21), complex)
    z[8:, 5] *= 0.5
    z[:8, 10] *= 10 ** (-0.54 / 20) * np.exp(1j * np.deg2rad(22))
    trace = network_trace(z, np.arange(24) < 8)
    vna_intervals(trace, 0.4)
    assert np.flatnonzero(trace.lo_low).tolist() == [10]
    assert trace.delta_deg[10].item() == pytest.approx(22)
    assert trace.delta_db[11].item() == pytest.approx(0.54)
    vna_intervals(trace, 0.6)
    assert not trace.lo_low.any()
