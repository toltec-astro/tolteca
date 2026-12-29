"""Regression tests for unavailable sweeps and advisory Tune responses."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from tolteca_kids import KidsFind, SweepCheck
from tolteca_kids._model_fit import screen_plan
from tolteca_kids.model_fit import ModelFitConfig
from tolteca_kids.sweep_check import _normalize_baseline
from tolteca_kids.sweep_quality import repeat_quality
from tolteca_kids.tone_response import _select
from tolteca_kidsproc.analysis import KidsModelAnalysis
from tolteca_kidsproc.tone_response import local_response, split_response


@pytest.mark.parametrize("value", [0.0, np.nan, np.inf, -1.0])
def test_missing_noise_is_never_invented(value):
    rms = np.array([value, 3.0])
    assert _normalize_baseline(np.array([1.0, np.nan]), rms) == 0
    assert np.isnan(rms).all()


def test_single_measured_scale():
    rms = np.array([np.nan, 0.0, 1.5, np.inf])
    assert _normalize_baseline(np.ones(4), rms) == 1
    np.testing.assert_equal(rms, [np.nan, 1.5, 1.5, np.nan])


@pytest.mark.parametrize("signal", [1.0, 0.0, np.nan, None])
def test_no_baseline_preserves_channel_roster(signal):
    z = (
        np.full((16, 301), signal)
        if signal is not None
        else np.random.default_rng(4).normal(size=(16, 301))
    )
    ds = xr.Dataset(
        {
            key: (("chan", "sweep"), a)
            for key, a in {
                "I": z,
                "Q": z,
                "unc_I": np.ones_like(z),
                "unc_Q": np.ones_like(z),
            }.items()
        },
        coords={
            "sweep": np.arange(301) * 2000.0,
            "chan": np.arange(16) + 42,
            "f_chan": ("chan", 600e6 + np.arange(16) * 4e5),
        },
        attrs={"kids_node_type": "sweep", "obs_type": "tune"},
    )
    if signal is None:
        ds["tone_mask"] = ("chan", np.zeros(16, bool))
    tree = xr.DataTree.from_dict({"sweep": ds})
    SweepCheck(readout_power=None)(tree)
    KidsFind()(tree)
    assert tree["sweep_check"].attrs["positive_baseline_chunks"] == 0
    outcomes = tree["kids_find/outcomes"]
    np.testing.assert_equal(outcomes.chan.values, ds.chan.values)
    expected = (
        "no_positive_sweep_baseline_rms"
        if signal is not None
        else "no_enabled_channels"
    )
    assert set(outcomes.status.values) == {expected}
    with pytest.raises(KeyError, match=expected):
        KidsFind.view(tree)


def test_invalid_q_is_local_to_its_group():
    frequency = np.array([500e6, 501e6])[:, None] + np.arange(20) * 1000
    plan = xr.Dataset(
        {
            k: ("row", v)
            for k, v in {
                "group_id": ["bad", "ok"],
                "resonator_id": ["a", "b"],
                "chan": [8, 9],
                "sample_start": [0, 0],
                "sample_stop": [20, 20],
                "fr_initial": [500e6, 501e6],
                "r_initial": [1 / 300000, 1 / 50000],
            }.items()
        }
    )

    def statuses(analysis):
        return screen_plan(
            plan,
            frequency,
            np.ones_like(frequency, complex),
            [8, 9],
            mask=np.ones_like(frequency, bool),
            analysis=analysis,
        ).fit_plan_status.values.tolist()

    assert statuses(KidsModelAnalysis()) == ["initial_qr_out_of_bounds", "eligible"]
    assert statuses(ModelFitConfig.beam_commissioning().analysis) == [
        "eligible",
        "eligible",
    ]


def test_repeat_covariance_and_no_fabricated_half():
    i = np.arange(7.0)[:, None]
    ds = repeat_quality(
        i,
        2 * i,
        [slice(0, 4), slice(4, 7)],
        np.array([600e6]),
        [True],
        4,
        None,
        None,
        response_repeats=True,
    )
    np.testing.assert_allclose(
        ds.mean_iq_cov.values[0, 0], np.cov(i[:4, 0], 2 * i[:4, 0])[0, 1] / 4
    )
    assert ds.odd_i.values[0, 0] == 1
    assert ds.even_i.values[0, 0] == 2
    assert np.isnan(ds.odd_i.values[0, 1])


@pytest.mark.parametrize("step", [2000.0, -2000.0, 4000.0])
@pytest.mark.parametrize("offset", [0.0, 0.4])
def test_frozen_beam_score(step, offset):
    reference = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "examples/tune_model_comparison/handoff/qa_scores.py"
        )
    )
    x = np.arange(-6, 7)
    f = 600e6 + x * step
    rf = 600e6 + offset * step
    z = (10 + 0.3j) + (1 + 2j) * x + 0.02j * x**2 + 0.04 * x**3
    p = z * (0.7 + 0.4j) + 2
    valid = np.ones(len(f), bool)
    sigma = np.tile([0.3, 0.4], (len(f), 1))
    t = {
        "frequency_hz": f,
        "measured": z,
        "predicted": p,
        "valid": valid,
        "sigma_i": sigma[:, 0],
        "sigma_q": sigma[:, 1],
    }
    ref = reference["_tone"](reference["_arrays"](t), rf)
    out = local_response(
        f,
        z,
        p,
        rf,
        usable=valid,
        inside=valid,
        sigma=sigma,
        covariance=np.tile([4.0, 1.0, 2.0], (len(f), 1)),
    )
    for k, v in ref.items():
        if k not in {"probe_hz", "repeat"}:
            assert out[k] == pytest.approx(v) if isinstance(v, float) else out[k] == v
    assert out["position_cov_iq"] == pytest.approx((1 - offset) ** 2 + offset**2)
    assert out["slope_var_i"] > 0


@pytest.mark.parametrize("kind", ["masked", "gap", "duplicate", "edge", "noise"])
def test_no_unsupported_tangent(kind):
    f = np.arange(7.0) + 100
    z = np.arange(7.0) * (1 + 1j)
    valid = np.ones(len(f), bool)
    sigma = np.ones((7, 2))
    if kind == "masked":
        valid[3] = False
    if kind == "gap":
        f[3:] += 3
    if kind == "duplicate":
        f[4] = f[3]
    if kind == "noise":
        sigma[:] = np.nan
    out = local_response(
        f,
        z,
        z,
        100.0 if kind == "edge" else 103.0,
        usable=valid,
        inside=valid,
        sigma=sigma,
    )
    assert out["status"] == (
        "missing_noise" if kind == "noise" else "no_contiguous_support"
    )
    assert "slope_ratio" not in out


def test_repeat_independent_of_fit_and_ratio_direction():
    f = np.arange(7.0) + 100
    z = np.column_stack([2j * f, f])
    out = split_response(f, 103.0, z)
    assert out["repeat_slope_angle_deg"] == pytest.approx(90)
    assert out["repeat_slope_error"] == pytest.approx(np.sqrt(5))
    z[3] = np.nan
    assert split_response(f, 103.0, z)["repeat_status"] == "insufficient_local_repeats"


def test_competing_groups_are_not_resolved_by_optimizer_success():
    trace = {
        "frequency_hz": np.arange(100, 107),
        "in_fit_span": np.ones(7, bool),
        "resonator_ids": ["a"],
    }
    assert _select([trace, dict(trace, fit_status="optimizer_failed")], 103) == (
        None,
        "multiple_containing_fit_groups",
    )


def test_flat_tangent_is_unscored():
    f = np.arange(7.0) + 100
    z = np.full(7, 10.0 + 7j)
    valid = np.ones(7, bool)
    out = local_response(
        f, z, z, 103.0, usable=valid, inside=valid, sigma=np.ones((7, 2))
    )
    assert out["status"] == "zero_slope"
    assert "slope_ratio" not in out
    assert (
        split_response(f, 103.0, np.column_stack([z, z]))["repeat_status"]
        == "zero_reference_slope"
    )


def test_recorded_passes_need_matched_power_support_and_bank_identity():
    from astropy.table import Table

    from tolteca_kids.tone_response import compare_passes

    def make(block, c, f):
        return Table(
            rows=[
                {
                    "chan": c,
                    "recorded_hz": f,
                    "evaluation_hz": 1.0e9,
                    "status": "scored",
                    "domain": "in_fit_span",
                    "measured_slope_i_per_hz": 1.0 + block,
                    "measured_slope_q_per_hz": 0.0,
                    "predicted_slope_i_per_hz": 2.0,
                    "predicted_slope_q_per_hz": 0.0,
                }
            ],
            meta={"uid_raw_obs": "obs", "network": 6, "block": block},
        )

    a, b = make(0, 3, 1.0e9), make(1, 6, 1.0e9 + 2000)
    out = compare_passes(a, b, matches=[(3, 6, True)])
    assert out["status"][0] == "compared"
    assert out["bank_shift_hz"][0] == 2000
    assert out["slope_error"][0] == 0.5
    assert out["first_model_error"][0] == 0
    assert (
        compare_passes(a, b, matches=[(3, 6, None)])["status"][0] == "power_unverified"
    )
    assert (
        compare_passes(a, b, matches=[(3, 6, True)] * 2)["status"][0]
        == "ambiguous_match"
    )
    b["evaluation_hz"][0] += 2000
    assert compare_passes(a, b, matches=[(3, 6, True)])["status"][0] == "unmatched_rf"


def test_partial_nonfinite_trace_keeps_finite_neighbors():
    rng = np.random.default_rng(15)
    z = 1.0 + (rng.normal(size=(16, 301)) + 1j * rng.normal(size=(16, 301))) * 0.001
    z[3, 0] = np.nan
    z[3, 123] = np.nan
    ds = xr.Dataset(
        {
            "I": (("chan", "sweep"), z.real),
            "Q": (("chan", "sweep"), z.imag),
            "unc_I": (("chan", "sweep"), np.ones_like(z.real) * 0.001),
            "unc_Q": (("chan", "sweep"), np.ones_like(z.real) * 0.001),
        },
        coords={
            "sweep": np.arange(301) * 2000.0,
            "chan": np.arange(16),
            "f_chan": ("chan", 600e6 + np.arange(16) * 7e5),
        },
        attrs={"kids_node_type": "sweep", "obs_type": "tune"},
    )
    tree = xr.DataTree.from_dict({"sweep": ds})
    SweepCheck(readout_power=None, despike=False)(tree)
    check = SweepCheck.get_context(tree).data
    np.testing.assert_equal(check.S21_orig, z)
    assert tree["sweep_check"].attrs["positive_baseline_chunks"] > 0
