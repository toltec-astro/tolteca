"""QA observes the measured sweep between fitted windows on the original probe."""

from importlib import util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from astropy import units as u
from astropy.table import QTable

from tests.tolteca_kidsproc.test_model_fit import analysis_case
from tolteca_kidsproc.analysis import KidsModelAnalysis


@pytest.fixture
def qa():
    path = (
        Path(__file__).parents[1]
        / "examples/tune_model_comparison/handoff/qa_sweeps.py"
    )
    spec = util.spec_from_file_location("qa_sweeps", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_group_prediction_includes_unplanned_gap_and_deduplicates_segments(
    qa, monkeypatch
):
    source, plan = analysis_case()
    # Measured samples 50:53 did not enter either fit window.
    high = plan.resonator_id.values == "res_high"
    plan.sample_start.values[:4] = np.where(high[:4], 53, 4)
    plan.sample_stop.values[:4] = np.where(high[:4], 97, 50)
    plan.sample_start.values[-1], plan.sample_stop.values[-1] = 70, 75
    result = KidsModelAnalysis()(source.kids.multi_sweep, plan)
    result["plan"] = plan
    tree = xr.DataTree()
    tree["model_fit"] = result
    sweep = source.kids.multi_sweep
    frequency = sweep.frequency.u.to("Hz").values
    channels = source.chan.values
    signal = sweep.S21.values.copy()
    spike = 10j
    signal[0, 51] += spike
    masks = np.ones(signal.shape, bool)
    masks[0, 52] = False
    sigma = np.full(signal.shape, 0.01)
    monkeypatch.setattr(
        qa.ModelFit, "view", lambda scope: scope["model_fit"].kids.model_fit
    )
    monkeypatch.setattr(
        qa,
        "_observations",
        lambda *_: (channels, frequency[:, 51], frequency, signal, masks, sigma, sigma),
    )
    traces = {t["channel"]: t for t in qa.iter_sweep_traces(SimpleNamespace(tree=tree))}
    two = traces[41]
    assert set(two["resonator_ids"]) == {"res_high", "res_low"}
    assert two["valid"][51] and not two["fit_selected"][51]
    assert not two["valid"][52] and two["extrapolated_valid"][0]
    assert two["measured"][51] == signal[0, 51]
    np.testing.assert_allclose(two["predicted"][51], signal[0, 51] - spike, atol=1e-5)
    assert traces[7]["available"]
    assert traces[99]["reason"] == "no_modeled_response"
    assert not traces[99]["valid"].any()


def test_extrapolation_does_not_borrow_other_group_or_ambiguous_step(qa):
    freq = np.arange(9)
    result = {
        gid: (inside, owned)
        for gid, inside, owned in qa._masks_by_group(freq, {"a": (1, 3), "b": (5, 7)})
    }
    assert np.flatnonzero(result["a"][1]).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(result["b"][1]).tolist() == [5, 6, 7, 8]
    assert np.flatnonzero(result["b"][0]).tolist() == [5, 6, 7]


def test_acquired_tone_mask_and_error_of_repeat_mean_with_no_fitted_model(qa):
    channels = [9, 4]
    signal = np.ones((2, 3))
    ds = xr.Dataset(
        {
            name: (("iqlen", "sweep"), value * signal)
            for name, value in (("I", 1), ("Q", 2), ("unc_I", 3), ("unc_Q", 9))
        },
        coords={
            "iqlen": channels,
            "sweep": [0, 1000, 2000],
            "f_chan": ("iqlen", [1e8, 2e8]),
        },
    )
    axis = QTable(
        {"chan": [4, 9], "f_chan": [2e8, 1e8] * u.Hz, "tone_mask": [False, True]}
    )
    probe = xr.Dataset({"start": ("step", [0, 4, 13]), "stop": ("step", [4, 13, 29])})
    mapper = SimpleNamespace(
        get_arr=lambda ds, key: ds[key],
        schema=SimpleNamespace(sample_start="start", sample_end="stop"),
    )
    block = SimpleNamespace(
        tree=xr.DataTree.from_dict({"sweep": ds}),
        chan_axis_table=axis,
        probe_axis=SimpleNamespace(mapper=mapper, data_source=probe),
    )
    good, disabled = qa.iter_sweep_traces(block)
    assert good["channel"] == 9 and good["probe_hz"] == 1e8
    np.testing.assert_array_equal(good["sigma_i"], [1.5, 1, 0.75])
    np.testing.assert_array_equal(good["sigma_q"], 3 * good["sigma_i"])
    assert good["measured_valid"].all() and not disabled["measured_valid"].any()
    assert not good["available"] and not disabled["available"]
