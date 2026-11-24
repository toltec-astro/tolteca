"""The science-tone comparison needs a fixed RF throughout the selected block."""

from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.table import QTable


@pytest.fixture
def qa(monkeypatch):
    handoff = (
        Path(__file__).resolve().parents[2] / "examples/tune_model_comparison/handoff"
    )
    monkeypatch.syspath_prepend(str(handoff))
    return import_module("tune_qa")


@pytest.mark.parametrize(
    ("middle", "expected_source", "expected_tone"),
    [
        (500, "recorded_samples", 610e6),
        (501, "variable_science_lo", None),
        (np.nan, "nonfinite_science_lo", None),
    ],
)
def test_interior_lo_and_explicit_science_block(
    qa, monkeypatch, middle, expected_source, expected_tone
):
    """The probe table alone can alias equal endpoints and an interior retune."""
    values = np.full(105, 500.0)
    values[:4] = 502
    values[-1] = 502
    values[52] = middle
    recorded = xr.DataArray(values, dims="time", attrs={"units": "MHz"})
    probe = QTable({"sample_start": [4], "sample_end": [104], "f_lo": [500] * u.MHz})
    channels = QTable({"chan": [24], "f_tone": [110] * u.MHz})
    item = SimpleNamespace(interface="toltec2", block=0)
    kids = SimpleNamespace(
        meta=SimpleNamespace(interface="toltec2", uid_raw_obs="tcs-42-0-2"),
        get_chan_axis_table=lambda block: channels,
        get_probe_axis_table=lambda block: probe,
        f_lo=recorded,
    )
    monkeypatch.setattr(
        qa,
        "open_toltec_kids",
        lambda path: nullcontext(SimpleNamespace(toltec_kids=kids)),
    )
    tones, lo, source = qa._science_tones("test.nc", item, "tcs-42-0-2")
    assert source == expected_source
    assert tones == {24: expected_tone}
    assert lo == (500e6 if expected_tone is not None else None)


def test_header_only_and_unknown_lo(qa):
    bounds = QTable({"sample_start": [0], "sample_end": [103]})
    assert qa._science_lo(None, bounds) == (None, "missing_science_lo")
    bounds["f_lo"] = [500.0] * u.MHz
    assert qa._science_lo(None, bounds) == (500e6, "header_center")
