"""DAC phase, interpolation, band reports and sparse group regression."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from astropy.table import QTable

from tolteca_kids._comb_peak import _objective
from tolteca_kids._model_fit import screen_plan
from tolteca_kids.power_setup import (
    _close_tone_power,
    power_setup_diagnostics,
)
from tolteca_kids.roach_tone import (
    optimize_tone_phases,
    tone_waveform_attenuation,
)
from tolteca_kids.tlaloc_output import (
    TLALOC_REPORT_COLUMNS,
    TlalocToneArtifact,
    TlalocTones,
)
from tolteca_kids.tone_prep import TonePowerArtifact, TonePrepConfig
from tolteca_kidsproc.analysis import KidsModelAnalysis


def test_signed_fft_gradient():
    bins = np.array([-15, -8, 3, 6, 14])
    a = np.linspace(1, 2, len(bins))
    a /= np.linalg.norm(a)
    theta = np.array([0.3, 0.9, -0.2, 0.8, 0.5])
    args = (8.0, bins, a, 128)
    _, gradient, peak = _objective(theta, *args)
    time = np.arange(128) / 128
    direct = np.exp(2j * np.pi * np.outer(time, bins)) @ (a * np.exp(1j * theta))
    assert peak == pytest.approx(np.max(abs(direct)) ** 2)
    for value, step in zip(gradient, np.eye(len(theta)) * 1e-6, strict=True):
        delta = _objective(theta + step, *args)[0] - _objective(theta - step, *args)[0]
        assert value == pytest.approx(delta / 2e-6, abs=1e-7)


def test_continuous_closure_and_signed_interpolation():
    f = np.array([-248, -200, -104, 8, 80, 160, 240, 248]) * 1e6
    mask = np.ones(len(f), bool)
    target = np.linspace(-38, -32, len(f))
    phases = np.zeros(len(f))
    kw = {"lut_size": 128, "continuous": True}
    r = tone_waveform_attenuation(target, f, phases, mask, **kw)
    w = r["waveform"]
    assert w.source == "continuous"
    assert w.crest_factor < w.crest_factor_initial
    assert w.verified_crest < w.verified_crest_initial
    np.testing.assert_array_equal(phases, 0)
    np.testing.assert_allclose(r["power_output_db"], target, atol=1e-12)
    time = np.arange(8 * 64) / (8 * 512e6)
    z = np.exp(2j * np.pi * np.outer(time, f)) @ (
        np.exp(1j * w.phases) * r["amplitudes"] * r["dac_normalization"]
    )
    assert r["checked_peak"] == pytest.approx(abs(z).max())
    assert r["dac_peak"] == pytest.approx(abs(z[::8]).max())
    assert r["dac_peak"] <= r["checked_peak"] <= 1 + 1e-12
    assert r["checked_peak"] * 10 ** (0.25 / 20) > 1
    again = tone_waveform_attenuation(target, f, phases, mask, **kw)
    np.testing.assert_array_equal(w.phases, again["waveform"].phases)


def test_preserve_masked_and_overwritten_phases():
    f = np.array([8, 8, 16, 24, 40, 48]) * 1e6
    phases = np.arange(6) / 8
    kw = {"mask": [1, 1, 0, 1, 1, 1], "lut_size": 128, "seed": 19}
    r = optimize_tone_phases(f, np.ones(6), phases, continuous=True, **kw)
    np.testing.assert_array_equal(r.phases[[0, 2]], phases[[0, 2]])
    assert r.crest_factor <= r.crest_factor_initial
    assert r.verified_crest <= r.verified_crest_initial
    r = optimize_tone_phases(f, np.ones(6), phases, trials=0, **kw)
    assert r.verified_crest is None
    np.testing.assert_array_equal(r.phases, phases)
    one = optimize_tone_phases([0], [1], [0.8], continuous=True, lut_size=64)
    assert one.source == "initial"
    assert one.verified_crest == pytest.approx(1)


def test_bands_include_boundaries_and_count_only_final_writers():
    config = TonePrepConfig(dac={"lut_size": 512})
    assert config.phase_optimization is None
    f = np.array([-220.8, -220, -200, 0, 199.2, 220, 230, 230]) * 1e6
    result = power_setup_diagnostics(
        f + 700e6,
        f,
        np.array([9, 1, 1, 2, 1, 2, 3, 0]),
        np.zeros(8),
        [1] * 7 + [0],
        channels=np.arange(8),
        config=config,
        meta=SimpleNamespace(roach=11, atten_drive=4),
    )
    summary = result.attrs["tone_band_summary"]
    np.testing.assert_array_equal(result.tone_band, [-2, -2, -1, 0, 1, 2, 2, 2])
    np.testing.assert_array_equal(result.tone_emitted_owner, [0, 1, 1, 1, 1, 1, 0, 0])
    assert sum(v["count"] for v in summary.values()) == 5
    assert sum(v["tone_fraction"] for v in summary.values()) == pytest.approx(1)
    assert sum(v["power_fraction"] for v in summary.values()) == pytest.approx(1)
    assert summary["upper_outer"]["power_fraction"] == pytest.approx(4 / 11)


def test_prepared_artifact_round_trip(tmp_path):
    cfg = TonePrepConfig(
        phase_optimization={"continuous": True, "trials": 0}, dac={"lut_size": 128}
    )
    f = np.arange(-3, 4) * 8e6
    tones = xr.Dataset(
        {
            "f_centered": ("tone", f),
            "f_out": ("tone", f + 700e6),
            "phase_tone": ("tone", np.zeros(len(f))),
        }
    )
    product = _close_tone_power(
        tones, cfg, np.full(len(f), -35.0), np.full(len(f), "drive_fit"), xr.Dataset()
    )
    assert product.attrs["tone_phase_source"] == "continuous"
    assert product.attrs["tone_peak_checked"] <= 1
    np.testing.assert_allclose(product.power_output_db, -35)
    TonePowerArtifact().write(SimpleNamespace(data=product), path=tmp_path)
    saved = QTable.read(tmp_path / "tone_power.ecsv")
    assert saved.meta["tone_band_summary"]["interior"]["count"] == len(f)
    np.testing.assert_allclose(saved["phase_tone"].value, tones.phase_tone)
    tones.update(product)
    tones["flag"] = ("tone", np.zeros(len(f), int))
    tones.attrs.update(
        {
            "report_columns": TLALOC_REPORT_COLUMNS,
            "roach": 11,
            "Header.Toltec.RoachIndex": 11,
            "Header.Toltec.LoCenterFreq": 700e6,
        }
    )
    TlalocToneArtifact().write(TlalocTones(tones), path=tmp_path)
    reread = TlalocTones.read(tmp_path / "toltec11").data
    for column in ("f_centered", "phase_tone", "mask_tone", "power_target_db"):
        np.testing.assert_array_equal(reread[column], tones[column])


def test_two_samples_in_shared_group_do_not_abort_network():
    plan = xr.Dataset(
        {
            k: ("row", a)
            for k, a in {
                "group_id": ["a", "a", "b"],
                "chan": [0, 1, 2],
                "resonator_id": ["0", "0", "1"],
                "sample_start": [0, 0, 0],
                "sample_stop": [10, 2, 10],
                "fr_initial": [5e8] * 3,
                "r_initial": [5e-5] * 3,
            }.items()
        }
    )
    f = np.tile(5e8 + np.arange(-5, 5) * 1e3, (3, 1))
    screened = screen_plan(
        plan,
        f,
        np.ones_like(f, complex),
        np.arange(3),
        mask=np.ones_like(f, bool),
        analysis=KidsModelAnalysis(),
    )
    np.testing.assert_array_equal(screened.fit_eligible, [False, False, True])
