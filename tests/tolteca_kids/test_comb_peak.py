"""DAC phase, interpolation, band reports and sparse group regression."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from astropy.table import QTable

from tolteca_kids import _comb_peak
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


@pytest.mark.parametrize("beta", [2.5, 8.0, 24.0])
def test_signed_fft_gradient(beta):
    bins = np.array([-15, -8, 3, 6, 14])
    a = np.linspace(1, 2, len(bins))
    a /= np.linalg.norm(a)
    theta = np.array([0.3, 0.9, -0.2, 0.8, 0.5])
    value, gradient, peak = _comb_peak._objective(theta, beta, bins, a, 128)
    basis = np.exp(2j * np.pi * np.outer(np.arange(128) / 128, bins))

    # Differentiate a direct double-precision sum, independent of the FFT
    # and weight truncation in the mixed-precision search.
    def reference(phases):
        power = abs(basis @ (a * np.exp(1j * phases))) ** 2
        return np.logaddexp.reduce(beta * power) / beta, power.max()

    np.testing.assert_allclose([value, peak], reference(theta), rtol=1e-6)
    for derivative, step in zip(gradient, np.eye(len(theta)) * 1e-6, strict=True):
        delta = reference(theta + step)[0] - reference(theta - step)[0]
        assert derivative == pytest.approx(delta / 2e-6, abs=2e-5)


def test_continuous_budget_and_defaults(monkeypatch):
    def config(**settings):
        return TonePrepConfig(phase_optimization=settings).phase_optimization

    assert config().trials == 32
    assert config(continuous=True).trials == 0
    assert config(continuous=True, trials=7).trials == 7
    with pytest.raises(ValueError, match="positive trials"):
        config(trials=0)
    calls = []
    minimize = _comb_peak.minimize

    def record(*args, **kwargs):
        calls.append(kwargs["options"]["maxiter"])
        return minimize(*args, **kwargs)

    monkeypatch.setattr(_comb_peak, "minimize", record)
    f = np.arange(1, 9) * 8e6
    args = (f, np.ones(len(f)), np.zeros(len(f)))
    a = optimize_tone_phases(*args, continuous=True, lut_size=128)
    assert calls == [20, 16, 12]
    b = optimize_tone_phases(*args, continuous=True, trials=0, lut_size=128)
    np.testing.assert_array_equal(a.phases, b.phases)
    random = optimize_tone_phases(*args, seed=5, lut_size=128)
    explicit = optimize_tone_phases(*args, trials=32, seed=5, lut_size=128)
    np.testing.assert_array_equal(random.phases, explicit.phases)


@pytest.mark.parametrize("reverse", [False, True])
def test_veto_tradeoff_between_sampled_and_dense_peak(monkeypatch, reverse):
    bins = np.array([-15, -10, -3, 9, 14])
    # A has the lower 8x peak, B has the lower DAC sample peak.
    a = np.array([2.51, 4.51, 1.76, 0.52, 6.09])
    b = np.array([0.85, 4.72, 2.14, 2.19, 2.17])
    initial, other = (b, a) if reverse else (a, b)
    monkeypatch.setattr(_comb_peak, "_refine", lambda *_: other)
    chosen, source, before, after = _comb_peak.guarded_search(
        (2 * bins) % 64, np.ones(5) / np.sqrt(5), initial, initial, 64
    )
    np.testing.assert_array_equal(chosen, initial)
    assert source == "initial"
    assert before == after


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
    cfg = TonePrepConfig(phase_optimization={"continuous": True}, dac={"lut_size": 128})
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
    assert product.attrs["tone_phase_optimization"]["trials"] == 0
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
