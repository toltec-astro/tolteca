# Tune response diagnostics and commissioning regression

29 December 2026 · Python backend · Review for Zhiyuan

**Recommendation.** Keep the response table advisory. The paired replay
preserved every available calibration on 43 BEAM observations. The diagnostics
help distinguish an uncertain measurement from a fit that predicts the wrong
local response. Neither condition alone determines whether a detector sees
an astronomical source.

## What changed

The [Tune change](https://github.com/toltec-astro/tolteca/compare/9e65132...a4d5208)
is one commit, `a4d5208faadf8e809065b133443ec60621e6c9e7`. Its parent
`9e65132c0d801fb49e979d524204ae6390e53b7d` already contains passive sweep
quality measurements and optional VNA repair. Review this delta separately
from the earlier VNA work. The report and example add no pipeline step.

| Area | Behavior to review |
| --- | --- |
| `tolteca_kids/sweep_check.py`, `sweep_quality.py`, `sweep_reduce.py` | Preserve interleaved read means and covariance. Record missing baseline information explicitly. |
| `kids_find.py`, `_model_fit.py`, `model_fit.py` | Keep the acquired channel roster. Screen unsupported groups and invalid starting Q. Distinguish optimizer failure from a fit that could not be attempted. |
| `_response_traces.py`, `tone_response.py`, `model_fit_artifacts.py` | Expose `model_fit/response` and `tone_response.ecsv` with one row per acquired channel, including unavailable outcomes. |
| `tolteca_kidsproc/tone_response.py`, `calibration.py` | Compare data and predictions on the same frequency samples. Report the analytic model derivative separately. |
| `tone_prep.py`, `runner.py`, plotting and quicklook code | Handle unavailable products without installing a stale tone list or drawing a fit that does not exist. |

The Python backend enables the table by default for Tune and target fits.
`ModelFitConfig(response_diagnostics=False)` suppresses the extra product on
successful fits. Unavailable outcomes are still retained. This switch does
not revert screening or missing-data handling. The native backend, physical
model and routine upper Q bound of 100,000 are unchanged. No automatic
detector rejection, component reassignment or change to observing settings
is proposed.

**Consumer contract.** Inspect `unavailable_reason` before reading a fit or
installing tones. Require `status == "scored"` before interpreting a slope.
The exported calibration flag, internal quality flags and advisory warnings
have different meanings. Missing flags can be −1. An unscored channel is
neither a pass nor a measured discrepancy. The [reduction guide](kids-reduction.md)
describes the fields, covariance assumptions and API.

## What the paired replay tested

Unity run `815674bc972b54`, preflight 4094487, array 4094488. The manifest
SHA-256 was `49f9b479c5102c7c13b00473ac610dce088b8d2e6080920a5f07407ca5baee60`.
The raw files, science-frequency bindings and channel-level outputs stay
with the commissioning team.

1. Verify the raw hash and observation, scan, network, block and acquired
   channel order. Run each revision in a fresh process on the same Linux
   runtime. Fit the final, science-associated Tune pass (block 1) only.
2. For the control, use the historical BEAM check on group starting Q and
   frequency, nonlinear fitting, affine gain, `a_nl_max=20` and Q bounds
   500 to 200,000. For the candidate, use
   `ModelFitConfig.beam_commissioning()`. This comparison tests the
   commissioning recipe. Comparing two default configurations would answer
   a different question.
3. Compare the complete calibration ECSV bytes, including channel order,
   model flags and joint models. Compare fitted group membership separately.
   Evaluate the response at the recorded science RF by acquired channel.
   In this sample every science RF matched the corresponding final Tune tone.
   A shifted science bank remains a separate validation case.
4. Recompute the local complex slopes from the raw repeated reads. Check the
   aggregate results against the older Mac survey separately from the
   same-runtime code comparison.

The runtime used Python 3.13.2, Tollan `0.1.dev1+geb4f1739f`, NumPy 2.5.2,
SciPy 1.18.1, Astropy 8.0.1, xarray 2026.7.0, netCDF4 1.7.5.1.post1 and
lmfit 1.3.4. Each process used one CPU thread.

| Paired result | Count |
| --- | ---: |
| Input files with both revision records | 497 / 497 |
| Calibration ECSV files identical byte for byte | 495 / 495 available |
| Changed fitted group memberships | 0 |
| Expected missing calibrations | 2 |
| Missing or duplicate channel visits | 0 |
| Channel visits with verified frequencies | 235,482 |

On NW6 the final passes of 143138 and 143458 had no positive baseline RMS.
The control encountered the known failure. The candidate returned
`no_positive_sweep_baseline_rms` for all 60 and 23 channels respectively.
It retained repeat measurements and produced no calibration for either file.

Summed worker times increased from 48,207 to 50,335 seconds (4.4%).
These timers exclude interpreter startup and include extra candidate checks
and a second evaluation of the response table at the science frequencies.
This is a replay cost, not a measurement of live Tune latency.

### How to read the scores

A visit is one acquired channel in one network Tune. Repeated observations
of a detector count separately. Of 235,482 visits, 217,393 (92.3%) had a
local slope score. The remaining 18,089 comprise 10,442 without a modeled
response, 3,171 outside the fitted interval, 2,888 optimizer failures,
1,505 with insufficient contiguous samples and the 83 NW6 outcomes.

| Test | Visits | Fraction of scored visits |
| --- | ---: | ---: |
| I/Q position or slope discrepancy of at least five noise units | 137,043 | 63.04% |
| Severe slope mismatch | 16,997 | 7.82% |
| Severe on the full data and on each read half | 14,765 | 6.79% |
| Also within 10% between halves with complete local coverage inside the fit | 7,269 | 3.34% |

For a severe mismatch the measured and modeled complex slopes differ by
at least 30 degrees in direction or a factor of two in magnitude. Both
slopes use a quadratic on the same local frequency grid. This matters for
NW2, whose historical 4 kHz spacing differed from the 2 kHz used elsewhere.

The last two rows required offline analysis of raw data. At each LO setting
split alternating reads, estimate each half's slope on the same frequency
samples and compare both against the full fitted model. Require all nominal
samples within 2.55 LO steps of the tone to lie inside the fit for the final
row. The relative repeat difference is the magnitude of the complex slope
difference divided by the even-read slope magnitude. Changing the illustrative
10% threshold to 5% or 20% gives 4,881 or 9,381 visits. Both halves share the
same sweep and model. Common disturbances can survive this test.

The broad warning captured 7,226 of the 7,269 cases, but it also fired
on most scored visits. Of those 7,269, 1,264 had a zero calibration flag.
Excluding NW7, NW8, NW9 and NW12 leaves 996 of 83,702 zero-flag scored
visits (1.19%). No new acceptance rule follows from these counts. We did
not rerun Citlali, assess optical yield or test resonator separability.

### Why the older Mac survey can differ

The Mac survey scored 217,372 visits. Of 217,129 scored in both runs, 11
changed severe classification and 24 changed warning category. Unity scored
264 previously unscored visits and lost 243 previously scored visits.
Another 10 changed the reason for lacking a score. There were 736 differences
in exported flag values relative to the archive. These differences remain
unattributed. Both Unity revisions gave the same available calibrations.

For example, 137758 NW0 scored 596 of 633 locally and 595 on Unity,
with 65 severe in both. Use same-runtime pairs for byte comparisons.
Do not loosen fixture assertions simply to absorb a different environment.

## One-page example for a Tune

The standalone script `examples/tune_quality.py` reads one response ECSV
per network from a single observation, block and frequency source. It
needs Python, Astropy, NumPy and Matplotlib. From the repository root,
with one table per network under the specified input directory, run

```bash
python examples/tune_quality.py -o Tune_151719.pdf 151719/*/tone_response.ecsv
```

The input tables determine network coverage. Check them against the expected
roster first. The script rejects duplicate networks, repeated channel IDs,
mixed observations, blocks or frequency sources. It counts channels with at
least one marked sample across the whole sweep. The odd/even median uses
scored channels with a measured repeat comparison. The severe fraction
uses all scored channels. Missing denominators appear as dashes. The bars
stop at 100% and the numbers retain the actual values.

The example uses the 11 available network files for 151719 at the recorded
science frequencies. NW6 is absent. The ordinary automatic table uses
`acquired_tone`. To reproduce the science label, use the verified
`science_hz` mapping in the reduction guide and write the returned Astropy
table in ECSV format. Preserve its metadata. Do not relabel a Tune table.

![Tune 151719 showing network coverage, interleaved read agreement and severe slope mismatches](_static/tune-151719.png)

NW8 has a median 32.1% difference between alternating reads. On NW9 that
difference is only 2.5%, yet 179 of 321 scored channels (55.8%) disagree
severely with the model. Check measurement stability on NW8 and the fit
near the observing frequency on NW9. Neither number alone identifies a cause.
The page uses response tables only. ADC snapshots, packet continuity and
network-wide timing checks remain in the sweep quality product.

## Checks before integration

With the five local NetCDF fixtures described in the reduction guide, run

```bash
export TOLTECA_TUNE_REPLAY_DIR=/path/to/raw-tune-fixtures
python -m pytest tests/tolteca_kids/test_tone_response.py \
  tests/tolteca_kids/test_tune_replay.py tests/tolteca_kidsproc/test_model_fit.py
```

The focused Mac run passed all 54 tests, including the raw fixtures. The
local environment required a narrow warning filter for the legacy Astropy
test runner (`-W "ignore:The TestRunner:astropy.utils.exceptions.AstropyDeprecationWarning"`).
No test expectations were changed. The summary was checked on all 43 observations
against independently tabulated per-network counts and median repeat errors.

For integration, preserve the distinction between the default and BEAM
recipes, check consumers of unavailable fits, and run same-environment
calibration comparisons on the intended merge base. The optional native
backend and on-telescope publishing path need separate integration tests.
