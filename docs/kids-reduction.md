# Configured sweep reduction

The reducer-only KIDs pipeline converts raw TolTEC sweep samples into per-step
means and standard deviations. Results use the existing schema, mapper, and
view APIs and can be reopened independently of the raw file.

## Command line

To inspect inputs and validate configuration without reduction, see
[Inspect KIDs inputs and check a run](kids-inputs.md).

```console
tolteca_kids --config_paths recipes/ --kids.output.enabled true --dataprod_toltec_path products -- sweep.nc
tolteca_kids --config_paths recipes/ --show_config -- sweep.nc
tolteca_kids --kids.output.enabled true --dataprod_toltec_path products --kids.sweep_reduce.block 0 -- tune.nc
tolteca_kids --show_inputs -- '/data/lmt/toltec/tcs/toltec*/*_tune.nc'
tolteca_kids --data_lmt_path /data/lmt --kids.output.enabled true --dataprod_toltec_path products -- 123456/0
tolteca_kids --log_level DEBUG --data_lmt_path /data/lmt --dry_run -- 'tcs-123456/0'
```

`--config_paths` accepts YAML/dotenv files or directories of numbered files.
`--env_paths` accepts dotenv files or directories of numbered env files.
Both accept multiple values and repeated occurrences, in increasing precedence.
Place positional sources after `--` to delimit the lists.
Dotted `--kids.*` options are runtime overrides. Automatically derived option
names preserve their Python spelling, including underscores.
`--show_config` prints the effective, validated configuration without loading
I/Q samples or executing reduction. Enable the final output step with
`--kids.output.enabled true`; `--dataprod_toltec_path` supplies its parent
directory. The default product name is the input file stem;
existing product directories are never overwritten. Without output configuration,
reduction runs in memory and publishes no files.

Multiple files, quoted globs, and [observation selectors](obs_spec.md) are accepted.
The local resolver and database API share the same typed selector language.
Local selectors require `--data_lmt_path`; they do not require a database.

`--dry_run` resolves inputs and validates each input's effective configuration,
then executes a real no-op step through `SequentialPipeline`. The step attaches
its live context and marks it completed, without reading signal arrays or writing
products—even when output is enabled in the configuration. This checks the
input/configuration/execution path, not scientific processing or export. It also
works for NetCDF timestream inputs whose processing pipeline is not implemented.

Use `tolteca_kids --log_level DEBUG ...` to see discovery counts, normalized
selectors, scalar input metadata, config-source conditions and their decisions,
effective configuration, selected steps, completion state, failures, and timings.
Debug output includes paths and configuration values; treat saved logs accordingly.
Array contents are not logged. `--show_inputs` and `--show_config` remain inspection
commands that exit before running the pipeline.

`--show_inputs` prints the metadata catalog. `--select` filters rows with a
pandas expression, for example `"roach < 7 & file_suffix in ['tune', 'targsweep']"`.
This selects **inputs**; config-source `enable_if` selects **configuration** for
each retained input. Both expressions are trusted local configuration, not an
interface for evaluating untrusted user submissions.

Only raw-sweep reduction and its product-output stage are supported here.
Timestream and processed-file kinds are recognized, but their execution raises
an explicit unsupported-workflow error; they are not fed into the raw reducer.
Sweep checking, detection, fitting,
and instrument output are not invoked. Unknown settings and unsupported stage
sections are rejected; full legacy KIDs recipes cannot yet be used unchanged.

## Configuration

```yaml
kids:
  sweep_reduce:
    enabled: true
    block: -1
    force: false
  output:
    enabled: true
    path: products
    name: '{stem}'
```

The stage always detects blocks and computes standard deviations. All detected
blocks are reduced and retained. `block=-1` selects the last block for consumption, matching
the legacy reader default; nonnegative values select an explicit block.
`force` requests recomputation of an existing result in a working tree.
`output.name` can use source fields, for example
`'{obsnum:06d}-{subobsnum:03d}-{scannum:04d}-{roach}-{file_suffix}'`.
It must expand to one directory component. Explicit `kids.output.path` settings
take precedence over the shared product-root default. The shared root alone
does not enable output.

Source-list YAML supports conditional configuration, for example:

```yaml
- source:
    kids:
      sweep_reduce:
        block: -1
- enable_if: roach >= 7 & file_suffix in ['targsweep', 'tune']
  source:
    kids:
      sweep_reduce:
        block: 0
```

Shared `tolteca_datamodels.file` records describe source paths, identifiers,
master, timestamp, suffix, and data kind. Filename discovery does not open files.
Catalog preparation attaches typed raw-header metadata; header identifiers and
kinds correct filename guesses. Missing required raw headers raise an error.
Processed sources receive identifiers only, without an acquisition metadata
snapshot. Original-filename consistency checking is opt-in. Each input receives
its own runtime context variant. The resulting handler keeps its validated
config snapshot; subsequent runtime changes do not alter it.

Included source filenames are relative to their containing YAML file. Ordinary
path-valued config data is resolved during validation against the common
`rootpath`, not separately against each included file's directory.

## Python execution and ownership

`Kids` owns configured steps and assembles the pipeline appropriate for the
input kind. The runner owns input-file lifetimes; `DataProdOutput` owns
publication policy and delegates serialization to the product writer.
The numerical reducer remains usable without any of these layers.

```python
from pathlib import Path

import xarray as xr
from tollan.accessor.xarray import ensure_datatree
from tollan.config import RuntimeContext
from tolteca_datamodels.file import SourceInfoModel
from tolteca_datamodels.filestore import identify_source
from tolteca_kids.runner import create_kids
from tolteca_kids.sweep_reduce import SweepReduce

source = Path("sweep.nc")
rc = RuntimeContext.from_cli(config_paths=[Path("recipes")])
with xr.open_dataset(source) as raw:
    input_info = identify_source(raw, SourceInfoModel(source=str(source)))
    context_input = input_info.model_dump(
        mode="json", context={"flat": True},
        exclude={"filepath_info", "filepath_info_orig"},
    )
    kids = create_kids(rc, context_input=context_input)
    working = ensure_datatree(raw)
    working['tolteca_kids'] = xr.DataTree()
    working['tolteca_kids'].attrs['input'] = input_info.model_dump(
        mode='json', round_trip=True,
    )
    kids.pipeline_for(input_info.data_kind)(working)
    result = SweepReduce.view(working)
    selected = result.selected_block
    I = selected.I
    frequencies = selected.frequency  # Hz, with the same dimensions as I
```

The pipeline returns the same working tree. Steps add or replace their own
result nodes and preserve unrelated siblings. Array buffers shared with the
raw input are not modified. Keep the input open while using raw-backed metadata
in the working tree, or export the result before closing it.

Each step attaches a fresh live context before it runs. During execution,
`SweepReduce.get_context(working)` returns that invocation. Successful execution
stores its JSON-compatible metadata beside the results. If reduction raises,
the current context stays incomplete; existing array buffers may remain for
inspection, but the product writer refuses to publish them. Check `completed`
before treating a retained result as the outcome of the latest invocation.

The output step follows the same rule: a failed publication has an incomplete
context and no new `product_path`. An earlier published product is not changed.
Products retain the reduction's JSON metadata but omit Tollan's reserved live
context store. That store remains available on the working tree. Other exported
attributes must be JSON-compatible; unsupported objects cause publication to fail.

For an aliased step, use that class's `view()` or `get_context()` to recover its
context. Calling `make_step()` on it reconstructs the same alias and configuration.
Unforced calls reuse that alias's existing numerical result; a first invocation
may reuse the primary result. Set `force=True` to recompute, including after
changing raw input values on an existing working tree.

Standalone execution uses the same contract on an open working tree:

```python
step = SweepReduce(block=0)
working, context = step(working, return_context=True)
assert context.completed
```

Internally, `run(data, context)` returns a Boolean completion indicator; the
public step call returns the original container. The pipeline skips disabled
steps, whereas calling a step directly executes it. An enabled output step
requires a completed reduction; disabling reduction without providing an
existing result does not yield a valid product.

For numerical-only use:

```python
from tolteca_datamodels.toltec.kids import ReducedSweepView, SweepReducer

with xr.open_dataset(source) as raw:
    result = SweepReducer(compute_uncertainty=True)(raw)
    sweep = ReducedSweepView(result)
```

Inspect the complex sweep response with the reduced view:

```python
import numpy as np
from tolteca_datamodels.toltec import open_toltec

with open_toltec("toltec0_145606_000_0001_2025_10_31_09_22_14_targsweep.nc") as ds:
    tree = SweepReducer()(ds)
    sweep = tree.toltec_kids.sweep
    S21 = sweep.I + 1j * sweep.Q
    S21_db = 20 * np.log10(np.abs(S21))
    frequency = sweep.frequency
```

Reduction reads detector data. KIDs accessors expose typed metadata and native
arrays such as `f_tone` and `tone_mask` before reduction. A flat tune's full
metadata scans LO frequency to identify recorded sweep blocks; filename/catalog
identification does not. Inspect one block's metadata explicitly with:

```python
with open_toltec("toltec0_145609_000_0001_2025_10_31_09_26_59_tune.nc") as ds:
    meta = ds.toltec_kids.mapper.get_metadata(ds, block=1)
    print(meta.n_times, meta.t_int)
```

The sample count and integration time `t_int` describe that block. Acquisition
start/end timestamps and their span `t_elapsed` describe the containing file.
`n_blocks_max` is the allocated capacity, not the count of recorded blocks.
An explicitly block-indexed dataset returns a list of metadata objects.

## Products and result views

```python
from tolteca_kids.product import open_sweep_product
from tolteca_datamodels.toltec.filestore import build_input_catalog
from tolteca_kids.runner import run_source

catalog = build_input_catalog([source])
inputs = catalog.toltec_file.to_info_list("roach == 0")
rc_output = rc.with_config(overrides={
    "kids": {"output": {"enabled": True, "path": "products"}}
})
path = run_source(inputs[0], rc_output)
assert path is not None
with open_sweep_product(path) as tree:
    result = SweepReduce.view(tree)
    config = result.context.config
    I = result.selected_block.I.load()
```

A product directory contains:

- `arrays.zarr`: the reduced result node, its required coordinates and copied
  non-time metadata. It does not contain the raw I/Q root.
- `manifest.json`: the product format, structured input record, array-store
  location, creation time, effective pipeline configuration, and software
  versions. It is written last, after a
  metadata reopen check.

Signal and uncertainty arrays retain a declared input unit; bare inputs remain
bare. Frequency coordinates carry `Hz`. These attributes work with the shared
`.u` accessor after reopening.

The step's effective config, selected block, and completion state are stored as
JSON-compatible metadata on the reduced node. `SweepReduceView.context`
reconstructs the typed context; arrays remain in the dataset, not duplicated
in a `StepContextData` payload. `selected_block` returns a `ReducedSweepView`;
its `sweep` property remains the frequency-offset coordinate.

On the live tree, `DataProdOutput.view(working).context` records the output
configuration, completion state, and product path. The manifest records the
publication settings durably; no open runtime or file objects are serialized.

Read product metadata without opening its arrays:

```python
from tolteca_kids.product import read_sweep_manifest

manifest = read_sweep_manifest(path)
source_info = manifest.input
config = manifest.config
```

For a pipeline-produced product, save the effective settings as a recipe and
replay with the original input. This does not re-evaluate the original recipe's
conditions:

```python
import json
from tolteca_kids.core import Kids

assert manifest.config is not None
Path('replay.yaml').write_text(json.dumps(Kids.prepare_runtime_config_data(
    manifest.config.model_dump(mode='json', round_trip=True),
)))
```

```console
tolteca_kids --config_paths replay.yaml --kids.output.name replayed -- sweep.nc
```

Choose a new output name or directory because existing products are not
overwritten. Direct `write_sweep_product()` calls can export in-memory results
without an input record or pipeline output config; those missing fields remain
`None` and cannot provide a complete pipeline replay recipe.

The writer uses Zarr format 2 to preserve fixed-byte netCDF headers
without an unstable dtype extension. It consolidates array metadata before
publishing the manifest, so readers can open the product without inspecting each
array's metadata files. Treat completed product directories as read-only; write
a new product for a new result. A store without consolidated metadata remains
readable through xarray's slower fallback, which emits a performance warning.
Readers reject missing manifests and
unsupported product formats. A failed write can leave an incomplete directory
for inspection; it is not a published product. The manifest is a completion
marker, not a checksum or a distributed transaction guarantee.

Database registration and Web catalog projection are separate consumers. They
must only publish completed products. Reduction itself does not require a
database or orchestration service.

## Sweep quality and VNA finding

See the [readout study](readout-study/README.md) for the commissioning
results, numerical comparisons and proposed LMT checks.

Use an individual block after reduction. The acquisition, the reduced sweep
and the checked copy have different roles. A Tune has separate blocks for
its passes. Every DriveFit input is assessed separately.

```python
from tolteca_kids import KidsFind, SweepCheck, SweepReduce

SweepReduce()(block)
quality = block["sweep/quality"].to_dataset(inherit=False)
print(quality.common_rms_db, quality.repeat_p99_ratio)
SweepCheck(repair_vna=True, vna_drop_db=0.4)(block)
check = SweepCheck.view(block)
print(check.network)
# For a VNA block with the recorded probe table
KidsFind()(block)
candidates = KidsFind.view(block).detected
```

### What to inspect

`SweepReduce(repeat_quality=True)` is the default. Set it to false to skip
the raw diagnostics and their cost. Computing them loads both components
of one block and retains repeat deviations temporarily. Missing raw repeats
cannot be recovered from an already averaged file. The result is under
`sweep/quality` (or the aliased reduction). Native DriveFit records the same
variables prefixed with `quality_` along its power axis, using the complete
recorded comb for network statistics even when fitting selected channels.
These diagnostics do not change selection, weights or power recommendations.

| Variables | Interpretation |
| --- | --- |
| reads, expected_reads, count_mismatch, nonfinite_tones | Actual and programmed reads per LO step, count disagreement and number of enabled tones with nonfinite data. An expected count of −1 means unavailable. |
| packet_breaks, max_cadence_error_s | Packet counter discontinuities and maximum absolute cadence error **within** each dwell. Gaps during LO changes are excluded. Fields require compatible timing headers. |
| adc_valid, adc_i_*, adc_q_*, adc_iq_corr | Per acquisition snapshot, interleaved signed 12-bit I and Q. Each component has counts at −2048 and +2047, minimum headroom in codes and RMS. Invalid packing or missing arrays give unknown values or absent fields. The same acquisition snapshots can appear in several blocks. A quiet snapshot does not rule out a transient. |
| repeat_fraction | Per tone and step, sample standard deviation of complex reads divided by the magnitude of their mean and by the square root of the read count. |
| rf_hz, repeat_p99_ratio, repeat_above_8x | Nominal RF and the 99th percentile absolute complex deviation from each dwell mean across reads, divided by the median percentile over enabled tones. The 8× indicator is exploratory. |
| common_reference, common_rms_db, common_phase_rms_deg, common_above_003_db | Read-to-read RMS of median amplitude and phase residuals relative to the dwell mean. Use enabled tones outside 820–835 MHz to test for fluctuations beyond the affected band. The 0.03 dB indicator is exploratory. |
| usable_tones, level_db, delta_db, delta_deg | Number of finite nonzero enabled tones, recentered median of tone-relative log amplitudes and median signed changes between adjacent settings. Each tone's difference is calculated before the median. The first difference is unavailable. |

The network statistics require at least eight usable tones. Missing support
gives NaN. A large fluctuation identifies a measurement to examine. It does
not establish the source of interference. The indicators above are historical
reference levels, not calibrated probabilities.

### VNA correction

`SweepCheck` records the original network statistics in `check.network`.
Only a block with observation type `vna` receives a low-state mask.
For a standalone reduced dataset without block metadata the caller must
explicitly set its `obs_type` attribute to `vna` to request VNA treatment.
Never mark a targeted sweep as a VNA. Simultaneous resonance dips are
expected in targeted measurements.

For each enabled tone subtract its median amplitude in dB. Take the median
across tones at each LO setting and subtract the median of this network
trace. Flag settings strictly below −0.4 dB by default. The positive depth
is configurable via `vna_drop_db`. Inspect `lo_low`, `lo_run_length` and
`lo_bracketed`. Each block starts a new trace.

The default `repair_vna=False` reports intervals while preserving the
existing finder input. With repair enabled, use the two measured samples
immediately outside a closed interval on the same probe. Interpolate complex
I/Q linearly in physical frequency before ordinary despiking, D21 and S21
finding. Open edges and runs without valid increasing frequency support or
finite nonzero anchors are left in place. The spike stage skips flagged LO
samples. Inspect `lo_filled` for the exact samples replaced. The original
I/Q and uncertainties remain available. Exclude flagged LO settings from
the corrected noise statistic. No hardware adjustments are made.

The saved detection table adds `lo_distance_hz`, `lo_run_length`, `lo_edge`
and `lo_repaired` for the nearest flagged RF sample across probes. Inspect
distance alongside the other fields. Overlapping probes can contribute,
so proximity alone cannot establish whether a candidate depended on repair.
No flagged sample gives NaN distance and a run length of zero. The historical
ECSV column contract is unchanged. Use the subsequent target fit to confirm
a candidate, especially near long gaps.

## Tune response and missing fits

See the [43-observation Tune regression and one-page example](tune-response-regression.md)
for the paired commissioning results, scope and integration checks.

A converged fit can predict the wrong response at the tone used for observing.
The Python fitter now saves a separate `tone_response.ecsv` and
`model_fit/response` for each Tune or target block. Each has one row per acquired
channel. These measurements are advisory. They do not change fit weights,
model parameters, calibration flags, detector selection or tone settings.
Use `ModelFitConfig(response_diagnostics=False)` to omit them for successful
fits. The native backend is unchanged.

### Inspect a Tune

After `SweepReduce`, run the following on each selected block, preserving its
block number. The ordinary `ModelFitConfig()` uses the library defaults.
`ModelFitConfig.beam_commissioning()` explicitly requests the historical
nonlinear, affine-gain analysis with a nonlinearity ceiling of 20 and loaded
Q between 500 and 200,000. The ordinary upper bound remains 100,000.

```python
from tolteca_kids import KidsFind, ModelFit, SweepCheck
from tolteca_kids.model_fit import ModelFitConfig
from tolteca_kids.tone_response import response_table

tree = block.tree
SweepCheck()(tree)
KidsFind()(tree)
ModelFit(ModelFitConfig.beam_commissioning())(tree)
result = tree[ModelFit.result_path()]
response = result["response"].to_dataset(inherit=False)
print(response.attrs["frequency_source"], response.status.values)
```

The automatic table uses the recorded bank of that block. Its
`frequency_source` is `acquired_tone`. To test a science observation, verify
the association of the actual science RF with the Tune block, network and
channel identities first. Pass a mapping from acquired channel IDs to Hz.
This works with a reopened product and requires no refit.

```python
science = response_table(block, result, science_hz=verified_rf_by_channel,
                         report=calibration_table)
```

Use the matching `kids_model.ecsv` as `calibration_table`, or omit `report`
when unavailable. Unknown channel IDs raise an error. Missing or invalid
frequencies produce `missing_rf`. A supplied mapping never falls back to the
Tune bank. The caller establishes the science association. A frequency
match alone cannot establish detector identity.

### Missing data and provenance

* `sweep_check` records `baseline_status` and `positive_baseline_chunks`.
  Zero scatter uses the smallest measured positive scatter among usable
  chunks only when one exists. Without it the baseline is unavailable.
  Nonfinite measurements break the derivative calculation into contiguous
  intervals. A fully disabled bank reports `no_enabled_channels`.
* Check `unavailable_reason` on `kids_find` and `model_fit` before requesting
  a fit or detection view. An unavailable result retains the roster and
  produces no replacement calibration or tone list. The respective
  `view()` raises `KeyError` with the reason. A separate block retains its
  own result. The observing system must still require a valid tone list.
* `model_fit/input_mask.usable` records the pre-fit mask. Original reduced I/Q,
  scatter, counts, spike masks and acquisition information stay in the
  sweep product. The model samples retain the actual optimizer selection.
  `plan_quality` separates insufficient support, nonpositive residual degrees
  of freedom and initial Q outside the configured bounds. These groups are
  skipped individually. Optimizer failures have their own status.
* Inspect `status` before using any score. `channel_quality_flag` includes
  inherited internal group warnings and channel-specific conditions.
  `group_quality_flag` refers to the group at the evaluation frequency.
  `model_flag` is the exported calibration flag for the original bank.
  Read the separate JSON dictionaries `internal_flags` and `model_flags` in
  the metadata. For example bit 13 denotes low power internally and an
  unusable calibration in the export. A missing flag is −1. Keep
  `calibration_group_id`, `recovery_reason`, candidate groups and component
  IDs when a science RF selects a different response.

### Reading a score

One fitted group must contain the RF. Competing groups remain ambiguous.
The data and model use the same local quadratic slope estimate over
measured frequencies within 2.55 steps of the RF. At least three samples
must bracket it. Duplicate frequencies, bad samples and gaps greater than
1.8 steps break support. Position uses the coincident sample or linear
interpolation between its immediate neighbors. Separate `in_fit_span` from
`crosses_fit_span` when comparing results.

For measured and predicted complex slopes $g$ and $p$ in raw I/Q units per Hz,
`slope_ratio` is $|g/p|$, `slope_angle_deg` is the signed angle of $g/p$,
and `model_slope_error` is $|p-g|/|g|$. The analytic derivative follows the
local stationary branch and does not describe a jump. Offset components
are measured minus predicted position projected along and perpendicular
to the measured tangent. A constant trace has no usable direction.

The historical `warning` separates position and slope discrepancies at
five noise units. The comparison uses the larger of the repeat standard
error and a per-quadrature noise floor from second differences of the
residuals. `severe` denotes a magnitude ratio outside (0.5, 2) or an
absolute angle of at least 30 degrees. These are descriptive thresholds.

For $n$ reads at a step, the sample I/Q covariance divided by $n$ estimates
the covariance of the mean. For either local operator with weights $w_j$,
the reported covariance is $\sum_j w_j^2 C_j$, assuming independent steps.
The `position_` and `slope_` fields give the two variances and cross-covariance.
They are measurement uncertainties. No covariance inversion or regularization
is applied. Prediction uncertainty and empirical coverage remain uncalibrated.

With repeat quality enabled, interleaved odd/even means require at least
four reads per step. Their slope error is $|g_{odd}-g_{even}|/|g_{even}|$.
This raw-read check is independent of model selection and may succeed even
when a fit is unavailable. Both halves contributed to the full fit.
For two physical passes, use `compare_passes(first, second, matches=pairs)`
on response tables evaluated at common RF. Each tuple supplies the first and
second channel IDs and independently verified power agreement
(`True`, `False`, or `None` for unknown). Only unique, power-matched pairs
with supported in-span scores are compared. The second pass is the reference.
The table records the shift of the recorded tone between passes.

### Regression checks

Set `TOLTECA_TUNE_REPLAY_DIR` to a directory containing the five original
NetCDF Tune files and run `pytest tests/tolteca_kids/test_tune_replay.py`.
The local commissioning replay on 28 December 2026 gave these results.

| Tune | Network | Result |
|---|---|---|
| 143138, 143458 | NW6 | First passes retained 59 and 24 candidates. The 60 and 23 second-pass channels retained repeat measurements with no usable baseline. |
| 137758 | NW6 | Both candidate counts were unchanged at 536 and 531. |
| 137758 | NW0 | 596 of 633 scored, 65 severe. The calibration ECSV matched revision `9e65132` byte for byte. |
| 137389 | NW2 | 497 of 519 scored, 32 severe. Channel 4 had exported flag zero and a 43.88° full-read slope error. |

Both scored runs used block 1. Its acquired frequencies matched the archived
science bank in both cases. All 1,152 outcome labels and 1,093 scored responses
agreed with the full-read BEAM survey to numerical precision. A separate
raw-read replay across 495 network visits reproduced all 235,399 archived
odd/even slope errors and angles. The 83 failed NW6 visits had no archived
repeat score. The survey-wide comparison did not rerun every optimizer or
any astronomical reduction.

An example of the difference between repeatability and model quality is
137389 NW2 channel 4 at 696.135254 MHz. Its interleaved slope discrepancy
was 3.18% and the full-read model discrepancy was 81.52%. The recorded
calibration flag was zero. The 43.88° full-read angle above uses the archived
science frequency. The separate one-resonance experiment trained on early
reads and compared against late reads gave 43.57°.

As an exploratory check, select scored visits in the archived survey with
`native_tune_flag == 0` and `repeat_slope_error < 0.10`. Of 83,721 such
visits, 1,366 (1.63%) still met the severe slope criterion. Visits can include
the same detector multiple times. The 10% repeat criterion is illustrative.
Neither this count nor the fitted response establishes whether a detector
can be recovered in a science observation.

## Comb headroom and power by frequency

Tone preparation retains the supplied or generated phases by default. Existing
random-search configurations keep their original behavior. To refine just the
input phase vector, set the following under the sweep workflow's tone preparation
configuration.

```yaml
tone_prep:
  enabled: true
  phase_optimization:
    continuous: true
```

Continuous mode defaults to zero random trials. Positive `trials` explicitly
request a sampled random search before refinement. With continuous mode
disabled, a configured random search still defaults to 32 trials. Set both the
phase generator and trial seeds for reproducible random phases. Recompute for
the final ordered comb whenever frequencies, coefficients or masks change.

Continuous mode uses three L-BFGS stages of at most 20, 16 and 12 iterations
(48 total). Each stage sharpens a smooth maximum of complex power on the 4×
grid. Line searches can evaluate the waveform more than once per iteration.
The search uses single-precision FFTs, double-precision phases and a
double-precision sum of exponential weights within 25 log units of the peak.
The best observed 4× peak supplies the refined candidate. A separate
double-precision calculation checks the input, optional random winner and
refined candidate at 8×. Only a reduction of the 8× peak without an increase at DAC
samples can replace the input. Both grids use the signed, quantized frequencies
of the final positive bin owners. The original vector remains eligible.
The attenuation limit uses the larger checked peak even if no phase changes.
A marginal target may therefore be rejected even when a sampled-only
calculation fits. The solver preserves requested powers and quantizes drive
attenuation down to 0.25 dB steps. Any increase in requested power requires a
separate decision. Verify the actual controller's gain, attenuation, phase
readback, analog linearity and ADC margin before using additional headroom.
The interpolated peak assumes ideal band-limited reconstruction.

Read the preparation dataset or the metadata of `tone_power.ecsv`.
`tone_phase_source` identifies the winner. Crest factors are linear peak
power divided by mean power. `tone_crest_factor_8x_initial` and
`tone_crest_factor_8x` are populated for continuous mode. `dac_peak` and
`tone_peak_checked` are sampled and checked voltage fractions after scaling.

When using a controller LUT, point `tone_amps_lut_root` at the directory
containing `toltecN/amps_correction_lut.csv`. Follow each network's configured
link when assembling an offline copy. These files contain relative voltage
amplitudes against absolute RF frequency in Hz. Phase refinement uses the
final assigned amplitudes and never applies an additional LUT correction.

Every prepared comb and requested acquired-comb power diagnostic includes
`tone_band_limits_hz` and `tone_band_summary`. Each region records count,
fraction of active bins and fraction of their summed squared voltage
coefficients. Count rows with `tone_emitted_owner` true only. Replaced or
masked rows can share a frequency code without contributing to the sum.

| tone_band | Region | Signed emitted offset from LO in MHz |
|---:|---|---|
| −2 | lower_outer | ≤ −220 |
| −1 | lower_shoulder | (−220, −200] |
| 0 | interior | (−200, 200) |
| 1 | upper_shoulder | [200, 220) |
| 2 | upper_outer | ≥ 220 |

These diagnostics leave the amplitudes unchanged. They describe commanded
power fractions. Converting them to power at a detector requires the
frequency-dependent forward gain.

### Sparse Tune groups

After masking, each associated channel needs at least three usable measured
samples with nonzero frequency span. The screening step marks the entire
affected group as having insufficient frequency support before sending other
groups to the fitter. Existing fit window and gain defaults are unchanged.
