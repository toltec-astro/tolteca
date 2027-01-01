# TolTEC readout calibration and drive power

[Read the engineering review (PDF)](TolTEC_readout.pdf) · [LaTeX source](TolTEC_readout.tex) · [Sweep configuration](../kids-reduction.md) · [Paired Tune regression](../tune-response-regression.md)

This 1 January 2027 review covers the v3 changes from `77740e0` through
`eb977c8`. Page 15 separates the code under review from the proposed
commissioning tests. The default finder leaves the VNA data alone and
the phase optimizer requires explicit configuration. The experimental
DriveFit selector, gain curvature, narrower windows and edge power
reductions remain offline trials. No operating LUTs are included.

## Rebuild the report

From this directory, use the seven supplied vector figures with Tectonic.
To redraw them first, run the optional Python command in an environment
with Python 3.10+, NumPy, pandas and Matplotlib 3.6+.

```sh
python plots.py
tectonic TolTEC_readout.tex
```

The numerical summaries support figure regeneration and aggregate checks.
They cannot recreate the raw-data fits. The reduced tables deliberately
omit controller files, raw sweeps and detector-level tone lists. Except
where specified, each visit counts a recorded channel on one observation.
Repeated visits can include the same physical detector.

## Reading the tables

All tables are in [data](data/). Frequencies in offset bands are relative
to the LO. Gains are in dB. A positive margin is available for a possible
change to the common scale. The measurements in the report used existing
settings.

| Pages | CSV stems | Interpretation |
| --- | --- | --- |
| 3–4 | example, vna, injections, nearby | Relative probe amplitudes in dB vs LO offset in kHz, affected sweep counts, NW7 controlled disturbances and real comparison pairs. Match tolerances in column suffixes are in Hz. Compare linear and uncorrected on the same 94 inputs. |
| 5 | curvature, networks | Time and absolute displacement cells for all qualifying pairs, then consecutive-pair statistics by network. Lag in hours, shift in ppm and errors in percent. |
| 8 | tune_common, tune_coverage | Matched slope and position fractions vs full counts and parameter shifts. Use H suffix and group all for held-out medians. The no_cap sample matches A, C and CS. The coverage file uses pairwise overlap with A for its error columns, in percent. |
| 9 | drive, historical_tune | Selection counts by network and absolute nonlinearity errors against later Tune estimates. |
| 10 | windows, coverage, subsequent | Across-power consistency, coverage on the nine-network comparison, and prediction at later Tune centers. Slope and position columns in subsequent are percentages. |
| 11 | response | One row per 50 MHz bin and ladder. IF is the lower edge in MHz. Normalized is the corrected NW11 deficit in dB. |
| 12 | phase | Phase search variants by comb. Compare guard_gain on the dense grid with usable relative to the old sample grid. v3_48 is the integrated implementation. |
| 13–14 | bands, beams, science, edges, projection | Per-map and pooled NW11 regions, actual final comb trials, network-level loopback trials and extrapolated nonlinearity. The all rows duplicate the union of matched and additional sets in bands. The figure uses that union once. |
| 15 | separation | Illustrative sensitivity weight at risk by band and cut in mean loaded linewidths. |

A is affine and C uses the previous VNA coefficient. N and CN use the
universal 88 kHz cap. CS uses the selective cap. The H suffix marks a
withheld center in the Tune experiment. For the edge trial, band3 and
band6 select [210,230) MHz with 3 and 6 dB reductions. The wide6 interval
is [200,230) MHz. The low6, high6 and both6 rules use the outer 220 MHz
threshold. The high200 rule includes everything from +200 MHz upward.

## Numerical limitations

The original DriveFit control reused 189 steps. Refitting NW2, NW9 and
NW11 on 151479 reproduced all 486 screened choices within 0.000022 dB
but two severe flags changed among 15,293 component rows. Some individual
solutions differ substantially. The CN run on NW11 in 150699 needed
the alternate LAPACK gesvd driver for one finite-matrix decomposition.
The reconstructed matrix passed the numerical check. Parameter consistency
and later Tune comparisons share modeling assumptions.

The eight directly matched NW11 science combs were 148670, 148718,
149125, 151126, 151593, 151600, 151719 and 151726. The other eleven
beammaps test sensitivity trends only. A projected crossing of 0.2 is
neither a measured change in sensitivity nor evidence that the chosen
drive is optimal.
