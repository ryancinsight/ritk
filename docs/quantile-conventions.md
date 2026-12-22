# Quantile ownership and estimator contracts

This migration addresses Tyche #221 without choosing a single estimator for
algorithms that use different statistics. The migrated consumers obtain
sample ranks and interpolation from Tyche. A probability is a checked value: exact
`EmpiricalProbability` for rational ranks or `UnitProbability` for explicitly
rounded floating input. Percentages cross `UnitProbability::from_percent`;
fractions cross `UnitProbability::new`.

## Migrated consumers

| Consumer | Convention | Provider and retained behavior |
| --- | --- | --- |
| `ritk-statistics::image_statistics` | `floor(n*p)` | `SelectionSample::floor_rank_quantiles` for exact 1/4, 1/2, 3/4; suffix selection; immutable public input still cloned only once |
| Nyúl-Udupa training and application | Hyndman–Fan type 7 | `SortedSample::linear_quantile_f64`; arbitrary configured percentages retain floating resolution; sorted sample checked once per image |
| WhiteStripe intensity bounds | Hyndman–Fan type 7 | `SortedSample::linear_quantile_f64`; existing width clipping remains at the algorithm boundary |
| WhiteStripe foreground center and KDE IQR | midpoint median / type 7 | `SortedSample::median` and exact rational `linear_quantile` quartiles |
| Noise estimation | midpoint median and MAD | `SortedSample::median_absolute_deviation`; one sample sort, no second deviation sort; Gaussian multiplier stays 1.4826 |
| Four windowing/registration book examples | `floor(n*p)` | typed rational inputs and `SelectionSample::floor_rank_quantile`; existing explicit filtering of nonfinite data remains in examples |
| Registration comparison figure | `floor(n*p)` | batch exact 2/100 and 98/100 selection |
| Diffusion background mask | `floor(n*98/100)` | shared `floor_rank_index` preserves IEEE total ordering and existing per-voxel fit handling; nonfinite values can influence the global threshold; a zero-voxel series yields empty maps, while absent acquisition volumes remain an error |
| Tractography book length summary | upper median = `floor(n/2)` | shared exact `floor_rank_index`; IEEE total order retained |

For `[1,2,3,4]`, the quartiles are `[2,3,4]` (floor rank),
`[1,2,3]` (type 1), and `[1.75,2.5,3.25]` (type 7).
The conventional midpoint median is 2.5. In particular, `ImageStatistics`
p50 remains 3. It is now documented as an upper middle observation.

The f32 Nyúl interpolation is evaluated in f64 before rounding once to f32;
small last-bit changes and finite-range improvements are intentional. The
estimator remains type 7. Dynamic Nyúl and WhiteStripe probabilities use the
explicit binary64 rank `(n - 1) * p`, as the original RITK implementations
did. Tyche 0.6.1's `linear_fraction` instead used exact dyadic ranks for most
binary64 inputs. The distinction is observable at rounded rank boundaries:
with four values, the configured percentage `100.0 / 3.0` rounds to rank 1
after division by 100 and multiplication by 3. The Nyúl regression records
that floating contract. Exact quartile landmarks use rational probabilities.

Native Nyúl error-returning paths
propagate invalid data/probability errors; its legacy infallible training path
retains a panic contract. Noise estimation retains zero for empty/singleton
input, returns NaN for nonfinite samples of length at least two, and retains
IEEE infinity for an out-of-range finite estimate. Extreme finite inputs can
now produce a valid MAD where the old two-sort f32 arithmetic overflowed.

The documented Nyúl configuration range remains finite percentages in
`[0,100]`. The old local helper accidentally returned an endpoint for some
invalid percentages (negative ranks saturated to zero and the upper index
was capped), while other out-of-range values could panic. Checked provider
construction now reports an error consistently on fallible paths, including
for singleton samples. This is an intentional correction of undocumented
invalid-configuration behavior, not clipping of valid percentages. WhiteStripe's
explicit `[0,1]` boundary clipping remains unchanged.

The earlier shared-provider integration in RITK #1516 also migrated image
moments and landmark means to Tyche. This follow-up retains the checked
Moirai-merged moments, Nyúl `CheckedMean` accumulators, and WhiteStripe
population summaries and partition-point stripe selection.

## Deliberately separate domains

These were inspected and are not unweighted finite-sample quantile aliases:

| Component | Contract / reason retained |
| --- | --- |
| Rank and percentile filters (`ritk-filter/src/rank`) | Native neighborhood order statistic over voxel types, with SciPy `floor(n*p/100)` floating evaluation and per-window selection; includes integer and nonfinite total-order policies |
| Median filter and median projection | ITK-style upper middle observation, not midpoint sample median; total ordering of IEEE voxel values is explicit |
| BoxRank filter | `floor((n-1)*p)`, analogous to the lower endpoint of type 7; distinct from `floor(n*p)` and intentionally unchanged |
| Histogram matching | Weighted binned CDF with within-bin interpolation; changing to a raw sample quantile changes the algorithm |
| Triangle threshold | Weighted cumulative histogram bin crossing used by the geometric threshold construction |
| DICOM reader spacing and AsterSlice acquired-plane spacing | Geometric midpoint-median calculations tied to gap validation and Aequitas length conversion; preserved in this proposal |
| Descriptive-statistics book reference | Deliberately independent sorted oracle used to check ImageStatistics; not a production provider |
| Eigenvalue sorts, correspondence ordering, and robust trim selection | Algorithm ordering/optimization rather than a configurable sample-quantile API |

## Statistical references

- R `stats::quantile`, types 1 and 7:
  <https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html>
- NumPy `quantile`, `inverted_cdf` and `linear`:
  <https://numpy.org/doc/stable/reference/generated/numpy.quantile.html>

NumPy's `lower` is based on `(n-1)*p`; it is not the legacy floor-rank
`floor(n*p)` convention. Tests use tabulated reference values and independent
behavioral witnesses, including WhiteStripe stripe membership and bandwidth,
Nyúl landmarks/transform, and noise MAD.

## Release order

1. Qualify and publish additive `tyche-core` 0.6.2 after review approval.
2. Refresh the RITK registry lockfile against the actual published checksum.
3. Run RITK native integration and affected example build checks with that
   registry dependency on Linux, macOS and Windows before merging the consumer
   migration. The quantile-qualification workflow runs the statistics and
   diffusion suites plus all six affected example targets on every platform.

The proposal deliberately does not invent a future crates.io checksum or
commit a temporary Git/path override. A local verification overlay can test
the exact proposed provider and consumer sources before publication.
