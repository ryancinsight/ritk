# Elastix Parameter Maps

`ritk-registration::elastix` is ritk's counterpart to the elastix
parameter-map contract (ritk #1859): registrations configured by
named text parameters — `(Transform "AffineTransform")`, per-resolution
schedules, metric and optimizer selections — instead of code, with the
result returned as a *transform parameter map* that a
transformix-equivalent path applies to images and point sets.

The module's governing rule is **named fidelity**: every parameter in
a map is either applied, recognized-but-not-applied with a recorded
reason, or refused by name. Nothing is silently dropped, and a
registration whose map names a capability the engines do not have
fails by name before any optimization runs.

## The three layers

| Layer | API | Job |
| --- | --- | --- |
| Model | `ParameterMap`, `TransformParameterMap` | Ordered, lossless parse/serialize of the elastix text format. The model preserves unrecognized entries verbatim; recognition is not the parser's job. |
| Vocabulary | `fidelity_report` | Accounts for every entry as `Applied`, `RecognizedNotApplied { reason }`, or `RefusedByName { reason }`, by value and by stage. |
| Execution | `register`, `register_with_spacing`, `transformix`, `transformix_points` | Runs maps on the existing engines and applies stored maps through the existing resampling paths. No parallel engine. |

## Coordinates

Everything in this module is in **index coordinates**: images are
`Array3<f64>` volumes in `[z, y, x]` axis order, while parameter
values follow elastix's `(x, y, z)` order. Physical↔index conversion
stays where it already lives (`classical::native`); the one spacing
input, `register_with_spacing`'s `spacing_xyz`, exists to convert
`FinalGridSpacingInPhysicalUnits` into voxel units.

## Execution mapping

- **Affine-family stages** (`TranslationTransform`, `EulerTransform`,
  `AffineTransform`) run on the classical engine at every resolution
  of the map's image pyramid schedule, warm-starting each finer
  resolution from the coarser result. The metric is Mattes mutual
  information (or normalized MI), with histogram ranges derived from
  the image data. Legacy gradient-descent names are recognized but
  unapplied. The existing engine still runs its pattern search.
- **B-spline stages** run on the FFD engine, whose multi-level
  control-grid refinement plays the pyramid's role. The FFD engine
  optimizes normalized correlation, so a B-spline map naming mutual
  information is refused by name — this includes the standard
  model-zoo B-spline file. The engine's control spacing is a whole
  number of voxels; a fractional request is refused, not rounded.
- **Chains** run in file order. Between stages the moving image is
  re-warped by the composed transform so far (always linearly,
  whatever the output map declares), and each stage optimizes on top
  of the previous ones. The returned map's sections are stored in
  **application order**: the first section is applied to a point
  first. (Elastix numbers its chained files in registration order and
  links them with `InitialTransformParametersFileName`; the ordering
  convention is the serialization difference, not a semantic one.)

## QuasiNewtonLBFGS

For translation and affine stages using a single Mattes MI metric,
`(Optimizer "QuasiNewtonLBFGS")` selects Daedalus. The objective minimizes
negative MI over full valid overlap. Trial poses with less than 25% of the
fixed samples valid are outside the domain. The relative gradient test
uses centered, scaled index-space increments from the level's warm start.
The affine variables express displacements over each half-axis. Each
resolution gets fresh correction history and one reusable histogram.

| Control | Default | Accepted input |
| --- | --- | --- |
| MaximumNumberOfIterations | 100 | 0–1,000,000 accepted steps per level |
| LBFGSUpdateAccuracy | 5 | 0–1024 pairs, zero disables corrections |
| MaximumNumberOfLineSearchIterations | 20 | 1–1024 trials per direction |
| StepLength | 1 | Finite and at least 1e-20 |
| LineSearchValueTolerance | 0.0001 | Positive c1 below c2 |
| LineSearchGradientTolerance | 0.9 | c2 below one |
| GradientMagnitudeTolerance | 0.000001 | Nonnegative, finite |
| StopIfWolfeNotSatisfied | true | Only true |

Supply one value or one per resolution. Counts are integers. The stage
accepts 1–64 levels, a single 5–4096 bin count, and positive integer
pyramid factors up to 65536. Duplicate entries are refused. The stage
report gives the accepted steps, joint evaluations, positive-sign MI and
termination for each level. A search stall retains the last accepted pose.
An invalid initial evaluation fails the stage.

This is algorithm-level support. The provider uses strict strong Wolfe
with expansion and interval subdivision. Elastix uses More–Thuente.
Sampler controls, automatic scale estimation and smoothing retain their
individual fidelity dispositions. The stock affine fixture still requires
linear interpolation for execution. For an independent comparison, run
`scripts/elastix_lbfgs_reference.py` with itk-elastix 0.25.4 and compare
the output with `crates/ritk-registration/tests/elastix_lbfgs.rs`.

## Transformix

`transformix` resamples the moving image through a stored map on its
own grid. All-affine chains compose into a single matrix and go
through the trilinear / nearest-neighbour resamplers; chains with
B-spline sections warp per-voxel through the classical `Grid`
sampler, whose B-spline displacement evaluator follows the FFD
engine's basis convention and agrees with its dense warp path.
`DefaultPixelValue` fills samples outside the moving image's support.
`transformix_points` applies the same composition to point sets.

The resampling settings are read from the final section, as elastix
reads them from the final transform file: a B-spline resampler above
order 1 is refused by name (cubic B-spline resampling exists in
`ritk-interpolation` on Coeus tensors; the `f64` adapter is not built).

## Known refusals (by design, all named)

- `SimilarityTransform`, `WeightedCombinationTransform`, spline-order
  ≠ 3 B-spline transforms, and any unrecognized transform name.
- Mutual information on B-spline stages; mean-squares on the
  classical path; penalty metrics are recognized, not applied.
- `QuasiNewtonLBFGS` on Euler and B-spline stages, discrete normalized
  MI or multiple metrics. `FullSearch` and `Simplex` remain unavailable
  as primary optimizers.
- Nearest-neighbour sampling during optimization; B-spline
  interpolation above order 1; non-identity `GridDirection`;
  `HowToCombineTransforms "Add"`; chained initial-transform files.
- Initial `TransformParameters` on a B-spline stage — pass the
  initial transform as a preceding affine stage instead.
