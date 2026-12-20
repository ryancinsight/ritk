# Offline metric surface registration (#1646)

This is a headless **sparse surface sample** registration API in
`ritk-registration::classical::surface_registration`, for synthetic
phantoms and rigid fixtures. It does not reconstruct a surface, estimate
scale, align continuous triangles, process patient data, or control hardware.

## Frames and metric admission

Normalize each independently calibrated capture to mm before invoking
`register_surface_samples`. The two Cartesian frames must be right-handed.
The caller establishes units, handedness and asset revisions (Atlas #983).
With the Aequitas conventions used by the format-4 workspace (#1654), convert
lengths with `Length::in_unit::<Millimeter>()`; no unitless capture or guessed
scale is admitted. `SurfaceScale::ConfirmedMillimetres` asserts independent
calibration, not just a file extension or a unit tag. `Unconfirmed` and
`KnownMismatch` fail without exporting any matrix. Incorrect calibration
may cause insufficient overlap, but arbitrary partial geometry cannot
uniquely diagnose scale. A similarity transform is never fitted.

The output `scan_to_reference` uses the existing AffineTransform row-major
homogeneous column-vector convention; it maps scan frame mm to reference
frame mm directly. In #1654's frame graph this can be a scan-to-reference
edge **only after** the caller verifies frame names, right-handed normalized
coordinates, asset revisions and independent pose QA. It is not an image
pull transform. Do not invert it for this edge; if the registration arguments
are exchanged, the requested map is reversed.

## Algorithm and work contract

- Canonical lexicographic order and exact deduplication (including signed
  zero); reject nonfinite inputs, fewer than four distinct samples, or more
  than 64 supplied samples per frame. Absolute coordinates must be at most
  1e6 mm in magnitude; radius is between 1e-6 and 1e6 mm.
- Search all scan triples with altitude greater than twice the match radius
  from their longest edge. A sorted reference edge index supplies both
  orientations within twice the match radius; the two other metric edge
  lengths must also agree within that tolerance. No supplied pairs, pose
  hints or orientation cues are used.
- Generate each rigid seed through the existing ADR 0025 Kabsch and
  noncollinearity checks. Reuse Gaia 0.9 BVH over singleton sample AABBs:
  cube query, exact Euclidean-radius gate, and bidirectional reciprocal
  nearest samples. Each match has distinct scan and reference endpoints.
  Refit only mutually supported pairs, using the shared rigid fit. Require
  a stationary, noncollinear consensus and proper rotation.
- Score every candidate over the full sample populations (largest
  reciprocal support, then lowest RMS). Both overlap denominators include
  all distinct samples in their respective populations, including clutter
  and unobserved reference samples. This is **sample** coverage, not area.
  Keep all admissible candidates until enumeration completes. Reject a
  distinct candidate within the configured support and RMS margins;
  distinguish solutions by relative rotation and scan-centroid displacement.
- A hard cap of 10,000,000 third-endpoint checks, configurable hypothesis
  cap (1–100,000), per-hypothesis refit cap (1–50), and a 100,000,000
  worst-case point-distance check allowance bound work. Each scoring pass
  is charged the full product of sample counts, even with BVH pruning.
  Truncation or unresolved admissible refinement is non-success,
  `SearchExhausted`. Degenerate, weak or nonstationary inadmissible fits
  cannot be exported. The default one-match ambiguity margin is a synthetic
  choice; callers must set tolerances for their fixture and sampling density.
  The 64-point cap is admission, not a completion guarantee: 64 distinct
  points have 41,664 triples, beyond the default 20,000 hypothesis cap
  even before spurious compatible triangles are considered.

Enumeration is exhaustive only for eligible discrete seed triangles under
the work bounds. Sampling density, occlusion and finite tolerance can hide
a pose or a competing basin. This is not a globally optimal rigid solution,
continuous point-to-mesh distance, complete observability proof, or absolute
metric calibration. In particular, sparse regular features, clutter that
looks like the reference, and unmodeled near-symmetry can defeat any
sample-only gate. Obtain additional disambiguating measurements; do not
interpret a low fit residual as a held-out error.

## Independent synthetic qualification

```sh
cargo test --locked --release -p ritk-registration \
  --test surface_registration_qualification -- --nocapture
```

The independent test oracle uses Rodrigues rotation and analytic inverse,
not the fitter. Six held-out landmarks are absent from fit samples. Tests
print translation norm error (mm), SO(3) angle error (degrees), maximum and
RMS held-out target registration error (mm), fit RMS, both sample overlaps,
inlier count and hypotheses. Exact, reversed and half-turn cases require
translation/max TRE <= 1e-6 mm and angle <= 1e-5 degrees. The partial/noisy
case omits 7 of 20 reference samples, adds 3 outliers to 13 observed
samples, and adds component perturbations bounded by 0.05 mm; translation
<= 0.2 mm, rotation <= 0.25 degrees, and max TRE <= 0.35 mm. These are
synthetic verification thresholds, not clinical tolerance specifications.

Negative tests cover metric admission, 25% geometric scale error despite
claimed confirmation, reflection, collinearity, exact rotational symmetry,
repeated partial patches, one-match near-symmetry, insufficient overlap,
invalid inputs and bounded search. A positive independently staggered physical
facet fixture checks distinct (not just permuted) sampling. The hosted
workflow records actual errors and refuses a missing qualification test. Continuous surfaces, dense captures and actual
capture reconstruction remain separate work.
