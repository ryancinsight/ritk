# 0074 — Public lengths are physical millimetres, voxel counts are typed opt-ins

Status: Accepted

Roadmap decision 2, owner decision of 2026-12-14 ("Millimetres everywhere"). Settles the unit question behind [#1177](https://github.com/ryancinsight/ritk/issues/1177), the Demons bug that forced the decision, and behind [#1207](https://github.com/ryancinsight/ritk/issues/1207), [#1215](https://github.com/ryancinsight/ritk/issues/1215), [#1224](https://github.com/ryancinsight/ritk/issues/1224), [#1237](https://github.com/ryancinsight/ritk/issues/1237) and [#1326](https://github.com/ryancinsight/ritk/issues/1326). Roadmap decision 3 (aequitas types on all public APIs) sets how the rule is enforced.

## Problem

Public sigmas, radii, distances, step sizes and spacings are raw `f64`, `f32` or `usize`. The unit is stated in prose, chosen by a runtime flag, or left implicit, so the same value means millimetres in one call and voxels in another:

- `GaussianSigma::new(2.0)` is 2 mm in `GaussianFilter` and 2 mm or 2 voxels in `DiscreteGaussianFilter`, depending on a later `SpacingMode` setter.
- `BilateralFilter::new(spatial_sigma, range_sigma)` takes voxels beside intensity units in two swappable `f64` arguments.
- `SignedMaurerDistanceMapImageFilter` writes mm or voxel distances into the same `f32` image, chosen by `use_image_spacing`.
- `MarchingCubesFilter` takes spacing as `[x, y, z]` while `Image::spacing()` is `[z, y, x]`.
- Demons computes its force in mm and accumulates it into a voxel displacement (#1177); DTI tractography steps a mm direction in index space (#1207); diffusion time steps assume unit spacing (#1215).

Each of these compiles and is silently wrong on anisotropic grids, which is the normal case for CT and MRI.

## Decision

1. **Every public length is physical.** A sigma, radius, distance, step size, tolerance, displacement or spacing in a public signature is an aequitas `Length` (`aequitas::systems::si::quantities::Length`, built with `Length::from_unit::<Millimeter>` as ritk-io and ritk-connectome already do), or a ritk-spatial type whose components are such lengths (`Spacing<D>`, or a typed displacement or offset vector). Unitless direction vectors stay unitless. New typed APIs state their defaults in millimetres.
2. **Voxel counts are a separate type.** Where an algorithm genuinely works in index units, it takes a dimensionless ritk newtype (for example `VoxelSigma`, `VoxelRadius`, `VoxelCount`) that cannot be built from or compared with a `Length`. These newtypes live in ritk-spatial beside the index types of #1173, not in aequitas.
3. **No unit flags.** `SpacingMode`, `use_image_spacing` and similar switches are removed. The argument's type selects the unit: a filter that supports both offers two constructors, one taking `Length` and one taking the voxel newtype.
4. **Geometry comes from the image.** A filter that needs spacing reads it from the `Image`, in tensor order, rather than from a separate array. Where a separate spacing is unavoidable it is a `Spacing<D>`, never a raw array.
5. **Kernels stay untyped.** Typed values are converted to voxel `f64` once, outside the hot loop, using the image's spacing. Newtypes are `#[repr(transparent)]` and add no runtime cost.
6. **Boundaries convert once.** Python, CLI and file DTOs keep plain numbers in millimetres and convert to `Length` at the boundary. Their documentation states the unit.
7. **Stability bounds use spacing.** A time step whose admissible range depends on spacing is checked against the image's `Spacing<D>`, or computed from it, rather than documented as a dimensionless constant.

Intensity-valued parameters (bilateral range sigma, Canny thresholds, isovalues) are not lengths and follow the modality-value typing of #1167 and #1284. Mass and activity parameters, such as the SUV body-weight inputs of #1326, use aequitas `Mass` and `Activity` under decision 3, reusing ritk-io's typed SUV path.

## Migration

The 0.5 patches apply the rule crate by crate, each as one reviewed PR:

- 0.5.0 moves the workspace to the aequitas cohort and builds ritk-spatial on Gaia's typed `Grid`.
- 0.5.2 adds typed points, index orders and spacing (#1173, #1174) beside the raw APIs and deprecates the raw ones.
- 0.5.4 applies this ADR to ritk-filter (#1326): the new typed APIs state their defaults in millimetres, and the deprecated raw APIs keep their current behaviour.
- 0.7.5 fixes Demons (#1177) with an anisotropic-spacing test of known displacement.
- 0.8.1 fixes the spacing-dependent time steps (#1215, #1246, #1191).

Raw signatures are deprecated for one minor and removed in the next, as the roadmap's deprecation rule states.

## Verification

- Compile-fail tests show that a `Length` cannot be passed where a voxel newtype is expected, and the reverse.
- Each migrated filter has an anisotropic-grid test (for example 1 × 1 × 3 mm) whose expected result is computed in millimetres.
- Benchmarks of migrated kernels show no regression beyond noise against the untyped version.
- aequitas stores lengths in metres, so a millimetre value does not always survive mm → m → mm bit-exactly. Filters with exact SimpleITK parity today (for example the Maurer distance map and the discrete Gaussian) keep their parity tests exact: they convert to voxel `f64` once from the typed value, and any tolerance a test needs is stated in that test with its reason.
