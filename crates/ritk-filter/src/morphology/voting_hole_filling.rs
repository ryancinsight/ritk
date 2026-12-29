//! Voting binary hole-filling filter (`itk::VotingBinaryHoleFillingImageFilter`).
//!
//! # Mathematical Specification
//!
//! A specialisation of voting-binary that **only fills** hole candidates and
//! never removes foreground. A candidate voxel `p` becomes foreground when the
//! number of foreground voxels in its `(2r+1)` neighbourhood reaches the
//! majority threshold; every other voxel is written as foreground:
//!
//! ```text
//! threshold = (W − 1) / 2 + majority_threshold,   W = Π_d (2 r_d + 1)
//! I_out(p) = fg_out  if ¬C(I(p))                                (not a candidate)
//!          = fg_out  if  C(I(p))  AND  N_fg(p) ≥ threshold      (hole filled)
//!          = bg      otherwise
//! ```
//!
//! where `F` is the [`Foreground`] predicate, `N_fg(p)` counts the window
//! voxels for which `F` holds, `fg_out` is [`Foreground::output_value`] and the
//! candidate predicate `C` is chosen by [`HoleFillCandidates`]:
//!
//! - [`HoleFillCandidates::BackgroundValue`] (ITK): `C(v) ⇔ v = bg`. Only
//!   voxels equal to `background_value` can be filled; every other value,
//!   including a label that is neither foreground nor background, is written as
//!   `fg_out`.
//! - [`HoleFillCandidates::NonForeground`] (ritk before #1651): `C(v) ⇔ ¬F(v)`.
//!   Any voxel that is not foreground can be filled; a candidate that does not
//!   fill is written as `bg`, so a non-foreground, non-background value becomes
//!   background unless its neighbours fill it.
//! - [`HoleFillCandidates::ByPredicate`] (default) picks one of the two from
//!   the predicate. [`Foreground::Exactly`] takes the ITK rule, so SimpleITK
//!   parity holds. [`Foreground::Above`] takes `NonForeground`: ITK has no
//!   threshold predicate, and its rule would write a sub-threshold value such
//!   as `0.3` under `v > 0.5` as foreground, which the predicate classes as
//!   background. Under `NonForeground` every voxel keeps the predicate's class
//!   unless it fills.
//!
//! [`Foreground::Exactly`] is ITK's `ForegroundValue` equality (the SimpleITK
//! parity path); [`Foreground::BINARY_MASK`] (`v > 0.5`) lets a `255` mask
//! vote, as for [`super::voting_binary::VotingBinaryImageFilter`] (#1623).
//!
//! # Boundary
//!
//! Replicate (clamp) — out-of-bounds neighbours take the edge voxel's value, and
//! the neighbourhood size `W` is the **full** `(2r+1)^D` regardless of image
//! extent. On a `z = 1` (2-D) volume the `z` neighbours clamp onto the single
//! plane, so each in-plane pixel is counted three times and `W = 27` for
//! `r = 1`. Pinned against `sitk.VotingBinaryHoleFilling`: a corner background
//! voxel with in-bounds foreground neighbours fills (clamped fg count 15 ≥ 14),
//! which a constant/zero boundary (count 9) would not.
//!
//! # ITK Parity
//!
//! Corresponds to `itk::VotingBinaryHoleFillingImageFilter`. Defaults
//! `Radius = 1`, `MajorityThreshold = 1`, `ForegroundValue = 1`,
//! `BackgroundValue = 0`. `ThreadedGenerateData` in ITK's
//! `Modules/Segmentation/LabelVoting/include/itkVotingBinaryHoleFillingImageFilter.hxx`
//! (unchanged from v4.13 to v5.4) votes only when the centre pixel equals
//! `BackgroundValue`, and its `else` branch writes `ForegroundValue` for every
//! other centre value; [`HoleFillCandidates::BackgroundValue`] is that rule,
//! and the default for [`Foreground::Exactly`] (#1651). `BirthThreshold` is set in `BeforeThreadedGenerateData` as
//! `(W − 1) / 2 + MajorityThreshold`, with a `ZeroFluxNeumannBoundaryCondition`
//! (the clamp above). Unlike [`super::voting_binary::VotingBinaryImageFilter`]
//! (which uses a shrink window), this clamps the boundary to match ITK on 2-D
//! and bordering voxels.
//!
//! The iterative form follows `itk::VotingBinaryIterativeHoleFillingImageFilter`
//! (`GenerateData`): it stops after the first pass that fills no candidate
//! (`GetNumberOfPixelsChanged() == 0`, which counts births only).

use super::types::Foreground;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};

/// Which voxels a voting hole-filling pass may fill.
///
/// Every choice writes binary output `{bg, fg_out}`; they differ only for input
/// values that are neither foreground nor `background_value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HoleFillCandidates {
    /// [`BackgroundValue`](Self::BackgroundValue) for [`Foreground::Exactly`]
    /// (ITK, SimpleITK parity) and [`NonForeground`](Self::NonForeground) for
    /// [`Foreground::Above`], so a sub-threshold value is never written as
    /// foreground unless it fills.
    #[default]
    ByPredicate,
    /// Only voxels equal to `background_value` are filled; every other voxel is
    /// written as foreground. This is ITK's rule
    /// (`itkVotingBinaryHoleFillingImageFilter.hxx`, `ThreadedGenerateData`) and
    /// the SimpleITK parity path.
    BackgroundValue,
    /// Every voxel the [`Foreground`] predicate rejects is a candidate, and a
    /// candidate that does not fill is written as `background_value`. This was
    /// ritk's only behaviour before #1651; choose it to keep that output.
    NonForeground,
}

impl HoleFillCandidates {
    /// The concrete rule for `foreground`: [`ByPredicate`](Self::ByPredicate)
    /// resolves to [`BackgroundValue`](Self::BackgroundValue) for
    /// [`Foreground::Exactly`] and [`NonForeground`](Self::NonForeground) for
    /// [`Foreground::Above`]; the other choices are returned unchanged.
    #[must_use]
    pub fn resolve(self, foreground: Foreground) -> Self {
        match (self, foreground) {
            (Self::ByPredicate, Foreground::Exactly(_)) => Self::BackgroundValue,
            (Self::ByPredicate, Foreground::Above(_)) => Self::NonForeground,
            (rule, _) => rule,
        }
    }
}

/// Voting binary hole-filling filter (ITK `VotingBinaryHoleFillingImageFilter`).
#[derive(Debug, Clone, Copy)]
pub struct VotingBinaryHoleFillingImageFilter {
    /// Per-axis neighbourhood radii `[rz, ry, rx]`. ITK default `[1, 1, 1]`.
    pub radius: [usize; 3],
    /// Votes above the half-window majority required to fill. ITK default `1`.
    pub majority_threshold: usize,
    /// Foreground predicate. Default `Exactly(1.0)` (ITK `ForegroundValue = 1`).
    pub foreground: Foreground,
    /// Background intensity. ITK default `0.0`.
    pub background_value: f32,
    /// Which voxels may be filled. Default [`HoleFillCandidates::ByPredicate`]:
    /// ITK's rule for [`Foreground::Exactly`], the predicate's class for
    /// [`Foreground::Above`].
    pub candidates: HoleFillCandidates,
}

impl VotingBinaryHoleFillingImageFilter {
    /// Construct with explicit parameters and the
    /// [`HoleFillCandidates::ByPredicate`] rule (ITK's for an `f32` or
    /// [`Foreground::Exactly`] argument).
    pub fn new(
        radius: [usize; 3],
        majority_threshold: usize,
        foreground: impl Into<Foreground>,
        background_value: f32,
    ) -> Self {
        Self {
            radius,
            majority_threshold,
            foreground: foreground.into(),
            background_value,
            candidates: HoleFillCandidates::default(),
        }
    }

    /// Choose which voxels may be filled.
    /// [`HoleFillCandidates::NonForeground`] reproduces ritk's output before #1651.
    #[must_use]
    pub fn with_candidates(self, candidates: HoleFillCandidates) -> Self {
        Self { candidates, ..self }
    }

    /// Apply the hole-filling pass to a 3-D image.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Image<f32, B, 3> {
        let (vals, dims) = extract_vec_infallible(image);
        let out = self.hole_fill_pass(&vals, dims).0;
        rebuild(out, dims, image)
    }

    /// Coeus-native sister of [`VotingBinaryHoleFillingImageFilter::apply`].
    ///
    /// Runs the identical single-pass majority-vote hole fill via the shared
    /// `hole_fill_pass` host core on the image's
    /// contiguous host buffer, so the result is bitwise-identical to the Coeus
    /// path. No Coeus tensor is constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            self.hole_fill_pass(vals, dims).0
        })
    }

    /// Substrate-agnostic host core: one majority-vote hole-filling pass
    /// (replicate boundary, full `(2r+1)^D` window) on a flat z-major buffer.
    /// Returns the output and the number of candidates it filled (ITK's
    /// `NumberOfPixelsChanged`). Single source of truth for the Coeus
    /// [`apply`](Self::apply) and Coeus-native [`apply_native`](Self::apply_native)
    /// paths and both iterative paths.
    fn hole_fill_pass(&self, vals: &[f32], dims: [usize; 3]) -> (Vec<f32>, usize) {
        let inside = self.foreground.classify(vals);
        // The candidate rule is matched once per pass, not per voxel, so each
        // arm is a monomorphic `vote_pass`.
        match self.candidates.resolve(self.foreground) {
            HoleFillCandidates::NonForeground => {
                self.vote_pass(&inside, dims, |flat| !inside[flat])
            }
            // `resolve` never returns `ByPredicate`.
            HoleFillCandidates::BackgroundValue | HoleFillCandidates::ByPredicate => {
                let bg = self.background_value;
                self.vote_pass(&inside, dims, |flat| vals[flat] == bg)
            }
        }
    }

    /// One pass with a fixed candidate predicate `is_candidate` over the
    /// precomputed foreground mask `inside`. Returns the output and the number
    /// of candidates written as foreground.
    fn vote_pass<C>(&self, inside: &[bool], dims: [usize; 3], is_candidate: C) -> (Vec<f32>, usize)
    where
        C: Fn(usize) -> bool + Send + Sync,
    {
        let [nz, ny, nx] = dims;
        let [rz, ry, rx] = self.radius;
        let fg = self.foreground.output_value();
        let bg = self.background_value;
        let window = (2 * rz + 1) * (2 * ry + 1) * (2 * rx + 1);
        let threshold = (window - 1) / 2 + self.majority_threshold;

        let (rz, ry, rx) = (rz as isize, ry as isize, rx as isize);
        let (snz, sny, snx) = (nz as isize, ny as isize, nx as isize);
        let slab = ny * nx;
        // PERF-378-01: parallelise over flat voxel index — clamp-boundary window read
        // is read-only from vals; no inter-voxel write dependency; bit-identical to serial.
        let out = moirai::map_collect_index_with::<moirai::Adaptive, _, _>(inside.len(), |flat| {
            if !is_candidate(flat) {
                return fg;
            }
            let iz = flat / slab;
            let rem = flat - iz * slab;
            let iy = rem / nx;
            let ix = rem - iy * nx;

            let mut count = 0usize;
            for dz in -rz..=rz {
                let zz = (iz as isize + dz).clamp(0, snz - 1) as usize;
                for dy in -ry..=ry {
                    let yy = (iy as isize + dy).clamp(0, sny - 1) as usize;
                    let base = (zz * ny + yy) * nx;
                    for dx in -rx..=rx {
                        let xx = (ix as isize + dx).clamp(0, snx - 1) as usize;
                        if inside[base + xx] {
                            count += 1;
                        }
                    }
                }
            }
            if count >= threshold {
                fg
            } else {
                bg
            }
        });
        // ITK's `NumberOfPixelsChanged`: candidates written as foreground.
        // An integer sum, so the parallel fold equals the serial count.
        let filled = moirai::fold_reduce_with::<moirai::Adaptive, _, _, _, _>(
            out.len(),
            || 0usize,
            |n, flat| n + usize::from(out[flat] == fg && is_candidate(flat)),
            |a, b| a + b,
        );
        (out, filled)
    }

    /// The filter for every pass after the first: its predicate is
    /// [`Foreground::output_predicate`], so the next pass recognises the
    /// binary output of the previous one (identical for `Exactly`), and it
    /// keeps the first pass's resolved candidate rule, so an `Above` filter
    /// does not switch to the `Exactly` default after one pass.
    fn later_pass(&self) -> Self {
        Self {
            foreground: self.foreground.output_predicate(),
            candidates: self.candidates.resolve(self.foreground),
            ..*self
        }
    }

    /// Up to `max_iterations` passes on a flat host buffer, stopping after the
    /// first pass that fills no candidate, as ITK's
    /// `VotingBinaryIterativeHoleFillingImageFilter::GenerateData` does. Shared
    /// by [`apply_iterative`](Self::apply_iterative) and
    /// [`apply_iterative_native`](Self::apply_iterative_native).
    fn iterate_flat(
        &self,
        mut current: Vec<f32>,
        dims: [usize; 3],
        max_iterations: usize,
    ) -> Vec<f32> {
        let mut pass = *self;
        for _ in 0..max_iterations {
            let (next, filled) = pass.hole_fill_pass(&current, dims);
            current = next;
            if filled == 0 {
                break;
            }
            pass = self.later_pass();
        }
        current
    }

    /// Apply the hole-filling pass repeatedly, up to `max_iterations` times,
    /// stopping after a pass that fills no candidate (ITK
    /// `VotingBinaryIterativeHoleFillingImageFilter`). `max_iterations = 0`
    /// returns the input unchanged.
    pub fn apply_iterative<B: Backend>(
        &self,
        image: &Image<f32, B, 3>,
        max_iterations: usize,
    ) -> Image<f32, B, 3>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = extract_vec_infallible(image);
        rebuild(self.iterate_flat(vals, dims, max_iterations), dims, image)
    }

    /// Coeus-native sister of [`VotingBinaryHoleFillingImageFilter::apply_iterative`].
    ///
    /// Runs the same host iteration on a flat host buffer, so the result is
    /// bitwise-identical to the Coeus iterative path. No Coeus tensor is
    /// constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_iterative_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        max_iterations: usize,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = ritk_tensor_ops::native::extract_image_vec(image)?;
        let out = self.iterate_flat(vals, dims, max_iterations);
        ritk_tensor_ops::native::rebuild_image(out, dims, image, backend)
    }
}

#[cfg(test)]
#[path = "tests_voting_hole_filling.rs"]
mod tests_voting_hole_filling;

#[cfg(test)]
mod tests_native {
    use super::VotingBinaryHoleFillingImageFilter;
    use crate::native_support::{make_native_image, native_vals};
    use coeus_core::SequentialBackend;
    use ritk_image::test_support as ts;

    fn filter() -> VotingBinaryHoleFillingImageFilter {
        VotingBinaryHoleFillingImageFilter::new([1, 1, 1], 1, 1.0, 0.0)
    }

    /// Differential vs Coeus: both `apply` paths share `hole_fill_pass`, so the
    /// single-pass and iterative outputs must be bitwise-identical. Uses a binary
    /// volume with an interior pit (background voxel enclosed by foreground).
    #[test]
    fn matches_coeus() {
        let dims = [3, 3, 3];
        let mut vals = vec![1.0f32; 27];
        vals[13] = 0.0; // center pit
        vals[0] = 0.0; // corner background (should stay bg)

        let coeus_img = ts::make_image::<f32, coeus_core::SequentialBackend, 3>(vals.clone(), dims);
        let coeus_out = filter().apply(&coeus_img);
        let coeus_vals = coeus_out.data().to_vec().expect("test tensor is valid");

        let native_out = filter()
            .apply_native(&make_native_image(vals.clone(), dims), &SequentialBackend)
            .expect("native hole fill");
        assert_eq!(native_vals(&native_out), coeus_vals);

        // Iterative parity (2 passes).
        let coeus_it = filter().apply_iterative(&coeus_img, 2);
        let coeus_it_vals = coeus_it.data().to_vec().expect("test tensor is valid");
        let native_it = filter()
            .apply_iterative_native(&make_native_image(vals, dims), 2, &SequentialBackend)
            .expect("native iterative hole fill");
        assert_eq!(native_vals(&native_it), coeus_it_vals);
    }

    /// Oracle: an interior background pit fully enclosed by foreground is raised
    /// to foreground (26 fg neighbours ≥ threshold 14), and a pre-existing
    /// foreground voxel is never cleared (hole-filling only adds foreground).
    #[test]
    fn oracle_pit_is_raised() {
        let mut vals = vec![1.0f32; 27];
        vals[13] = 0.0; // center pit → should fill
        let out = filter()
            .apply_native(&make_native_image(vals, [3, 3, 3]), &SequentialBackend)
            .expect("native hole fill");
        let out = native_vals(&out);
        assert_eq!(out[13], 1.0, "enclosed pit must be filled");
        assert_eq!(out[1], 1.0, "existing foreground must survive");
    }

    /// Oracle: an all-background volume gains no foreground — every voxel has a
    /// zero foreground count, far below the majority threshold.
    #[test]
    fn oracle_empty_stays_empty() {
        let out = filter()
            .apply_native(
                &make_native_image(vec![0.0f32; 27], [3, 3, 3]),
                &SequentialBackend,
            )
            .expect("native hole fill");
        for &v in &native_vals(&out) {
            assert_eq!(v, 0.0, "all-background volume must stay background");
        }
    }
}
