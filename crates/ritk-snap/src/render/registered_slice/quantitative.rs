//! Source-qualified quantitative PET point sampling on the registered grid.

use super::{PreparedImage, RegisteredImage, RegisteredViewer};
use crate::render::fusion::DisplayValueTransform;
use crate::render::reslice::sampling::nearest_voxel;
use crate::render::ResliceError;
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};
use ritk_statistics::population::{IntensityPopulation64, IntensitySummary64};

impl PreparedImage {
    #[inline]
    pub(super) fn nearest_source_voxel(
        &self,
        volume: &LoadedVolume,
        reference: [f64; 3],
    ) -> Result<Option<[usize; 3]>> {
        let coordinate = self
            .affine
            .patient_to_voxel(self.pull.map_point(reference)?);
        ensure!(
            coordinate.iter().all(|value| value.is_finite()),
            "non-finite registered voxel"
        );
        match nearest_voxel(coordinate, volume.shape) {
            Ok(voxel) => Ok(Some(voxel)),
            Err(ResliceError::OutOfVolume { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

#[inline]
pub(super) fn finite_suv(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel: [usize; 3],
    value: f32,
) -> Option<f64> {
    transform
        .apply(volume, voxel, value)
        .filter(|v| v.is_finite())
}

impl RegisteredViewer {
    /// Sample body-weight-normalized SUV at an integer primary-grid voxel
    /// `[depth, row, column]` using the same nearest secondary source voxel
    /// and calibration as registered rendering. Values are independent of
    /// window, colormap, overlay opacity and label visibility.
    ///
    /// Returns `None` for non-SUV acquisitions, points outside the secondary
    /// field of view, padding or unavailable/nonfinite quantitative samples.
    /// Unknown acquisitions and out-of-bounds reference voxels are errors.
    /// This is a point sample, not a native PET-grid ROI statistic.
    pub fn sample_suvbw(
        &self,
        image: RegisteredImage,
        reference_voxel: [usize; 3],
    ) -> Result<Option<f64>> {
        let index = self.image_index(image)?;
        ensure!(
            reference_voxel
                .into_iter()
                .zip(self.workspace.primary().shape)
                .all(|(voxel, extent)| voxel < extent),
            "voxel outside reference grid"
        );
        let prepared = &self.images[index];
        let Some(transform) = prepared.suv else {
            return Ok(None);
        };
        let volume = self.volume(index).context("unknown registered image")?;
        let reference = self.images[0]
            .affine
            .voxel_to_patient(reference_voxel.map(|v| v as f64));
        let Some(voxel) = prepared.nearest_source_voxel(volume, reference)? else {
            return Ok(None);
        };
        Ok(native_suv_sample(transform, volume, voxel))
    }

    /// Iterate a nonempty, half-open box of native PET source voxels in
    /// depth/row/column order. Each source voxel is visited exactly once,
    /// without resampling onto the reference lattice or copying voxel storage.
    ///
    /// The bounds are native source indices, not primary-grid coordinates.
    /// Consumers must map physical ROIs to source indices before using this
    /// method. Padding and unavailable/nonfinite values are yielded as
    /// `None` so coverage can be counted separately from uptake statistics.
    /// Unknown or non-SUV acquisitions and invalid bounds are errors.
    pub fn native_suvbw_box(
        &self,
        image: RegisteredImage,
        start: [usize; 3],
        end: [usize; 3],
    ) -> Result<impl Iterator<Item = ([usize; 3], Option<f64>)> + '_> {
        let index = self.image_index(image)?;
        let transform = self.images[index]
            .suv
            .context("image has no qualified SUVbw")?;
        let volume = self.volume(index).context("unknown registered image")?;
        ensure!(
            start
                .into_iter()
                .zip(end)
                .zip(volume.shape)
                .all(|((lo, hi), extent)| lo < hi && hi <= extent),
            "invalid native SUVbw box"
        );
        Ok((start[0]..end[0])
            .flat_map(move |z| {
                (start[1]..end[1]).flat_map(move |y| (start[2]..end[2]).map(move |x| [z, y, x]))
            })
            .map(move |voxel| (voxel, native_suv_sample(transform, volume, voxel))))
    }

    /// Summarize source PET voxel centers inside a half-open, axis-aligned
    /// box in the primary physical LPS/mm frame. Each native source voxel
    /// contributes at most once; no intensity interpolation, resampling,
    /// temporary ROI or volume copy is used.
    ///
    /// Returns `None` if no source center intersects the box. If centers
    /// intersect but all are padding or unavailable, the summary reports
    /// zero admitted samples and the corresponding excluded count.
    /// Exact axis-separable geometries can bound traversal by binary search.
    /// Oblique or numerically ambiguous mappings use the full source scan.
    pub fn reference_suvbw_box_summary(
        &self,
        image: RegisteredImage,
        min_mm: [f64; 3],
        max_mm: [f64; 3],
    ) -> Result<Option<IntensitySummary64>> {
        self.reference_suvbw_box_summary_impl(image, min_mm, max_mm, true)
    }

    fn reference_suvbw_box_summary_impl(
        &self,
        image: RegisteredImage,
        min_mm: [f64; 3],
        max_mm: [f64; 3],
        prune: bool,
    ) -> Result<Option<IntensitySummary64>> {
        ensure!(
            min_mm
                .into_iter()
                .zip(max_mm)
                .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi),
            "invalid reference LPS SUVbw box"
        );
        let index = self.image_index(image)?;
        let prepared = &self.images[index];
        let transform = prepared.suv.context("image has no qualified SUVbw")?;
        let volume = self.volume(index).context("unknown registered image")?;
        let graph = self
            .workspace
            .snapshot()
            .registered_workspace
            .as_ref()
            .context("missing registered workspace")?;
        let source = if index == 0 {
            &graph.primary
        } else {
            &graph.secondary[index - 1]
        };
        let forward = graph.prepare_frame_to_reference(&source.frame)?;
        let map = |voxel: [usize; 3]| {
            forward.map_point(prepared.affine.voxel_to_patient(voxel.map(|v| v as f64)))
        };
        // Every step must be structurally axis-separable, not approximately
        // diagonal. Checking even unrelated graph edges is conservative.
        // The forward provider remains the authority for all comparisons.
        let bounds = if prune
            && axis_separable(volume.direction)
            && graph.transforms.iter().all(|edge| {
                let m = edge.matrix;
                axis_separable([
                    m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10],
                ])
            })
        {
            separable_bounds(volume.shape, min_mm, max_mm, map)
        } else {
            None
        };
        let (start, end) = bounds.unwrap_or(([0; 3], volume.shape));
        let mut population = IntensityPopulation64::default();
        for z in start[0]..end[0] {
            for y in start[1]..end[1] {
                for x in start[2]..end[2] {
                    let voxel = [z, y, x];
                    let point = map(voxel)?;
                    if point
                        .into_iter()
                        .zip(min_mm.into_iter().zip(max_mm))
                        .all(|(v, (lo, hi))| lo <= v && v < hi)
                    {
                        let sample = native_suv_sample(transform, volume, voxel);
                        population.push_if(sample.unwrap_or_default(), sample.is_some());
                    }
                }
            }
        }
        Ok(population.summary())
    }

    /// Summarize a nonempty native PET box using each admitted source voxel
    /// exactly once. All quantities retain calibrated f64 precision.
    ///
    /// Population SD (not sample SD) is reported. For an entirely excluded
    /// box, count is zero, excluded is the box size, and statistics are NaN.
    /// Bounds are source indices; no physical ROI mapping is implied.
    pub fn native_suvbw_box_summary(
        &self,
        image: RegisteredImage,
        start: [usize; 3],
        end: [usize; 3],
    ) -> Result<IntensitySummary64> {
        let mut population = IntensityPopulation64::default();
        for (_, sample) in self.native_suvbw_box(image, start, end)? {
            population.push_if(sample.unwrap_or_default(), sample.is_some());
        }
        population.summary().context("native SUVbw box is empty")
    }
}

#[inline]
fn native_suv_sample(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel @ [z, y, x]: [usize; 3],
) -> Option<f64> {
    let value = volume.pixel_at(z, y, x);
    if !value.is_finite() || volume.is_padding_at(voxel) {
        return None;
    }
    finite_suv(transform, volume, voxel, value)
}

// Exact zero structure is required: approximate rotations must not prune.
fn axis_separable(matrix: [f64; 9]) -> bool {
    (0..3).all(|axis| {
        (0..3)
            .filter(|&column| matrix[3 * axis + column] != 0.0)
            .count()
            == 1
            && (0..3)
                .filter(|&row| matrix[3 * row + axis] != 0.0)
                .count()
                == 1
    })
}

// The caller has established that each physical output depends on just one
// source index, through a chain of finite scalar multiplies and additions.
// Such a chain is monotone even with rounding plateaus. Use the *same*
// forward evaluation as the final membership test, avoiding inverse-affine
// rounding errors at half-open ROI boundaries. Any ambiguous endpoint or
// nonfinite mapping falls back to the full scan.
fn separable_bounds(
    shape: [usize; 3],
    min: [f64; 3],
    max: [f64; 3],
    mut map: impl FnMut([usize; 3]) -> Result<[f64; 3]>,
) -> Option<([usize; 3], [usize; 3])> {
    let origin = map([0; 3]).ok()?;
    let mut assigned = [false; 3];
    let mut start = [0; 3];
    let mut end = shape;
    for axis in 0..3 {
        if shape[axis] < 2 {
            return None;
        }
        let mut voxel = [0; 3];
        voxel[axis] = shape[axis] - 1;
        let last = map(voxel).ok()?;
        let mut changed = (0..3).filter(|&i| last[i] != origin[i]);
        let physical = changed.next()?;
        if changed.next().is_some() || assigned[physical] {
            return None;
        }
        assigned[physical] = true;
        let increasing = last[physical] > origin[physical];
        let mut coordinate = |index| {
            let mut voxel = [0; 3];
            voxel[axis] = index;
            map(voxel).ok().map(|point| point[physical])
        };
        start[axis] = first_true(shape[axis], |index| {
            let value = coordinate(index)?;
            Some(if increasing {
                value >= min[physical]
            } else {
                value < max[physical]
            })
        })?;
        end[axis] = first_true(shape[axis], |index| {
            let value = coordinate(index)?;
            Some(if increasing {
                value >= max[physical]
            } else {
                value < min[physical]
            })
        })?;
    }
    Some((start, end))
}

fn first_true(mut hi: usize, mut predicate: impl FnMut(usize) -> Option<bool>) -> Option<usize> {
    let mut lo = 0;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if predicate(mid)? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_separable_bounds_preserve_half_open_and_rounded_membership() -> Result<()> {
        let shape = [7, 9, 11];
        let map = |[z, y, x]: [usize; 3]| {
            Ok([100. - y as f64 * 0.25, x as f64 * 0.5, 1e16 + z as f64])
        };
        let min = [98.5, 1.5, 1e16 + 2.];
        let max = [99.5, 3.5, 1e16 + 4.];
        let (start, end) = separable_bounds(shape, min, max, map).context("separable")?;
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    let voxel = [z, y, x];
                    let actual = (0..3).all(|i| start[i] <= voxel[i] && voxel[i] < end[i]);
                    let point = map(voxel)?;
                    let expected = (0..3).all(|i| min[i] <= point[i] && point[i] < max[i]);
                    assert_eq!(actual, expected, "{voxel:?}");
                }
            }
        }
        assert!(axis_separable([0., -1., 0., 1., 0., 0., 0., 0., 1.]));
        assert!(!axis_separable([1., 1e-20, 0., 0., 1., 0., 0., 0., 1.]));
        assert!(separable_bounds([1, 9, 11], min, max, map).is_none());
        assert!(separable_bounds(shape, min, max, |_| Ok([0.; 3])).is_none());
        assert!(separable_bounds(shape, min, max, |_| anyhow::bail!("mapping error")).is_none());
        Ok(())
    }

    #[test]
    fn registered_pet_pruned_roi_matches_full_source_scan() -> Result<()> {
        use crate::session::save_to_file;
        let root = tempfile::tempdir()?;
        let path = root.path().join("workspace.json");
        let mut snapshot = crate::session::workspace::tests::pet::classic_pet(&path)?;
        let image = RegisteredImage::Secondary(0);
        for matrix in [
            [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.],
            [0., -1., 0., 100., 1., 0., 0., -5., 0., 0., 1., 7., 0., 0., 0., 1.],
            {
                let (sin, cos) = 0.3_f64.sin_cos();
                [
                    cos, -sin, 0., 0., sin, cos, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                ]
            },
        ] {
            snapshot
                .registered_workspace
                .as_mut()
                .context("graph")?
                .transforms[0]
                .matrix = matrix;
            save_to_file(&snapshot, &path)?;
            let viewer = RegisteredViewer::open(&path)?;
            for (min, max) in [
                ([10.5, 20., 32.], [11.5, 24., 34.]),
                ([76.5, 5.5, 39.], [80.5, 6.5, 41.]),
                ([10., 20., 30.], [10.5, 21., 31.]),
                ([-100.; 3], [200.; 3]),
                ([1000.; 3], [1001.; 3]),
            ] {
                let expected = viewer.reference_suvbw_box_summary_impl(image, min, max, false)?;
                let actual = viewer.reference_suvbw_box_summary(image, min, max)?;
                match (actual, expected) {
                    (Some(a), Some(b)) => {
                        assert_eq!((a.count, a.excluded), (b.count, b.excluded));
                        assert_eq!(a.min.to_bits(), b.min.to_bits());
                        assert_eq!(a.max.to_bits(), b.max.to_bits());
                        assert_eq!(a.mean.to_bits(), b.mean.to_bits());
                        assert_eq!(
                            a.standard_deviation.to_bits(),
                            b.standard_deviation.to_bits()
                        );
                    }
                    (None, None) => {}
                    _ => anyhow::bail!("ROI coverage differs from full scan"),
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "explicit same-runner PET ROI traversal comparison"]
    fn registered_pet_roi_release_comparison() -> Result<()> {
        use crate::session::save_to_file;
        use crate::session::workspace::tests::{fixture_with_shapes, pet::classic_pet};
        use std::{fmt::Write as _, hint::black_box, time::Instant};

        let pet_root = tempfile::tempdir()?;
        let pet_path = pet_root.path().join("workspace.json");
        save_to_file(&classic_pet(&pet_path)?, &pet_path)?;
        let pet = RegisteredViewer::open(&pet_path)?;
        let suv = pet.images[1].suv.context("qualified classic PET")?;
        let root = tempfile::tempdir()?;
        let path = root.path().join("workspace.json");
        save_to_file(
            &fixture_with_shapes(&path, [3, 8, 8], [64, 256, 256], [42., 86.5, 25.])?,
            &path,
        )?;
        let mut viewer = RegisteredViewer::open(&path)?;
        // Use the admitted classic stored-SUV transform on the large synthetic
        // scalar fixture; actual Part 10 source admission is tested separately.
        viewer.images[1].suv = Some(suv);
        let image = RegisteredImage::Secondary(0);
        let mut report = String::new();
        for (name, min, max) in [
            ("small", [-30.5, 62., 40.], [-10.5, 102., 50.]),
            ("large", [-1000., -1000., -1000.], [1000., 2000., 1000.]),
        ] {
            let expected = viewer
                .reference_suvbw_box_summary_impl(image, min, max, false)?
                .context("nonempty baseline")?;
            let mut full = [0; 7];
            let mut bounded = [0; 7];
            for i in 0..7 {
                for prune in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    let actual = black_box(
                        viewer
                            .reference_suvbw_box_summary_impl(image, min, max, prune)?
                            .context("nonempty ROI")?,
                    );
                    let elapsed = start.elapsed().as_nanos();
                    if prune {
                        bounded[i] = elapsed;
                    } else {
                        full[i] = elapsed;
                    }
                    assert_eq!(
                        (actual.count, actual.excluded),
                        (expected.count, expected.excluded)
                    );
                    assert_eq!(actual.mean.to_bits(), expected.mean.to_bits());
                    assert_eq!(actual.min.to_bits(), expected.min.to_bits());
                    assert_eq!(actual.max.to_bits(), expected.max.to_bits());
                    assert_eq!(
                        actual.standard_deviation.to_bits(),
                        expected.standard_deviation.to_bits()
                    );
                }
            }
            full.sort_unstable();
            bounded.sort_unstable();
            writeln!(
                report,
                "PET_ROI {name} full_ns={} bounded_ns={} count={} excluded={}",
                full[3], bounded[3], expected.count, expected.excluded
            )?;
        }
        std::fs::write(std::env::var("RITK_PET_ROI_COMPARISON")?, report)?;
        Ok(())
    }
}
