//! Patient geometry for the index permutations used by LoadedVolume::extract_slice.
use aequitas::systems::si::{quantities::Length, units::Millimeter};

use ritk_io::SliceSource;

use super::{PatientStack, Vector3, COLLINEAR_TOLERANCE};
use crate::geometry::{length_mm, PixelSpacing};
use crate::loaded_volume::LoadedVolume;

impl PatientStack {
    /// A CT rectification translates each plane into a common pixel grid before
    /// depth interpolation. Its low edge can precede *every* pixel of slice 0.
    /// Use the decoded grid's first pixel, never the first source's IPP.
    fn rectified_center(&self, volume: &LoadedVolume, sources: &[SliceSource]) -> Option<Vector3> {
        let n = self.centers.len();
        if n < 2
            || !volume.matches_rectified_grid()
            || !matches!(sources.first(), Some(SliceSource::Rectified(0)))
            || !sources.iter().all(|source| match *source {
                SliceSource::Rectified(i) | SliceSource::Copied(i) => i < n,
                SliceSource::Interpolated { lower, upper } => {
                    upper < n && lower.checked_add(1) == Some(upper)
                }
                SliceSource::Acquired(_) => false,
            })
        {
            return None;
        }
        let grid = crate::geometry::affine::AffineTransform::from_parts(
            volume.origin,
            volume.direction,
            volume.spacing,
        )
        .ok()?;
        let [x, y] = self.half_extent;
        let center = Vector3::new(grid.voxel_to_patient([0., y - 0.5, x - 0.5]));
        // Rectification can move the origin only within the first plane.
        let offset = (center - self.centers[0]).dot(&self.normal);
        (offset.is_finite() && offset.abs() <= length_mm(COLLINEAR_TOLERANCE)).then_some(center)
    }

    /// In-plane shifts are admissible only after an explicit CT rectification.
    pub(super) fn apply_reconstruction(
        &mut self,
        sources: &[SliceSource],
        volume: &LoadedVolume,
    ) -> Option<()> {
        let pitch = volume.metadata.as_deref()?.spacing[0];
        let spacing = self.pixel_spacing[0];
        let pitch_mm = length_mm(pitch);
        if !(pitch_mm > 0.0 && pitch_mm.is_finite())
            || self.pixel_spacing.iter().any(|s| *s != spacing)
        {
            return None;
        }
        let rectified = sources
            .iter()
            .any(|s| matches!(s, SliceSource::Rectified(_)));
        let first = if rectified {
            self.rectified_center(volume, sources)?
        } else {
            let first = *self.centers.first()?;
            if self
                .centers
                .iter()
                .zip(&self.distances)
                .any(|(center, distance)| {
                    (*center - (first + self.normal * length_mm(*distance))).norm()
                        > length_mm(COLLINEAR_TOLERANCE)
                })
            {
                return None;
            }
            first
        };
        self.half_thickness = sources
            .iter()
            .map(|source| match *source {
                SliceSource::Acquired(i) | SliceSource::Rectified(i) => {
                    self.half_thickness.get(i).copied().flatten()
                }
                _ => None,
            })
            .collect();
        // With only in-plane correction, each displayed image retains its
        // measured normal coordinate. Interpolated grids use the output pitch.
        if rectified
            && sources
                .iter()
                .all(|s| matches!(s, SliceSource::Rectified(_)))
        {
            if sources.len() != self.distances.len()
                || sources
                    .iter()
                    .enumerate()
                    .any(|(i, s)| *s != SliceSource::Rectified(i))
            {
                return None;
            }
        } else {
            self.distances = (0..u32::try_from(sources.len()).ok()?)
                .map(|i| pitch * f64::from(i))
                .collect();
        }
        self.centers = self
            .distances
            .iter()
            .map(|distance| first + self.normal * length_mm(*distance))
            .collect();
        self.pixel_spacing.resize(sources.len(), spacing);
        Some(())
    }

    pub(crate) fn displayed_planes(volume: &LoadedVolume) -> [Option<Self>; 3] {
        let acquisition = Self::from_volume(volume);
        let reformats = acquisition
            .as_ref()
            .and_then(|stack| stack.reformats(volume));
        let [row, column] = reformats.unwrap_or([None, None]);
        [acquisition, row, column]
    }

    fn reformats(&self, volume: &LoadedVolume) -> Option<[Option<Self>; 2]> {
        // Use the reader's measured uniform-stack and pixel-spacing admission.
        // A single image or an irregular stack has no qualified affine depth axis.
        let spacing = volume.measurement_pixel_spacing()?;
        // Only a validated rectification removes the lateral component of
        // table travel. Keep the source measurement contract unchanged.
        let meta = volume.metadata.as_deref()?;
        let pitch = if meta
            .slice_sources
            .as_ref()
            .is_some_and(|s| matches!(s.first(), Some(SliceSource::Rectified(0))))
        {
            meta.spacing[0]
        } else {
            volume.measurement_slice_spacing()?
        };
        let dy = spacing.row;
        let dx = spacing.column;
        let [depth, rows, cols] = volume.shape;
        let extent = |n: usize| Some(f64::from(u32::try_from(n.checked_sub(1)?).ok()?));
        let first = self.centers[0];
        let last = *self.centers.last()?;
        let step = (last - first) / extent(depth)?;
        // Bound accumulated departure from the endpoint affine as well as local
        // step variation. Use the reader's relative spacing budget in millimetres.
        let limit =
            crate::loaded_volume::READER_NONUNIFORM_SPACING_THRESHOLD * pitch.min(dx).min(dy);
        for (index, center) in self.centers.iter().enumerate() {
            let residual = *center - (first + step * f64::from(u32::try_from(index).ok()?));
            if Length::from_unit::<Millimeter>(residual.norm()) > limit {
                return None;
            }
        }
        let u = self.column * length_mm(dx);
        let v = self.row * length_mm(dy);
        let origin = first - u * (extent(cols)? / 2.) - v * (extent(rows)? / 2.);
        // Every rendered pixel (x,y) in slice i has patient position
        // origin + horizontal*x + step*y + fixed*i. The centers use pixel
        // indices, whereas clipping uses the surrounding half-pixel boundaries.
        let plane = |horizontal: Vector3, fixed: Vector3, width, count| {
            let mut normal = horizontal.cross(&step).normalized()?;
            if normal.dot(&fixed) < 0. {
                normal = -normal;
            }
            let separation_mm = normal.dot(&fixed);
            if !separation_mm.is_finite() || separation_mm <= 0. {
                return None;
            }
            let separation = Length::from_unit::<Millimeter>(separation_mm);
            let center = origin + horizontal * (extent(width)? / 2.) + step * (extent(depth)? / 2.);
            let distances: Vec<_> = (0..u32::try_from(count).ok()?)
                .map(|i| separation * f64::from(i))
                .collect();
            let centers = (0..u32::try_from(count).ok()?)
                .map(|i| center + fixed * f64::from(i))
                .collect();
            Some(Self {
                study: self.study.clone(),
                frame: self.frame.clone(),
                normal,
                column: horizontal.normalized()?,
                row: step.normalized()?,
                half_extent: [(extent(width)? + 1.) / 2., (extent(depth)? + 1.) / 2.],
                half_thickness: vec![None; count],
                pixel_spacing: vec![
                    PixelSpacing {
                        row: Length::from_unit::<Millimeter>(step.norm()),
                        column: Length::from_unit::<Millimeter>(horizontal.norm()),
                    };
                    count
                ],
                origins: None,
                centers,
                distances,
                anchor: None,
            })
        };
        Some([plane(u, v, cols, rows), plane(v, u, rows, cols)])
    }
}
