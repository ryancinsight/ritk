//! Read the candidate gate before committing any measurement or volume state.
use super::Reading;
use crate::tools::interaction::{Annotation, ImagePoint, RoiIntensity, RoiShape};
use crate::ui::{axis_slice_dimensions, image_point_to_voxel, map_view_row_col_to_voxel};
use ritk_io::EnhancedPetSelection;
use ritk_statistics::population::IntensityPopulation;

pub(super) fn stage(
    annotations: &[Annotation],
    selection: &EnhancedPetSelection,
    staged: &mut super::Readings,
) -> Option<()> {
    let phase = selection.volumes().get(selection.selected_index())?;
    let padding = selection.selected_padding();
    let unmasked = padding.is_empty();
    let shape @ [_, rows, cols] = phase.shape;
    // The caller checked scalar storage and the full product. Both visitors
    // clip to the requested plane, whose physical index is checked below.
    let offset = |[z, y, x]: [usize; 3]| (z * rows + y) * cols + x;
    let readings = &mut staged.pending;
    let points = &mut staged.points;
    readings.clear();
    points.clear();
    let (mut regions, mut samples) = (0, 0);
    for annotation in annotations {
        match annotation {
            Annotation::RoiRect { .. } | Annotation::RoiEllipse { .. } => regions += 1,
            Annotation::HuPoint { .. } => samples += 1,
            _ => {}
        }
    }
    readings.try_reserve_exact(regions).ok()?;
    points.try_reserve_exact(samples).ok()?;
    for (index, annotation) in annotations.iter().enumerate() {
        match *annotation {
            Annotation::RoiRect { area_mm2, .. } | Annotation::RoiEllipse { area_mm2, .. } => {
                let location = annotation.location()?;
                let axis = location.plane;
                if location.slice >= *shape.get(axis)? || !area_mm2.is_finite() || area_mm2 < 0. {
                    return None;
                }
                let (width, height) = axis_slice_dimensions(shape, axis)?;
                let region = RoiShape::retained(annotation)?;
                if !region.handles().into_iter().flatten().all(f32::is_finite) {
                    return None;
                }
                let mut values = IntensityPopulation::default();
                region.visit(width, height, [1.; 2], |row, col| {
                    let i = offset(map_view_row_col_to_voxel(axis, location.slice, row, col));
                    values.push_if(
                        phase.data[i],
                        unmasked || padding.is_padding(i) == Some(false),
                    );
                });
                if values.is_invalid() {
                    return None;
                }
                let stats = RoiIntensity::from_population(values, area_mm2);
                // A fully padded region is valid geometry with unavailable intensity.
                if stats.count != 0 || stats.excluded == 0 {
                    stats.finite("PET ROI").ok()?;
                }
                readings.push(Reading {
                    index,
                    location,
                    shape: region,
                    stats,
                });
            }
            Annotation::HuPoint { pos, .. } => {
                let location = annotation.location()?;
                if location.slice >= *shape.get(location.plane)?
                    || !pos.into_iter().all(f32::is_finite)
                {
                    return None;
                }
                let i = offset(image_point_to_voxel(
                    shape,
                    location.plane,
                    location.slice,
                    ImagePoint::new(pos[1], pos[0]),
                )?);
                let value = *phase.data.get(i)?;
                if padding.is_padding(i)? || !value.is_finite() {
                    return None;
                }
                points.push((index, value));
            }
            _ => {}
        }
    }
    Some(())
}
