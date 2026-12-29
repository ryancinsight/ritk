//! Quantitative PET samples, shared by registered and native measurements.
//! Display transforms can also pass raw CT or activity through. Only an
//! explicitly qualified PET transform may enter the SUVbw accumulator.

use super::{AlignedPlane, DisplayValueTransform, FusionError, LoadedVolume};
use crate::tools::interaction::{Annotation, AnnotationLocation, RoiIntensity};
use crate::ui::map_view_row_col_to_voxel;
use aequitas::systems::si::{quantities::MassDensity, units::GramPerCubicCentimeter};
use ritk_statistics::population::{IntensityPopulation, IntensityPopulation64, IntensitySummary64};

pub(crate) fn is_pet(volume: &LoadedVolume) -> bool {
    volume
        .modality
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("PT"))
}

pub(in crate::render) fn qualified_suv(volume: &LoadedVolume) -> Option<DisplayValueTransform> {
    if volume.channels != 1 || !is_pet(volume) {
        return None;
    }
    let transform = DisplayValueTransform::for_volume(volume);
    transform.is_suv().then_some(transform)
}

#[inline]
pub(in crate::render) fn finite_suv(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel: [usize; 3],
    value: f32,
) -> Option<f64> {
    transform
        .apply(volume, voxel, value)
        .filter(|v| v.is_finite())
}

#[inline]
pub(in crate::render) fn native_suv_sample(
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

/// One observation per selected primary pixel, including repeated visits
/// to a coarser secondary voxel. The mask uses the original drawn rectangle
/// or ellipse. Field-of-view misses, padding and absent source values count
/// as excluded. A plane mismatch invalidates the entire measurement.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SuvbwRegion {
    Unavailable,
    Measured {
        mean: MassDensity,
        maximum: MassDensity,
        count: usize,
        selected: usize,
    },
}

impl SuvbwRegion {
    pub(crate) fn measure(
        primary: &LoadedVolume,
        annotation: &Annotation,
        overlay: Option<&AlignedPlane<'_>>,
    ) -> Result<Self, FusionError> {
        let Some(summary) = Self::population(primary, annotation, overlay)? else {
            return Ok(Self::Unavailable);
        };
        if summary.count == 0
            || ![
                summary.mean,
                summary.standard_deviation,
                summary.min,
                summary.max,
            ]
            .into_iter()
            .all(f64::is_finite)
        {
            return Ok(Self::Unavailable);
        }
        // Use the same dimension and DICOM unit as
        // DicomValueUnit::StandardizedUptake(BodyWeight). One mL is one
        // cubic centimeter. Only the two final statistics cross the UI
        // boundary, so the population is accumulated in its source units.
        let mean = MassDensity::from_unit::<GramPerCubicCentimeter>(summary.mean);
        let maximum = MassDensity::from_unit::<GramPerCubicCentimeter>(summary.max);
        if !mean.into_base().is_finite() || !maximum.into_base().is_finite() {
            return Ok(Self::Unavailable);
        }
        Ok(Self::Measured {
            mean,
            maximum,
            count: summary.count,
            selected: summary.count + summary.excluded,
        })
    }

    /// Reduce in the calibrated source unit before conversion for display.
    pub(crate) fn population(
        primary: &LoadedVolume,
        annotation: &Annotation,
        overlay: Option<&AlignedPlane<'_>>,
    ) -> Result<Option<IntensitySummary64>, FusionError> {
        let source = overlay.map_or(primary, |plane| plane.source.volume);
        let Some(transform) = qualified_suv(source) else {
            return Ok(None);
        };
        let Some(location) = annotation.location() else {
            return Ok(None);
        };
        let axis = location.plane;
        let slice = location.slice;
        super::validate_selection(primary, "primary", axis, slice)?;
        // Choose one mapping per region. The generic reducer specializes the
        // direct case without carrying an optional transform into each visit.
        let size = primary.slice_dimensions(axis);
        match overlay {
            None => Self::reduce(annotation, size, source, transform, |row, col| {
                Ok(Some(map_view_row_col_to_voxel(axis, slice, row, col)))
            }),
            Some(plane) => Self::reduce(annotation, size, source, transform, |row, col| {
                plane.mapped_voxel(super::voxel_for_slice(axis, slice, row, col))
            }),
        }
    }

    fn reduce(
        annotation: &Annotation,
        size: (usize, usize),
        source: &LoadedVolume,
        transform: DisplayValueTransform,
        mut map: impl FnMut(usize, usize) -> Result<Option<[usize; 3]>, FusionError>,
    ) -> Result<Option<IntensitySummary64>, FusionError> {
        let mut population = IntensityPopulation64::default();
        let mut invalid = None;
        let mut missing_calibration = false;
        annotation.visit_roi_pixels(size, |row, col| {
            if invalid.is_some() {
                return;
            }
            match map(row, col) {
                Err(error) => invalid = Some(error),
                Ok(None) => population.push_if(f64::NAN, false),
                Ok(Some(point @ [z, y, x])) => {
                    let value = source.pixel_at(z, y, x);
                    if !value.is_finite() || source.is_padding_at(point) {
                        population.push_if(f64::NAN, false);
                    } else if let Some(suv) = finite_suv(transform, source, point, value) {
                        population.push(suv);
                    } else {
                        // A missing conversion for a real sample cannot silently
                        // change the denominator of an otherwise valid region.
                        missing_calibration = true;
                    }
                }
            }
        });
        if let Some(error) = invalid {
            return Err(error);
        }
        if missing_calibration {
            return Ok(None);
        }
        Ok(population.summary())
    }
}

/// Equal geometry permits reuse of the drawn mask and physical area across
/// PET gates. The modality samples remain specific to the active gate.
/// The original annotation retains its recorded statistics for persistence.
pub(crate) fn phase_intensity(
    volume: &LoadedVolume,
    location: AnnotationLocation,
    annotation: &Annotation,
) -> Option<RoiIntensity> {
    let area = match annotation {
        Annotation::RoiRect { area_mm2, .. } | Annotation::RoiEllipse { area_mm2, .. } => *area_mm2,
        _ => return None,
    };
    let mut population = IntensityPopulation::default();
    annotation.visit_roi_pixels(volume.slice_dimensions(location.plane), |row, col| {
        let voxel @ [z, y, x] = map_view_row_col_to_voxel(location.plane, location.slice, row, col);
        population.push_if(volume.pixel_at(z, y, x), !volume.is_padding_at(voxel));
    });
    Some(RoiIntensity::from_population(population, area))
}
