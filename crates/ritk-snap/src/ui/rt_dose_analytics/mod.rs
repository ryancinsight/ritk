//! RT Dose analytics and DVH rendering helpers.
//!
//! Computes ROI-linked dose statistics by rasterizing RT-STRUCT closed planar
//! contours onto the loaded volume grid and sampling the projected RT-DOSE map.

use crate::ui::rtdose_overlay::project_dose;
use aequitas::systems::si::quantities::{AbsorbedDose, Dimensionless, Length};
use aequitas_helios::systems::si::quantities::AbsorbedDose as HeliosAbsorbedDose;
use helios_analysis::Dvh;
use ritk_io::{RtDoseGrid, RtStructureSet};

#[derive(Debug, Clone, PartialEq)]
pub struct DvhPoint {
    pub dose: AbsorbedDose,
    pub volume_fraction_ge: Dimensionless,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoiDoseAnalytics {
    pub roi_number: u32,
    pub roi_name: String,
    pub voxel_count: usize,
    /// Non-padding ROI voxels with no valid projected dose.
    pub missing_voxels: usize,
    pub min_dose: AbsorbedDose,
    pub mean_dose: AbsorbedDose,
    pub max_dose: AbsorbedDose,
    pub d95: AbsorbedDose,
    pub curve: Vec<DvhPoint>,
}

/// Physical geometry of the loaded volume, grouped to reduce argument count.
#[derive(Debug, Clone, Copy)]
pub struct VolumeGeometry {
    pub shape: [usize; 3],
    pub origin: [Length; 3],
    pub direction: [f64; 9],
    pub spacing: [Length; 3],
}

/// Physical-dose metrics on equal-volume, non-padding reference voxels.
/// Callers must establish a common patient frame before projection. When
/// `missing_voxels` is positive, metrics describe only the covered subset.
/// Returns None for signed error maps, effective or unknown dose types,
/// unusable geometry, or a region with no eligible samples.
pub fn compute_roi_dose_analytics(
    rt_struct: &RtStructureSet,
    rt_dose: &RtDoseGrid,
    roi_number: u32,
    vol: VolumeGeometry,
    bins: usize,
    padding: &ritk_io::StoredPaddingMask,
) -> Option<RoiDoseAnalytics> {
    let roi = rt_struct.rois.iter().find(|r| r.roi_number == roi_number)?;
    if bins == 0 || !matches!(rt_dose.dose_type, ritk_io::RtDoseType::Physical) {
        return None;
    }
    let [_, rows, cols] = vol.shape;
    let planes = roi.rasterized_planes(vol.shape, vol.origin, vol.direction, vol.spacing)?;
    let mut dose_samples = Vec::new();
    let mut missing_voxels = 0;
    for (z_idx, mask) in planes {
        let dose_map = project_dose(rt_dose, 0, z_idx, vol, AbsorbedDose::from_base)?;
        for (idx, selected) in mask.into_iter().enumerate() {
            if !selected {
                continue;
            }
            let volume_index = z_idx
                .checked_mul(rows)
                .and_then(|plane| plane.checked_mul(cols))
                .and_then(|plane| plane.checked_add(idx));
            if volume_index.is_some_and(|index| padding.is_padding(index) == Some(true)) {
                continue;
            }
            let dose = dose_map[idx];
            if valid_physical_dose(dose) {
                dose_samples.push(HeliosAbsorbedDose::from_base(*dose.as_base()));
            } else {
                missing_voxels += 1;
            }
        }
    }

    let dvh = Dvh::from_samples(dose_samples)?;
    let curve = exact_dvh_curve(&dvh, bins);
    Some(RoiDoseAnalytics {
        roi_number,
        roi_name: roi.roi_name.clone(),
        voxel_count: dvh.count(),
        missing_voxels,
        min_dose: AbsorbedDose::from_base(*dvh.min().as_base()),
        mean_dose: AbsorbedDose::from_base(*dvh.mean().as_base()),
        max_dose: AbsorbedDose::from_base(*dvh.max().as_base()),
        d95: AbsorbedDose::from_base(*dvh.d95().as_base()),
        curve,
    })
}

// Invalid projected physical doses are missing coverage, not zero Gy.
fn valid_physical_dose(dose: AbsorbedDose) -> bool {
    dose.as_base().is_finite() && *dose.as_base() >= 0.0
}

// Helios owns exact inclusive dose-tail queries; bins set only the display
// sampling resolution, never the statistical quantization.
fn exact_dvh_curve(dvh: &Dvh<f64>, bins: usize) -> Vec<DvhPoint> {
    (0..=bins)
        .map(|i| {
            let dose = dvh.max() * (i as f64 / bins as f64);
            DvhPoint {
                dose: AbsorbedDose::from_base(*dose.as_base()),
                volume_fraction_ge: Dimensionless::from_base(
                    *dvh.volume_fraction_at_dose(dose).as_base(),
                ),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
