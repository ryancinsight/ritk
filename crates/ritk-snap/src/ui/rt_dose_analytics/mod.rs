//! RT Dose analytics and DVH rendering helpers.
//!
//! Computes ROI-linked dose statistics by rasterizing RT-STRUCT closed planar
//! contours onto the loaded volume grid and sampling the projected RT-DOSE map.

use std::collections::BTreeMap;

#[cfg(feature = "eframe-shell")]
use egui::{Color32, Pos2, Rect, Stroke, Ui, Vec2};
use ritk_io::{ContourGeometricType, RtDoseGrid, RtStructureSet};

use crate::ui::rtdose_overlay::extract_dose_slice_for_volume;

#[derive(Debug, Clone)]
struct RasterPolygon {
    vertices_rc: Vec<[f32; 2]>,
    row_min: usize,
    row_max: usize,
    col_min: usize,
    col_max: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DvhPoint {
    pub dose_gy: f32,
    pub volume_fraction_ge: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoiDoseAnalytics {
    pub roi_number: u32,
    pub roi_name: String,
    pub voxel_count: usize,
    pub min_dose_gy: f32,
    pub mean_dose_gy: f32,
    pub max_dose_gy: f32,
    pub d95_gy: f32,
    pub curve: Vec<DvhPoint>,
}

/// Physical geometry of the loaded volume, grouped to reduce argument count.
#[derive(Debug, Clone, Copy)]
pub struct VolumeGeometry {
    pub shape: [usize; 3],
    pub origin: [f64; 3],
    pub direction: [f64; 9],
    pub spacing: [f64; 3],
}

pub fn compute_roi_dose_analytics(
    rt_struct: &RtStructureSet,
    rt_dose: &RtDoseGrid,
    roi_number: u32,
    vol: VolumeGeometry,
    bins: usize,
    padding: &ritk_io::StoredPaddingMask,
) -> Option<RoiDoseAnalytics> {
    let vol_shape = vol.shape;
    let vol_origin = vol.origin;
    let vol_direction = vol.direction;
    let vol_spacing = vol.spacing;
    let roi = rt_struct.rois.iter().find(|r| r.roi_number == roi_number)?;
    let inv_phys_to_voxel = inverse_phys_to_voxel(vol_direction, vol_spacing)?;

    let [depth, rows, cols] = vol_shape;
    if depth == 0 || rows == 0 || cols == 0 || bins == 0 {
        return None;
    }

    let mut polygons_by_slice: BTreeMap<usize, Vec<RasterPolygon>> = BTreeMap::new();
    for contour in &roi.contours {
        if contour.geometric_type != ContourGeometricType::ClosedPlanar || contour.points.len() < 3
        {
            continue;
        }

        let voxels: Vec<[f64; 3]> = contour
            .points
            .iter()
            .map(|p| patient_to_voxel(*p, vol_origin, inv_phys_to_voxel))
            .collect();

        if voxels.is_empty() {
            continue;
        }

        let z_mean = voxels.iter().map(|v| v[0]).sum::<f64>() / voxels.len() as f64;
        let z_dev = voxels
            .iter()
            .map(|v| (v[0] - z_mean).abs())
            .fold(0.0_f64, f64::max);
        if z_dev > 0.75 {
            continue;
        }

        let z_idx_i64 = z_mean.round() as i64;
        if z_idx_i64 < 0 || z_idx_i64 >= depth as i64 {
            continue;
        }
        let z_idx = z_idx_i64 as usize;

        let vertices_rc: Vec<[f32; 2]> = voxels
            .into_iter()
            .map(|v| [v[1] as f32, v[2] as f32])
            .collect();
        if let Some(polygon) = build_raster_polygon(vertices_rc, rows, cols) {
            polygons_by_slice.entry(z_idx).or_default().push(polygon);
        }
    }

    if polygons_by_slice.is_empty() {
        return None;
    }

    let mut dose_samples: Vec<f32> = Vec::new();
    for (z_idx, polygons) in polygons_by_slice {
        let dose_map = extract_dose_slice_for_volume(
            rt_dose,
            0,
            z_idx,
            vol_shape,
            vol_origin,
            vol_direction,
            vol_spacing,
        )?;

        let mut mask = vec![0u8; rows * cols];
        let mut selected_indices: Vec<usize> = Vec::new();
        for polygon in &polygons {
            // Contour vertices come from `patient_to_voxel`, i.e. continuous
            // voxel indices whose voxel centres are the integers, so
            // membership is tested at (r, c) (#1225).
            for r in polygon.row_min..=polygon.row_max {
                let row = r as f32;
                for c in polygon.col_min..=polygon.col_max {
                    let col = c as f32;
                    if !point_in_polygon(row, col, &polygon.vertices_rc) {
                        continue;
                    }
                    let idx = r * cols + c;
                    if mask[idx] == 0 {
                        mask[idx] = 1;
                        selected_indices.push(idx);
                    }
                }
            }
        }

        for idx in selected_indices {
            let volume_index = z_idx
                .checked_mul(rows)
                .and_then(|plane| plane.checked_mul(cols))
                .and_then(|plane| plane.checked_add(idx));
            if volume_index.is_some_and(|index| padding.is_padding(index) == Some(true)) {
                continue;
            }
            let dose = dose_map[idx];
            if dose.is_finite() && dose >= 0.0 {
                dose_samples.push(dose);
            }
        }
    }

    if dose_samples.is_empty() {
        return None;
    }

    let n = dose_samples.len();
    let DoseSummary {
        min_dose,
        mean_dose,
        max_dose,
        d95,
    } = summarize_dose_samples(&mut dose_samples)?;

    let curve = build_dvh_curve_histogram(&dose_samples, max_dose, bins);

    Some(RoiDoseAnalytics {
        roi_number,
        roi_name: roi.roi_name.clone(),
        voxel_count: n,
        min_dose_gy: min_dose,
        mean_dose_gy: mean_dose,
        max_dose_gy: max_dose,
        d95_gy: d95,
        curve,
    })
}

/// Extrema, mean and D95 of the admitted ROI dose samples.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DoseSummary {
    min_dose: f32,
    mean_dose: f32,
    max_dose: f32,
    d95: f32,
}

/// Summarise ROI dose samples through the shared f64 population moments
/// (`ritk_statistics::population::IntensityPopulation`, the same SSOT as the
/// ROI intensity statistics, #1304), so the mean is independent of ROI size.
/// D95 is the sample at rank `floor((n - 1) / 20)` in ascending order,
/// computed in integer arithmetic. Reorders `samples` in place.
fn summarize_dose_samples(samples: &mut [f32]) -> Option<DoseSummary> {
    let mut population = ritk_statistics::population::IntensityPopulation::default();
    for &dose in samples.iter() {
        population.push(dose);
    }
    let summary = population.summary()?;
    let mean_dose = <f32 as eunomia::FloatElement>::from_f64(summary.mean);
    if !summary.min.is_finite() || !summary.max.is_finite() || !mean_dose.is_finite() {
        return None;
    }
    let d95_rank = (samples.len() - 1) / 20;
    let d95 = select_nth_smallest(samples, d95_rank)?;
    Some(DoseSummary {
        min_dose: summary.min,
        mean_dose,
        max_dose: summary.max,
        d95,
    })
}

fn build_raster_polygon(
    vertices_rc: Vec<[f32; 2]>,
    rows: usize,
    cols: usize,
) -> Option<RasterPolygon> {
    if vertices_rc.len() < 3 {
        return None;
    }
    let mut row_min_f = f32::INFINITY;
    let mut row_max_f = f32::NEG_INFINITY;
    let mut col_min_f = f32::INFINITY;
    let mut col_max_f = f32::NEG_INFINITY;
    for vertex in &vertices_rc {
        row_min_f = row_min_f.min(vertex[0]);
        row_max_f = row_max_f.max(vertex[0]);
        col_min_f = col_min_f.min(vertex[1]);
        col_max_f = col_max_f.max(vertex[1]);
    }
    if !row_min_f.is_finite()
        || !row_max_f.is_finite()
        || !col_min_f.is_finite()
        || !col_max_f.is_finite()
    {
        return None;
    }

    let row_min = row_min_f.floor().max(0.0) as usize;
    let row_max = row_max_f.ceil().max(0.0) as usize;
    let col_min = col_min_f.floor().max(0.0) as usize;
    let col_max = col_max_f.ceil().max(0.0) as usize;

    if row_min >= rows || col_min >= cols {
        return None;
    }

    Some(RasterPolygon {
        vertices_rc,
        row_min,
        row_max: row_max.min(rows.saturating_sub(1)),
        col_min,
        col_max: col_max.min(cols.saturating_sub(1)),
    })
}

fn select_nth_smallest(values: &mut [f32], rank: usize) -> Option<f32> {
    if values.is_empty() || rank >= values.len() {
        return None;
    }
    let (_, value, _) = values.select_nth_unstable_by(rank, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(*value)
}

fn build_dvh_curve_histogram(dose_samples: &[f32], max_dose: f32, bins: usize) -> Vec<DvhPoint> {
    if dose_samples.is_empty() || bins == 0 {
        return Vec::new();
    }

    let n = dose_samples.len();
    let max_dose_safe = max_dose.max(1e-6);
    let mut hist = vec![0usize; bins + 1];
    for &dose in dose_samples {
        let mut idx = ((dose / max_dose_safe) * bins as f32).floor() as usize;
        if idx > bins {
            idx = bins;
        }
        hist[idx] += 1;
    }

    let mut ge_counts = vec![0usize; bins + 1];
    let mut running = 0usize;
    for i in (0..=bins).rev() {
        running += hist[i];
        ge_counts[i] = running;
    }

    let mut curve: Vec<DvhPoint> = Vec::with_capacity(bins + 1);
    for (i, &count) in ge_counts.iter().enumerate().take(bins + 1) {
        let t = i as f32 / bins as f32;
        curve.push(DvhPoint {
            dose_gy: max_dose_safe * t,
            volume_fraction_ge: count as f32 / n as f32,
        });
    }
    curve
}

#[cfg(feature = "eframe-shell")]
pub fn draw_dvh_curve(ui: &mut Ui, points: &[DvhPoint]) {
    let desired = Vec2::new(260.0, 120.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_stroke(rect, 0.0, Stroke::new(1.0_f32, Color32::GRAY));
    if points.len() < 2 {
        return;
    }

    let max_dose = points
        .iter()
        .map(|p| p.dose_gy)
        .fold(0.0_f32, f32::max)
        .max(1e-6);

    let to_screen = |dose: f32, frac: f32, area: Rect| -> Pos2 {
        let x = area.left() + (dose / max_dose).clamp(0.0, 1.0) * area.width();
        let y = area.bottom() - frac.clamp(0.0, 1.0) * area.height();
        Pos2::new(x, y)
    };

    for pair in points.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        painter.line_segment(
            [
                to_screen(a.dose_gy, a.volume_fraction_ge, rect),
                to_screen(b.dose_gy, b.volume_fraction_ge, rect),
            ],
            Stroke::new(1.5_f32, Color32::from_rgb(255, 128, 0)),
        );
    }
}

fn point_in_polygon(row: f32, col: f32, polygon_rc: &[[f32; 2]]) -> bool {
    let n = polygon_rc.len();
    if n < 3 {
        return false;
    }

    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let yi = polygon_rc[i][0];
        let xi = polygon_rc[i][1];
        let yj = polygon_rc[j][0];
        let xj = polygon_rc[j][1];

        let intersects = ((yi > row) != (yj > row))
            && (col < (xj - xi) * (row - yi) / ((yj - yi).abs().max(1e-12)) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn patient_to_voxel(point_mm: [f64; 3], origin: [f64; 3], inv_phys_to_voxel: [f64; 9]) -> [f64; 3] {
    let d = [
        point_mm[0] - origin[0],
        point_mm[1] - origin[1],
        point_mm[2] - origin[2],
    ];
    [
        inv_phys_to_voxel[0] * d[0] + inv_phys_to_voxel[1] * d[1] + inv_phys_to_voxel[2] * d[2],
        inv_phys_to_voxel[3] * d[0] + inv_phys_to_voxel[4] * d[1] + inv_phys_to_voxel[5] * d[2],
        inv_phys_to_voxel[6] * d[0] + inv_phys_to_voxel[7] * d[1] + inv_phys_to_voxel[8] * d[2],
    ]
}

fn inverse_phys_to_voxel(direction: [f64; 9], spacing: [f64; 3]) -> Option<[f64; 9]> {
    let m = [
        direction[0] * spacing[0],
        direction[1] * spacing[1],
        direction[2] * spacing[2],
        direction[3] * spacing[0],
        direction[4] * spacing[1],
        direction[5] * spacing[2],
        direction[6] * spacing[0],
        direction[7] * spacing[1],
        direction[8] * spacing[2],
    ];
    invert_3x3(m)
}

fn invert_3x3(m: [f64; 9]) -> Option<[f64; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det.abs() < 1e-12 {
        return None;
    }

    let inv_det = 1.0 / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ])
}

#[cfg(test)]
mod tests;
