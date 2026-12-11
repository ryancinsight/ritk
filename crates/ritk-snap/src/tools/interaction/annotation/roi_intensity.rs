//! Admitted ROI intensities, with stored padding refused before the moments.

use eunomia::FloatElement;

/// Admitted ROI intensities plus the count of stored padding samples refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoiIntensity {
    pub mean: f32,
    pub standard_deviation: f32,
    pub min: f32,
    pub max: f32,
    pub area_mm2: f32,
    pub count: usize,
    pub excluded: usize,
}

impl RoiIntensity {
    pub(super) fn from_population(
        population: ritk_statistics::population::IntensityPopulation,
        area_mm2: f32,
    ) -> Self {
        let excluded = population.excluded();
        let invalid = population.is_invalid();
        let Some(summary) = population
            .summary()
            .filter(|summary| summary.count > 0 || invalid)
        else {
            return Self {
                mean: 0.0,
                standard_deviation: 0.0,
                min: 0.0,
                max: 0.0,
                area_mm2,
                count: 0,
                excluded,
            };
        };
        Self {
            mean: f32::from_f64(summary.mean),
            standard_deviation: f32::from_f64(summary.standard_deviation),
            min: summary.min,
            max: summary.max,
            area_mm2,
            count: summary.count,
            excluded: summary.excluded,
        }
    }
}

pub(super) fn rect_population(
    p1: [f32; 2],
    p2: [f32; 2],
    pixels: &[f32],
    width: usize,
    height: usize,
    spacing: [f32; 2],
    is_padding: impl Fn(usize) -> bool,
) -> RoiIntensity {
    let r_min_f = p1[0].min(p2[0]).floor();
    let r_max_f = p1[0].max(p2[0]).ceil();
    let c_min_f = p1[1].min(p2[1]).floor();
    let c_max_f = p1[1].max(p2[1]).ceil();
    let r_min = (r_min_f.max(0.0) as usize).min(height.saturating_sub(1));
    let r_max = (r_max_f.max(0.0) as usize).min(height.saturating_sub(1));
    let c_min = (c_min_f.max(0.0) as usize).min(width.saturating_sub(1));
    let c_max = (c_max_f.max(0.0) as usize).min(width.saturating_sub(1));

    let mut population = ritk_statistics::population::IntensityPopulation::default();
    for r in r_min..=r_max {
        for c in c_min..=c_max {
            let idx = r * width + c;
            if idx < pixels.len() {
                population.push_if(pixels[idx], !is_padding(idx));
            }
        }
    }

    let h_px = (r_max - r_min + 1) as f32;
    let w_px = (c_max - c_min + 1) as f32;
    let area_mm2 = h_px * spacing[0] * w_px * spacing[1];
    RoiIntensity::from_population(population, area_mm2)
}

pub(super) fn ellipse_population(
    p1: [f32; 2],
    p2: [f32; 2],
    pixels: &[f32],
    width: usize,
    height: usize,
    spacing: [f32; 2],
    is_padding: impl Fn(usize) -> bool,
) -> ([f32; 2], [f32; 2], RoiIntensity) {
    let cy = (p1[0] + p2[0]) * 0.5;
    let cx = (p1[1] + p2[1]) * 0.5;
    let a = (p2[0] - p1[0]).abs() * 0.5;
    let b = (p2[1] - p1[1]).abs() * 0.5;
    let center = [cy, cx];
    let radii = [a, b];

    if a < f32::EPSILON || b < f32::EPSILON {
        return (
            center,
            radii,
            RoiIntensity::from_population(
                ritk_statistics::population::IntensityPopulation::default(),
                0.0,
            ),
        );
    }

    let r_min = ((cy - a).floor().max(0.0) as usize).min(height.saturating_sub(1));
    let r_max = ((cy + a).ceil().max(0.0) as usize).min(height.saturating_sub(1));
    let c_min = ((cx - b).floor().max(0.0) as usize).min(width.saturating_sub(1));
    let c_max = ((cx + b).ceil().max(0.0) as usize).min(width.saturating_sub(1));

    let mut population = ritk_statistics::population::IntensityPopulation::default();
    for r in r_min..=r_max {
        let dr = (r as f32 - cy) / a;
        for c in c_min..=c_max {
            let dc = (c as f32 - cx) / b;
            if dr * dr + dc * dc <= 1.0 {
                let idx = r * width + c;
                if idx < pixels.len() {
                    population.push_if(pixels[idx], !is_padding(idx));
                }
            }
        }
    }

    let area_mm2 = std::f32::consts::PI * a * spacing[0] * b * spacing[1];
    (
        center,
        radii,
        RoiIntensity::from_population(population, area_mm2),
    )
}
