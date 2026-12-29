//! Admitted ROI intensities, with stored padding refused before the moments.

use super::MeasurementError;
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
    pub(crate) fn from_population(
        population: ritk_statistics::population::IntensityPopulation,
        area_mm2: f32,
    ) -> Self {
        let excluded = population.excluded();
        let Some(summary) = population.summary() else {
            return Self {
                mean: f32::NAN,
                standard_deviation: f32::NAN,
                min: f32::NAN,
                max: f32::NAN,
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

    /// Returns the statistics if every value is finite.
    ///
    /// # Errors
    ///
    /// [`MeasurementError::NonFiniteResult`] naming `kind` otherwise, which
    /// includes an ROI that admits no sample.
    pub(crate) fn finite(self, kind: &'static str) -> Result<Self, MeasurementError> {
        [
            self.mean,
            self.standard_deviation,
            self.min,
            self.max,
            self.area_mm2,
        ]
        .iter()
        .all(|value| value.is_finite())
        .then_some(self)
        .ok_or(MeasurementError::NonFiniteResult { kind })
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
    let mut population = ritk_statistics::population::IntensityPopulation::default();
    let [rows, cols] = visit_rect(p1, p2, width, height, |r, c| {
        let idx = r * width + c;
        if let Some(&sample) = pixels.get(idx) {
            population.push_if(sample, !is_padding(idx));
        }
    });
    let area_mm2 = rows * spacing[0] * cols * spacing[1];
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

    let mut population = ritk_statistics::population::IntensityPopulation::default();
    let valid = visit_ellipse(center, radii, width, height, |r, c| {
        let idx = r * width + c;
        if let Some(&sample) = pixels.get(idx) {
            population.push_if(sample, !is_padding(idx));
        }
    });
    if !valid {
        return (
            center,
            radii,
            RoiIntensity::from_population(population, 0.0),
        );
    }
    let area_mm2 = std::f32::consts::PI * a * spacing[0] * b * spacing[1];
    (
        center,
        radii,
        RoiIntensity::from_population(population, area_mm2),
    )
}

fn visit_rect(
    p1: [f32; 2],
    p2: [f32; 2],
    width: usize,
    height: usize,
    mut visit: impl FnMut(usize, usize),
) -> [f32; 2] {
    // Edge coordinates: pixel i spans [i, i + 1). The drawn box is clipped to
    // the image, and every pixel whose span overlaps that box is admitted.
    let clip = |a: f32, b: f32, extent: usize| {
        let extent = extent as f32;
        (a.min(b).clamp(0.0, extent), a.max(b).clamp(0.0, extent))
    };
    let (r0, r1) = clip(p1[0], p2[0], height);
    let (c0, c1) = clip(p1[1], p2[1], width);
    if !(r0.is_finite() && r1.is_finite() && c0.is_finite() && c1.is_finite()) {
        return [0.0, 0.0];
    }
    let r_range = (r0.floor() as usize)..((r1.ceil() as usize).min(height));
    let c_range = (c0.floor() as usize)..((c1.ceil() as usize).min(width));

    for r in r_range {
        for c in c_range.clone() {
            visit(r, c);
        }
    }
    [r1 - r0, c1 - c0]
}

fn visit_ellipse(
    [cy, cx]: [f32; 2],
    [a, b]: [f32; 2],
    width: usize,
    height: usize,
    mut visit: impl FnMut(usize, usize),
) -> bool {
    if a < f32::EPSILON || b < f32::EPSILON || width == 0 || height == 0 {
        return false;
    }
    let r_min = ((cy - a).floor().max(0.0) as usize).min(height.saturating_sub(1));
    let r_max = ((cy + a).ceil().max(0.0) as usize).min(height.saturating_sub(1));
    let c_min = ((cx - b).floor().max(0.0) as usize).min(width.saturating_sub(1));
    let c_max = ((cx + b).ceil().max(0.0) as usize).min(width.saturating_sub(1));

    for r in r_min..=r_max {
        let dr = (r as f32 + 0.5 - cy) / a;
        for c in c_min..=c_max {
            let dc = (c as f32 + 0.5 - cx) / b;
            if dr * dr + dc * dc <= 1.0 {
                visit(r, c);
            }
        }
    }

    true
}

/// Geometry in image-edge coordinates. A retained ellipse must never
/// round-trip through its corners just to remeasure the same pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RoiShape {
    Rect([f32; 2], [f32; 2]),
    Ellipse([f32; 2], [f32; 2]),
}

impl RoiShape {
    pub(crate) fn ellipse(p1: [f32; 2], p2: [f32; 2]) -> Self {
        Self::Ellipse(
            [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5],
            [(p2[0] - p1[0]).abs() * 0.5, (p2[1] - p1[1]).abs() * 0.5],
        )
    }

    pub(crate) fn visit(
        self,
        width: usize,
        height: usize,
        spacing: [f32; 2],
        visit: impl FnMut(usize, usize),
    ) -> f32 {
        match self {
            Self::Rect(a, b) => {
                let [rows, cols] = visit_rect(a, b, width, height, visit);
                rows * spacing[0] * cols * spacing[1]
            }
            Self::Ellipse(center, radii) => {
                if !visit_ellipse(center, radii, width, height, visit) {
                    return 0.;
                }
                std::f32::consts::PI * radii[0] * spacing[0] * radii[1] * spacing[1]
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl super::Annotation {
    pub(crate) fn visit_roi_pixels(
        &self,
        (width, height): (usize, usize),
        visit: impl FnMut(usize, usize),
    ) {
        if let Some(shape) = RoiShape::retained(self) {
            shape.visit(width, height, [1.; 2], visit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RoiIntensity;

    #[test]
    fn an_all_padding_roi_is_not_a_zero_measurement() {
        let mut population = ritk_statistics::population::IntensityPopulation::default();
        for _ in 0..400 {
            population.push_if(-3024.0, false);
        }
        let stats = RoiIntensity::from_population(population, 12.0);
        assert!(stats.mean.is_nan());
        assert!(stats.standard_deviation.is_nan());
        assert!(stats.min.is_nan());
        assert!(stats.max.is_nan());
        assert_eq!(stats.count, 0);
        assert_eq!(stats.excluded, 400);
    }

    #[test]
    fn a_water_roi_of_zeros_stays_zero() {
        let mut population = ritk_statistics::population::IntensityPopulation::default();
        for _ in 0..5 {
            population.push_if(0.0, true);
        }
        let stats = RoiIntensity::from_population(population, 1.0);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.min, 0.0);
        assert_eq!(stats.max, 0.0);
        assert_eq!(stats.count, 5);
        assert_eq!(stats.excluded, 0);
    }
}
