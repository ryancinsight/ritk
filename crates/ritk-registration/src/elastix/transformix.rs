//! Transformix-equivalent application of a stored transform map.
//!
//! [`transformix`] resamples the moving image through the map's
//! composed transform on the moving image's own grid (in index
//! coordinates; elastix's transformix uses the fixed image's geometry,
//! which callers with native images obtain through
//! [`crate::classical::native`]). [`transformix_points`] maps point
//! sets (elastix `(x, y, z)` order) through the same composition.
//!
//! Resampling honours the final section's `ResampleInterpolator`:
//! linear and nearest-neighbour go through ritk's existing resampling
//! paths ([`crate::classical::spatial::resample_linear`] and
//! [`crate::classical::spatial::apply_transform`]); a B-spline
//! resampler above order 1 is refused by name (see
//! [`super::vocabulary`]). `DefaultPixelValue` fills samples whose
//! support falls outside the moving image.

use super::error::{ElastixError, Result};
use super::section::Section;
use super::transform_map::TransformParameterMap;
use crate::classical::spatial::{apply_transform, resample_linear, Grid};
use crate::types::AffineTransform;
use leto::Array3;

fn parse_sections(map: &TransformParameterMap) -> Result<Vec<Section>> {
    map.sections.iter().map(Section::parse).collect()
}

/// The resampling settings of the final section, validated.
struct ResampleSettings {
    nearest: bool,
    default_value: f64,
}

fn resample_settings(map: &TransformParameterMap) -> Result<ResampleSettings> {
    let Some(section) = map.sections.last() else {
        return Ok(ResampleSettings {
            nearest: false,
            default_value: 0.0,
        });
    };
    let default_value = section.get_number("DefaultPixelValue").unwrap_or(0.0);
    let nearest = match section.get_text("ResampleInterpolator") {
        None | Some("LinearInterpolator" | "FinalLinearInterpolator") => false,
        Some("NearestNeighborInterpolator" | "FinalNearestNeighborInterpolator") => true,
        Some(name @ ("BSplineInterpolator" | "FinalBSplineInterpolator")) => {
            let order = if name == "BSplineInterpolator" {
                section.get_number("BSplineInterpolationOrder")
            } else {
                section.get_number("FinalBSplineInterpolationOrder")
            }
            .unwrap_or(3.0);
            if order <= 1.0 {
                false
            } else {
                return Err(ElastixError::UnsupportedValue {
                    parameter: "ResampleInterpolator".to_string(),
                    value: name.to_string(),
                    reason: format!(
                        "B-spline resampling of order {order} is not wired to the f64 volume path in this slice"
                    ),
                });
            }
        }
        Some(other) => {
            return Err(ElastixError::UnsupportedValue {
                parameter: "ResampleInterpolator".to_string(),
                value: other.to_string(),
                reason: "no ritk counterpart for this resample interpolator".to_string(),
            });
        }
    };
    Ok(ResampleSettings {
        nearest,
        default_value,
    })
}

/// Apply a transform parameter map to a point set, in elastix
/// `(x, y, z)` order, composing the sections in application order.
///
/// # Errors
///
/// Returns an error when a section names an unsupported transform or
/// is malformed.
pub fn transformix_points(
    points: &[[f64; 3]],
    map: &TransformParameterMap,
) -> Result<Vec<[f64; 3]>> {
    let sections = parse_sections(map)?;
    Ok(points
        .iter()
        .map(|&point| sections.iter().fold(point, |p, s| s.apply(p)))
        .collect())
}

/// Apply a transform parameter map to the moving image, resampled on
/// the moving image's own grid: `out(p) = moving(T(p))` with `T` the
/// composed transform.
///
/// # Errors
///
/// Returns an error when a section names an unsupported transform, is
/// malformed, or the final section's resample interpolator is not one
/// this slice honours.
pub fn transformix(moving: &Array3<f64>, map: &TransformParameterMap) -> Result<Array3<f64>> {
    if map.is_empty() {
        return Ok(moving.clone());
    }
    let sections = parse_sections(map)?;
    resample(moving, &sections, resample_settings(map)?)
}

pub(super) fn intermediate(moving: &Array3<f64>, sections: &[Section]) -> Result<Array3<f64>> {
    resample(
        moving,
        sections,
        ResampleSettings {
            nearest: false,
            default_value: 0.,
        },
    )
}

fn resample(
    moving: &Array3<f64>,
    sections: &[Section],
    settings: ResampleSettings,
) -> Result<Array3<f64>> {
    if sections.iter().all(|s| matches!(s, Section::Affine(_))) {
        // One composed matrix through the crate's existing resamplers.
        let mut total = AffineTransform::IDENTITY;
        for section in sections {
            let Section::Affine(matrix) = section else {
                unreachable!("checked above");
            };
            total = compose(*matrix, total);
        }
        return Ok(resample_affine(moving, &total, &settings));
    }
    resample_general(moving, sections, &settings)
}

/// `outer ∘ inner` for homogeneous matrices acting on `(x, y, z, 1)`.
fn compose(outer: AffineTransform, inner: AffineTransform) -> AffineTransform {
    let mut out = [0.0; 16];
    for row in 0..4 {
        for col in 0..4 {
            out[row * 4 + col] = (0..4)
                .map(|k| outer.0[row * 4 + k] * inner.0[k * 4 + col])
                .sum();
        }
    }
    AffineTransform(out)
}

fn resample_affine(
    moving: &Array3<f64>,
    total: &AffineTransform,
    settings: &ResampleSettings,
) -> Array3<f64> {
    if settings.nearest {
        let warped = apply_transform(moving, total);
        if settings.default_value == 0.0 {
            return warped;
        }
        let shifted = shifted_volume(moving, 1.0);
        let support = apply_transform(&shifted, total);
        return fill_unsupported(&warped, &support, settings.default_value);
    }
    let warped =
        resample_linear(moving, moving, total).unwrap_or_else(|| Array3::zeros(moving.shape()));
    if settings.default_value == 0.0 {
        return warped;
    }
    let shifted = shifted_volume(moving, 1.0);
    let support =
        resample_linear(&shifted, moving, total).unwrap_or_else(|| Array3::zeros(moving.shape()));
    fill_unsupported(&warped, &support, settings.default_value)
}

fn shifted_volume(volume: &Array3<f64>, delta: f64) -> Array3<f64> {
    Array3::from_shape_vec(volume.shape(), volume.iter().map(|v| v + delta).collect())
        .expect("same shape")
}

/// Both resamplers are linear operators that return 0 outside the
/// moving image's support, so resampling `moving + 1` alongside
/// `moving` identifies unsupported voxels exactly: their difference
/// is 0 there and 1 on supported samples. Fill those with the map's
/// `DefaultPixelValue`.
fn fill_unsupported(
    warped: &Array3<f64>,
    support: &Array3<f64>,
    default_value: f64,
) -> Array3<f64> {
    let values: Vec<f64> = warped
        .iter()
        .zip(support.iter())
        .map(|(value, shifted)| {
            if (shifted - value - 1.0).abs() < 0.5 {
                *value
            } else {
                default_value
            }
        })
        .collect();
    Array3::from_shape_vec(warped.shape(), values).expect("same shape")
}

fn resample_general(
    moving: &Array3<f64>,
    sections: &[Section],
    settings: &ResampleSettings,
) -> Result<Array3<f64>> {
    let grid = Grid::new(moving, None).ok_or_else(|| ElastixError::InvalidParameter {
        parameter: "Transform".to_string(),
        reason: "moving volume has no readable slice".to_string(),
    })?;
    let [nz, ny, nx] = moving.shape();
    let mut values = Vec::with_capacity(nx * ny * nz);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let point = [x as f64, y as f64, z as f64];
                let sampled = sections.iter().fold(point, |p, s| s.apply(p));
                let value = if settings.nearest {
                    nearest_sample(moving, sampled)
                } else {
                    grid.sample::<false>(sampled).map(|s| s.0)
                };
                values.push(value.unwrap_or(settings.default_value));
            }
        }
    }
    Array3::from_shape_vec(moving.shape(), values).map_err(|_| ElastixError::InvalidParameter {
        parameter: "Transform".to_string(),
        reason: "resampled volume shape mismatch".to_string(),
    })
}

fn nearest_sample(volume: &Array3<f64>, point: [f64; 3]) -> Option<f64> {
    let [nz, ny, nx] = volume.shape();
    let (ix, iy, iz) = (
        point[0].round() as isize,
        point[1].round() as isize,
        point[2].round() as isize,
    );
    if ix < 0 || iy < 0 || iz < 0 {
        return None;
    }
    let (ix, iy, iz) = (ix as usize, iy as usize, iz as usize);
    if ix >= nx || iy >= ny || iz >= nz {
        return None;
    }
    volume.get([iz, iy, ix]).ok().copied()
}
