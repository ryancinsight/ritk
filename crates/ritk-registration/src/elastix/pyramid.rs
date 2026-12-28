//! The affine-family image pyramid: schedule parsing, box-mean
//! downsampling, and transform rescaling between resolutions.

use super::error::{ElastixError, Result};
use super::parameter_map::ParameterMap;
use crate::types::AffineTransform;
use leto::Array3;

/// The stage's pyramid schedule as per-resolution downsampling
/// factors in `(x, y, z)` order, coarsest first.
pub(super) fn pyramid_schedule(map: &ParameterMap) -> Result<Vec<[usize; 3]>> {
    let values = match (
        map.get_numbers("ImagePyramidSchedule"),
        map.get_numbers("FixedImagePyramidSchedule"),
        map.get_numbers("MovingImagePyramidSchedule"),
    ) {
        (Some(schedule), _, _) => Some(schedule),
        (None, Some(fixed), Some(moving)) => {
            if fixed != moving {
                return Err(ElastixError::InvalidParameter {
                    parameter: "FixedImagePyramidSchedule".to_string(),
                    reason: "fixed and moving pyramid schedules differ; the classical engine registers equal-shaped volumes".to_string(),
                });
            }
            Some(fixed)
        }
        (None, Some(_), None) | (None, None, Some(_)) => {
            return Err(ElastixError::InvalidParameter {
                parameter: "ImagePyramidSchedule".to_string(),
                reason: "a fixed or moving pyramid schedule was given without the other"
                    .to_string(),
            });
        }
        (None, None, None) => None,
    };
    let resolutions = map
        .get_number("NumberOfResolutions")
        .map_or(usize::MAX, |v| v.max(0.0) as usize);
    match values {
        None => {
            let count = if resolutions == usize::MAX {
                1
            } else {
                resolutions
            };
            Ok(vec![[1; 3]; count.max(1)])
        }
        Some(values) => {
            if values.len() % 3 != 0 {
                return Err(ElastixError::InvalidParameter {
                    parameter: "ImagePyramidSchedule".to_string(),
                    reason: format!("schedule has {} values, not a multiple of 3", values.len()),
                });
            }
            let count = values.len() / 3;
            if resolutions != usize::MAX && resolutions != count {
                return Err(ElastixError::InvalidParameter {
                    parameter: "NumberOfResolutions".to_string(),
                    reason: format!(
                        "declares {resolutions} resolutions but the pyramid schedule carries {count}"
                    ),
                });
            }
            values
                .chunks_exact(3)
                .map(|chunk| {
                    let mut factors = [0usize; 3];
                    for (axis, &value) in chunk.iter().enumerate() {
                        if value < 1.0 || value.fract() != 0.0 {
                            return Err(ElastixError::InvalidParameter {
                                parameter: "ImagePyramidSchedule".to_string(),
                                reason: format!(
                                    "schedule factor {value} is not a positive integer"
                                ),
                            });
                        }
                        factors[axis] = value as usize;
                    }
                    Ok(factors)
                })
                .collect()
        }
    }
}

/// Box-mean downsampling by integer per-axis factors given in
/// `(x, y, z)` order. Output dims are `ceil(dim / factor)`; edge
/// blocks are averaged over their in-bounds part.
pub(super) fn downsample(volume: &Array3<f64>, factors_xyz: [usize; 3]) -> Array3<f64> {
    if factors_xyz == [1, 1, 1] {
        return volume.clone();
    }
    let [nz, ny, nx] = volume.shape();
    let (fx, fy, fz) = (factors_xyz[0], factors_xyz[1], factors_xyz[2]);
    let out_shape = [nz.div_ceil(fz), ny.div_ceil(fy), nx.div_ceil(fx)];
    let mut values = Vec::with_capacity(out_shape[0] * out_shape[1] * out_shape[2]);
    for oz in 0..out_shape[0] {
        for oy in 0..out_shape[1] {
            for ox in 0..out_shape[2] {
                let (mut sum, mut count) = (0.0, 0usize);
                for z in (oz * fz)..((oz + 1) * fz).min(nz) {
                    for y in (oy * fy)..((oy + 1) * fy).min(ny) {
                        for x in (ox * fx)..((ox + 1) * fx).min(nx) {
                            sum += volume.get([z, y, x]).copied().unwrap_or(0.0);
                            count += 1;
                        }
                    }
                }
                values.push(sum / count.max(1) as f64);
            }
        }
    }
    Array3::from_shape_vec(out_shape, values).expect("generated element count matches shape")
}

/// Re-express an index-space transform on a downsampled grid
/// (`to_coarse = true`) or back on the full grid. With per-axis
/// factors `f` and `D = diag(f)`: `A' = D⁻¹AD`, `t' = D⁻¹t` coarsening,
/// and the inverse relations refining.
pub(super) fn rescale_transform(
    transform: AffineTransform,
    factors_xyz: [usize; 3],
    to_coarse: bool,
) -> AffineTransform {
    if factors_xyz == [1, 1, 1] {
        return transform;
    }
    let f = [
        factors_xyz[0] as f64,
        factors_xyz[1] as f64,
        factors_xyz[2] as f64,
    ];
    let mut out = transform.0;
    for row in 0..3 {
        for col in 0..3 {
            let ratio = if to_coarse {
                f[col] / f[row]
            } else {
                f[row] / f[col]
            };
            out[row * 4 + col] = transform.0[row * 4 + col] * ratio;
        }
        out[row * 4 + 3] = if to_coarse {
            transform.0[row * 4 + 3] / f[row]
        } else {
            transform.0[row * 4 + 3] * f[row]
        };
    }
    AffineTransform(out)
}

/// Whether a `GridSpacingSchedule` follows the halving ladder the FFD
/// engine refines by: entry `r` (scalar per resolution, or per-axis)
/// must equal entry 0 divided by `2^r`.
pub(super) fn grid_schedule_is_halving(map: &ParameterMap) -> bool {
    let Some(schedule) = map.get_numbers("GridSpacingSchedule") else {
        return false;
    };
    let resolutions = map.get_number("NumberOfResolutions").unwrap_or(1.0) as usize;
    if resolutions == 0 || schedule.is_empty() || schedule.len() % resolutions != 0 {
        return false;
    }
    let per = schedule.len() / resolutions;
    if !matches!(per, 1 | 3) {
        return false;
    }
    let mut factor = 1.0;
    for level in schedule.chunks_exact(per) {
        for (&first, &actual) in schedule.iter().zip(level) {
            let expected = first * factor;
            if !actual.is_finite() || (actual - expected).abs() > 1e-6 * expected.abs().max(1.0) {
                return false;
            }
        }
        factor *= 0.5;
    }
    true
}
