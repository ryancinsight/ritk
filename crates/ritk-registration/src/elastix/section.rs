//! Transform sections of a transform parameter map, parsed into
//! runnable form: affine-family sections as homogeneous matrices, and
//! B-spline sections as control grids with a pointwise displacement
//! evaluator.

use super::error::{ElastixError, Result};
use super::parameter_map::ParameterMap;
use crate::bspline_ffd::basis::cubic_bspline_basis;
use crate::classical::spatial::transform_point;
use crate::types::AffineTransform;

/// One transform section, parsed into runnable form.
pub(super) enum Section {
    /// Any affine-family transform, as a homogeneous matrix acting on
    /// `(x, y, z)` points.
    Affine(AffineTransform),
    /// A cubic B-spline transform on a uniform control grid.
    BSpline(BSplineGrid),
}

pub(super) struct BSplineGrid {
    /// Control-point displacements, one block per component (x, y, z);
    /// grid points ordered with x fastest.
    cp: [Vec<f64>; 3],
    /// Grid dimensions, `(x, y, z)`.
    size: [usize; 3],
    /// Grid spacing in index units, `(x, y, z)`.
    spacing: [f64; 3],
    /// Position of control point (0, 0, 0) in index coordinates,
    /// `(x, y, z)`, with `GridIndex` folded in.
    origin: [f64; 3],
}

impl Section {
    pub(super) fn parse(section: &ParameterMap) -> Result<Self> {
        if let Some(file) = section.get_text("InitialTransformParametersFileName")
            && file != "NoInitialTransform"
        {
            return Err(ElastixError::UnsupportedParameter {
                parameter: "InitialTransformParametersFileName".to_string(),
                reason: format!(
                    "chained transform file {file:?} is not loaded; pass the sections in one transform map"
                ),
            });
        }
        if let Some(how) = section.get_text("HowToCombineTransforms")
            && how != "Compose"
        {
            return Err(ElastixError::UnsupportedValue {
                parameter: "HowToCombineTransforms".to_string(),
                value: how.to_string(),
                reason: "only transform composition is implemented, not addition".to_string(),
            });
        }
        let name = section
            .get_text("Transform")
            .ok_or_else(|| ElastixError::InvalidParameter {
                parameter: "Transform".to_string(),
                reason: "transform section has no (Transform ...) entry".to_string(),
            })?;
        match name {
            "AffineTransform" | "EulerTransform" | "TranslationTransform" => {
                Ok(Self::Affine(affine_matrix(name, section)?))
            }
            "BSplineTransform" => Ok(Self::BSpline(BSplineGrid::parse(section)?)),
            other => Err(ElastixError::UnsupportedValue {
                parameter: "Transform".to_string(),
                value: other.to_string(),
                reason: "no ritk counterpart for this transform type".to_string(),
            }),
        }
    }

    pub(super) fn apply(&self, point: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Affine(matrix) => transform_point(&point, matrix),
            Self::BSpline(grid) => {
                let d = grid.displacement(point);
                [point[0] + d[0], point[1] + d[1], point[2] + d[2]]
            }
        }
    }
}

/// Compose an affine-family section into a homogeneous matrix.
/// Elastix parameter order, about the centre of rotation `c`:
/// `T(x) = A·(x − c) + c + t`, so the stored translation is
/// `t' = c + t − A·c`.
pub(super) fn affine_matrix(name: &str, section: &ParameterMap) -> Result<AffineTransform> {
    let params = section.get_numbers("TransformParameters").ok_or_else(|| {
        ElastixError::InvalidParameter {
            parameter: "TransformParameters".to_string(),
            reason: format!("{name} section has no numeric TransformParameters"),
        }
    })?;
    let center = match section.get_numbers("CenterOfRotationPoint") {
        Some(values) if values.len() == 3 => [values[0], values[1], values[2]],
        Some(_) => {
            return Err(ElastixError::InvalidParameter {
                parameter: "CenterOfRotationPoint".to_string(),
                reason: "expected exactly 3 values".to_string(),
            });
        }
        None => [0.0; 3],
    };
    let (a, t) = match (name, params.len()) {
        ("TranslationTransform", 3) => (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [params[0], params[1], params[2]],
        ),
        ("AffineTransform", 12) => (
            [
                [params[0], params[1], params[2]],
                [params[3], params[4], params[5]],
                [params[6], params[7], params[8]],
            ],
            [params[9], params[10], params[11]],
        ),
        ("EulerTransform", 6) => {
            let (sx, cx) = params[0].sin_cos();
            let (sy, cy) = params[1].sin_cos();
            let (sz, cz) = params[2].sin_cos();
            // ITK Euler3DTransform order: M = Rz · Ry · Rx.
            let a = [
                [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
                [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
                [-sy, cy * sx, cx * cy],
            ];
            (a, [params[3], params[4], params[5]])
        }
        _ => {
            return Err(ElastixError::InvalidParameter {
                parameter: "TransformParameters".to_string(),
                reason: format!("{name} section carries {} parameters", params.len()),
            });
        }
    };
    let mut m = [0.0; 16];
    for row in 0..3 {
        for col in 0..3 {
            m[row * 4 + col] = a[row][col];
        }
        // t' = c + t − A·c
        let ac = a[row][0] * center[0] + a[row][1] * center[1] + a[row][2] * center[2];
        m[row * 4 + 3] = center[row] + t[row] - ac;
    }
    m[15] = 1.0;
    Ok(AffineTransform(m))
}

impl BSplineGrid {
    pub(super) fn parse(section: &ParameterMap) -> Result<Self> {
        let size_values = required_numbers(section, "GridSize", 3)?;
        let size = [
            size_values[0] as usize,
            size_values[1] as usize,
            size_values[2] as usize,
        ];
        let spacing = required_numbers(section, "GridSpacing", 3)?;
        let origin_values = section
            .get_numbers("GridOrigin")
            .unwrap_or_else(|| vec![0.0; 3]);
        if origin_values.len() != 3 {
            return Err(ElastixError::InvalidParameter {
                parameter: "GridOrigin".to_string(),
                reason: "expected exactly 3 values".to_string(),
            });
        }
        let index_values = section
            .get_numbers("GridIndex")
            .unwrap_or_else(|| vec![0.0; 3]);
        if index_values.len() != 3 {
            return Err(ElastixError::InvalidParameter {
                parameter: "GridIndex".to_string(),
                reason: "expected exactly 3 values".to_string(),
            });
        }
        let origin = [
            origin_values[0] + index_values[0] * spacing[0],
            origin_values[1] + index_values[1] * spacing[1],
            origin_values[2] + index_values[2] * spacing[2],
        ];
        let count = size[0] * size[1] * size[2];
        let params = section.get_numbers("TransformParameters").ok_or_else(|| {
            ElastixError::InvalidParameter {
                parameter: "TransformParameters".to_string(),
                reason: "BSplineTransform section has no numeric TransformParameters".to_string(),
            }
        })?;
        if params.len() != 3 * count {
            return Err(ElastixError::InvalidParameter {
                parameter: "TransformParameters".to_string(),
                reason: format!(
                    "BSplineTransform with grid {size:?} needs {} parameters, got {}",
                    3 * count,
                    params.len()
                ),
            });
        }
        Ok(Self {
            cp: [
                params[0..count].to_vec(),
                params[count..2 * count].to_vec(),
                params[2 * count..3 * count].to_vec(),
            ],
            size,
            spacing: [spacing[0], spacing[1], spacing[2]],
            origin,
        })
    }

    /// Displacement at an arbitrary point, using the same per-axis
    /// convention as [`crate::bspline_ffd::basis::AxisBasis`]: control
    /// point `m` of an axis sits at `origin + m · spacing`, and the
    /// local coordinate is `u = (q − origin)/spacing + 1`.
    pub(super) fn displacement(&self, point: [f64; 3]) -> [f64; 3] {
        let mut per_axis: [(isize, [f64; 4]); 3] = [(0, [0.0; 4]); 3];
        for axis in 0..3 {
            let u = (point[axis] - self.origin[axis]) / self.spacing[axis] + 1.0;
            let k = u.floor() as isize - 1;
            let t = u - (k + 1) as f64;
            per_axis[axis] = (k, cubic_bspline_basis(t));
        }
        let mut out = [0.0; 3];
        for dz in 0..4 {
            let iz = per_axis[2].0 + dz as isize;
            if iz < 0 || iz as usize >= self.size[2] {
                continue;
            }
            for dy in 0..4 {
                let iy = per_axis[1].0 + dy as isize;
                if iy < 0 || iy as usize >= self.size[1] {
                    continue;
                }
                for dx in 0..4 {
                    let ix = per_axis[0].0 + dx as isize;
                    if ix < 0 || ix as usize >= self.size[0] {
                        continue;
                    }
                    let weight = per_axis[0].1[dx] * per_axis[1].1[dy] * per_axis[2].1[dz];
                    let flat =
                        (iz as usize * self.size[1] + iy as usize) * self.size[0] + ix as usize;
                    for component in 0..3 {
                        out[component] += weight * self.cp[component][flat];
                    }
                }
            }
        }
        out
    }
}

fn required_numbers(section: &ParameterMap, name: &str, arity: usize) -> Result<Vec<f64>> {
    let values = section
        .get_numbers(name)
        .ok_or_else(|| ElastixError::InvalidParameter {
            parameter: name.to_string(),
            reason: format!("transform section needs a numeric ({name} ...) entry"),
        })?;
    if values.len() != arity {
        return Err(ElastixError::InvalidParameter {
            parameter: name.to_string(),
            reason: format!("expected exactly {arity} values, got {}", values.len()),
        });
    }
    Ok(values)
}
