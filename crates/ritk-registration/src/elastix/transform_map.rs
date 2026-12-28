//! Transform parameter maps: the serializable output of a
//! registration and the input to [`super::transformix()`].
//!
//! A transform map is a chain of *sections*, one [`ParameterMap`] per
//! transform, in **application order**: the first section is applied
//! to a point first. (Elastix writes one file per transform and chains
//! them through `InitialTransformParametersFileName`; SimpleElastix
//! returns the same chain as a parameter-map vector. This type is the
//! vector form.) [`TransformParameterMap::parse`] reads both a single
//! section and the concatenated multi-section text form;
//! [`TransformParameterMap::to_elastix_string`] writes sections
//! separated by a blank line.
//!
//! Affine-family sections follow the elastix `TransformParameters.txt`
//! layout: `TransformParameters` holds the linear part and the
//! translation *about* `CenterOfRotationPoint`, i.e.
//! `T(x) = A·(x − c) + c + t`. B-spline sections carry the control
//! point displacements in component blocks (all x displacements, then
//! y, then z; grid points ordered with x fastest) plus the grid
//! geometry (`GridSize`, `GridSpacing`, `GridOrigin`, `GridIndex`,
//! `GridDirection`).

use super::error::{ElastixError, Result};
use super::parameter_map::{ParameterMap, ParameterValue};
use crate::types::AffineTransform;

/// An ordered chain of transform sections, in application order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TransformParameterMap {
    /// The sections, in application order.
    pub sections: Vec<ParameterMap>,
}

impl TransformParameterMap {
    /// A transform map of a single section.
    #[must_use]
    pub fn single(section: ParameterMap) -> Self {
        Self {
            sections: vec![section],
        }
    }

    /// Parse transform-map text: one or more sections, each starting
    /// with a `(Transform ...)` entry.
    ///
    /// # Errors
    ///
    /// Returns [`ElastixError::Parse`] for malformed text, and an
    /// invalid-parameter error when an entry appears before the first
    /// `Transform` entry.
    pub fn parse(text: &str) -> Result<Self> {
        let flat = ParameterMap::parse(text)?;
        let mut sections: Vec<ParameterMap> = Vec::new();
        for (name, values) in flat.entries() {
            if name == "Transform" && sections.last().is_some_and(|s| s.contains("Transform")) {
                sections.push(ParameterMap::new());
            }
            if sections.is_empty() {
                if name != "Transform" {
                    return Err(ElastixError::InvalidParameter {
                        parameter: name.to_string(),
                        reason: "entry appears before the first (Transform ...) entry of a transform map".to_string(),
                    });
                }
                sections.push(ParameterMap::new());
            }
            sections
                .last_mut()
                .expect("a section exists")
                .push(name, values.to_vec());
        }
        Ok(Self { sections })
    }

    /// Serialize all sections in elastix syntax, separated by blank
    /// lines. `parse(&map.to_elastix_string())` returns an equal map.
    #[must_use]
    pub fn to_elastix_string(&self) -> String {
        self.sections
            .iter()
            .map(ParameterMap::to_elastix_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Whether the chain is empty (the identity transform).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }
}

/// Boilerplate every emitted section carries, mirroring elastix's
/// `TransformParameters.txt`: frame declarations plus the resampling
/// trio copied from the registration map that produced the section
/// (so the output map is directly applicable by transformix).
fn boilerplate(section: &mut ParameterMap, source: &ParameterMap) {
    section.set(
        "InitialTransformParametersFileName",
        vec!["NoInitialTransform".into()],
    );
    section.set("FixedImageDimension", vec![3.0.into()]);
    section.set("MovingImageDimension", vec![3.0.into()]);
    section.set("FixedInternalImagePixelType", vec!["float".into()]);
    section.set("MovingInternalImagePixelType", vec!["float".into()]);
    section.set("UseDirectionCosines", vec!["true".into()]);
    section.set("HowToCombineTransforms", vec!["Compose".into()]);
    match source.get("ResampleInterpolator") {
        Some(values) => section.set("ResampleInterpolator", values.to_vec()),
        None => section.set(
            "ResampleInterpolator",
            vec!["FinalLinearInterpolator".into()],
        ),
    }
    for name in ["FinalBSplineInterpolationOrder", "DefaultPixelValue"] {
        if let Some(values) = source.get(name) {
            section.set(name, values.to_vec());
        }
    }
}

/// Build the output section for an affine-family stage from the
/// engine's result matrix, expressing the translation about the fixed
/// image's centre, as elastix writes it.
pub(super) fn affine_section_from_matrix(
    name: &str,
    matrix: &AffineTransform,
    fixed_shape: [usize; 3],
    source: &ParameterMap,
) -> ParameterMap {
    let m = matrix.0;
    let a = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
    let t_prime = [m[3], m[7], m[11]];
    let center = [
        (fixed_shape[2] - 1) as f64 / 2.0,
        (fixed_shape[1] - 1) as f64 / 2.0,
        (fixed_shape[0] - 1) as f64 / 2.0,
    ];
    // Stored translation about the centre: t = t' + A·c − c.
    let t = [
        t_prime[0] + a[0][0] * center[0] + a[0][1] * center[1] + a[0][2] * center[2] - center[0],
        t_prime[1] + a[1][0] * center[0] + a[1][1] * center[1] + a[1][2] * center[2] - center[1],
        t_prime[2] + a[2][0] * center[0] + a[2][1] * center[1] + a[2][2] * center[2] - center[2],
    ];
    match name {
        "TranslationTransform" => affine_family_section(name, &t_prime, None, source),
        "EulerTransform" => {
            let (ax, ay, az) = euler_angles(&a);
            affine_family_section(name, &[ax, ay, az, t[0], t[1], t[2]], Some(center), source)
        }
        _ => {
            let mut params = Vec::with_capacity(12);
            for row in a {
                params.extend(row);
            }
            params.extend(t);
            affine_family_section(name, &params, Some(center), source)
        }
    }
}

/// Extract ITK Euler angles (`M = Rz · Ry · Rx`) from a rotation matrix.
fn euler_angles(a: &[[f64; 3]; 3]) -> (f64, f64, f64) {
    let ay = (-a[2][0]).clamp(-1.0, 1.0).asin();
    let ax = a[2][1].atan2(a[2][2]);
    let az = a[1][0].atan2(a[0][0]);
    (ax, ay, az)
}

/// Build an affine-family section (`AffineTransform`, `EulerTransform`,
/// or `TranslationTransform`) from elastix-order parameters.
pub(super) fn affine_family_section(
    transform_name: &str,
    parameters: &[f64],
    center: Option<[f64; 3]>,
    source: &ParameterMap,
) -> ParameterMap {
    let mut section = ParameterMap::with_capacity(14);
    section.set("Transform", vec![transform_name.into()]);
    section.set(
        "TransformParameters",
        parameters
            .iter()
            .copied()
            .map(ParameterValue::from)
            .collect(),
    );
    boilerplate(&mut section, source);
    if let Some(center) = center {
        section.set(
            "CenterOfRotationPoint",
            center.iter().copied().map(ParameterValue::from).collect(),
        );
    }
    section
}

/// Build a B-spline section. `cp_blocks_xyz` are the control-point
/// displacements in elastix block order (x block, y block, z block;
/// grid points ordered with x fastest); grid geometry is in index
/// coordinates with elastix's `(x, y, z)` axis order.
pub(super) fn bspline_section<T: Into<f64>>(
    cp_blocks_xyz: [Vec<T>; 3],
    grid_size_xyz: [usize; 3],
    grid_spacing_xyz: [f64; 3],
    grid_origin_xyz: [f64; 3],
    source: &ParameterMap,
) -> ParameterMap {
    let mut section = ParameterMap::with_capacity(19);
    section.set("Transform", vec!["BSplineTransform".into()]);
    let mut parameters = Vec::with_capacity(cp_blocks_xyz.iter().map(Vec::len).sum());
    for block in cp_blocks_xyz {
        parameters.extend(block.into_iter().map(|v| ParameterValue::Number(v.into())));
    }
    section.set("TransformParameters", parameters);
    boilerplate(&mut section, source);
    section.set(
        "GridSize",
        grid_size_xyz
            .iter()
            .map(|&v| ParameterValue::from(v as f64))
            .collect(),
    );
    section.set("GridIndex", vec![0.0.into(), 0.0.into(), 0.0.into()]);
    section.set(
        "GridSpacing",
        grid_spacing_xyz
            .iter()
            .copied()
            .map(ParameterValue::from)
            .collect(),
    );
    section.set(
        "GridOrigin",
        grid_origin_xyz
            .iter()
            .copied()
            .map(ParameterValue::from)
            .collect(),
    );
    section.set(
        "GridDirection",
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            .iter()
            .copied()
            .map(ParameterValue::from)
            .collect(),
    );
    section.set("BSplineTransformSplineOrder", vec![3.0.into()]);
    section
}
