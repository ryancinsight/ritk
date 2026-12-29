//! Python-exposed composite transform I/O (read/write JSON).

use crate::errors::{RitkPyError, RitkResult};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use ritk_transform::{ItkComposite, ItkDescription, TransformDescription, TransformStep};

// ── read_transform ────────────────────────────────────────────────────────────

/// Read a composite transform from a JSON file.
///
/// Returns a dict with keys `"dimensionality"`, `"description"`, `"transforms"`.
#[pyfunction]
pub fn read_transform(py: Python<'_>, path: &str) -> RitkResult<Py<PyAny>> {
    let composite = ItkComposite::load_json(path)
        .map_err(|e| RitkPyError::io(format!("Transform read error: {e}")))?;

    if !composite.validate_dimensionality().is_empty() {
        return Err(RitkPyError::io("inconsistent transform dimensions"));
    }
    let transforms_list = PyList::empty(py);
    for t in &composite.transforms {
        let d = PyDict::new(py);
        match t {
            TransformStep::Itk(layout) => {
                let (name, p, f) = match layout {
                    ItkDescription::Scale {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("scale", parameters, fixed_parameters),
                    ItkDescription::Similarity2D {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("similarity2d", parameters, fixed_parameters),
                    ItkDescription::Similarity3D {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("similarity3d", parameters, fixed_parameters),
                    ItkDescription::ScaleLogarithmic {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("scale_logarithmic", parameters, fixed_parameters),
                    ItkDescription::CenteredRigid2D {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("centered_rigid2d", parameters, fixed_parameters),
                    ItkDescription::CenteredEuler3D {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("centered_euler3d", parameters, fixed_parameters),
                    ItkDescription::CenteredAffine {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("centered_affine", parameters, fixed_parameters),
                    ItkDescription::ScaleSkewVersor3D {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("scale_skew_versor3d", parameters, fixed_parameters),
                    ItkDescription::ThinPlateSpline {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("thin_plate_spline", parameters, fixed_parameters),
                    ItkDescription::ElasticBodySpline {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("elastic_body_spline", parameters, fixed_parameters),
                    ItkDescription::VolumeSpline {
                        parameters,
                        fixed_parameters,
                        ..
                    } => ("volume_spline", parameters, fixed_parameters),
                };
                d.set_item("type", name)?;
                d.set_item("parameters", p)?;
                d.set_item("fixed_parameters", f)?;
            }
            TransformStep::Standard(step) => match step {
                TransformDescription::Translation { offset } => {
                    d.set_item("type", "translation")?;
                    d.set_item("offset", offset.clone())?;
                }
                TransformDescription::Rigid {
                    rotation,
                    translation,
                } => {
                    d.set_item("type", "rigid")?;
                    d.set_item("rotation", rotation.clone())?;
                    d.set_item("translation", translation.clone())?;
                }
                TransformDescription::Affine { matrix } => {
                    d.set_item("type", "affine")?;
                    d.set_item("matrix", matrix.clone())?;
                }
                TransformDescription::DisplacementField {
                    dims,
                    origin,
                    spacing,
                    components,
                } => {
                    d.set_item("type", "displacement_field")?;
                    d.set_item("dims", dims.clone())?;
                    d.set_item("origin", origin.clone())?;
                    d.set_item("spacing", spacing.clone())?;
                    d.set_item("components", components.clone())?;
                }
                TransformDescription::BSpline {
                    grid_dims,
                    grid_origin,
                    grid_spacing,
                    components,
                } => {
                    d.set_item("type", "bspline")?;
                    d.set_item("grid_dims", grid_dims.clone())?;
                    d.set_item("grid_origin", grid_origin.clone())?;
                    d.set_item("grid_spacing", grid_spacing.clone())?;
                    d.set_item("components", components.clone())?;
                }
            },
        }
        transforms_list.append(d)?;
    }

    let result = PyDict::new(py);
    result.set_item("dimensionality", composite.dimensionality)?;
    result.set_item("description", &composite.description)?;
    result.set_item("transforms", transforms_list)?;
    Ok(result.into_any().unbind())
}

// ── write_transform ───────────────────────────────────────────────────────────

/// Write a composite transform to a JSON file.
#[pyfunction]
#[pyo3(signature = (path, dimensionality, transforms, description=""))]
pub fn write_transform(
    py: Python<'_>,
    path: &str,
    dimensionality: usize,
    transforms: Vec<Py<PyAny>>,
    description: &str,
) -> RitkResult<()> {
    let mut composite = ItkComposite {
        dimensionality,
        description: description.to_owned(),
        transforms: Vec::with_capacity(transforms.len()),
    };

    for obj in &transforms {
        let dict = obj
            .bind(py)
            .cast::<PyDict>()
            .map_err(|_| RitkPyError::io("each transform must be a dict"))?;

        let type_str: String = dict
            .get_item("type")?
            .ok_or_else(|| RitkPyError::io("transform dict missing 'type' key"))?
            .extract()?;

        let values = |key: &str| -> RitkResult<Vec<f64>> {
            Ok(dict
                .get_item(key)?
                .ok_or_else(|| RitkPyError::io(format!("missing {key}")))?
                .extract()?)
        };
        let td = match type_str.as_str() {
            "scale" => TransformStep::Itk(ItkDescription::Scale {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "similarity2d" => TransformStep::Itk(ItkDescription::Similarity2D {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "similarity3d" => TransformStep::Itk(ItkDescription::Similarity3D {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "scale_logarithmic" => TransformStep::Itk(ItkDescription::ScaleLogarithmic {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "centered_rigid2d" => TransformStep::Itk(ItkDescription::CenteredRigid2D {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "centered_euler3d" => TransformStep::Itk(ItkDescription::CenteredEuler3D {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "centered_affine" => TransformStep::Itk(ItkDescription::CenteredAffine {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "scale_skew_versor3d" => TransformStep::Itk(ItkDescription::ScaleSkewVersor3D {
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "thin_plate_spline" => TransformStep::Itk(ItkDescription::ThinPlateSpline {
                dimension: dimensionality,
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "elastic_body_spline" => TransformStep::Itk(ItkDescription::ElasticBodySpline {
                dimension: dimensionality,
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),
            "volume_spline" => TransformStep::Itk(ItkDescription::VolumeSpline {
                dimension: dimensionality,
                parameters: values("parameters")?,
                fixed_parameters: values("fixed_parameters")?,
            }),

            standard => TransformStep::Standard(match standard {
                "translation" => {
                    let offset: Vec<f64> = dict
                        .get_item("offset")?
                        .ok_or_else(|| RitkPyError::io("translation missing 'offset'"))?
                        .extract()?;
                    TransformDescription::Translation { offset }
                }
                "rigid" => {
                    let rotation: Vec<f64> = dict
                        .get_item("rotation")?
                        .ok_or_else(|| RitkPyError::io("rigid missing 'rotation'"))?
                        .extract()?;
                    let translation: Vec<f64> = dict
                        .get_item("translation")?
                        .ok_or_else(|| RitkPyError::io("rigid missing 'translation'"))?
                        .extract()?;
                    TransformDescription::Rigid {
                        rotation,
                        translation,
                    }
                }
                "affine" => {
                    let matrix: Vec<f64> = dict
                        .get_item("matrix")?
                        .ok_or_else(|| RitkPyError::io("affine missing 'matrix'"))?
                        .extract()?;
                    TransformDescription::Affine { matrix }
                }
                "displacement_field" => {
                    let dims: Vec<usize> = dict
                        .get_item("dims")?
                        .ok_or_else(|| RitkPyError::io("displacement_field missing 'dims'"))?
                        .extract()?;
                    let origin: Vec<f64> = dict
                        .get_item("origin")?
                        .ok_or_else(|| RitkPyError::io("displacement_field missing 'origin'"))?
                        .extract()?;
                    let spacing: Vec<f64> = dict
                        .get_item("spacing")?
                        .ok_or_else(|| RitkPyError::io("displacement_field missing 'spacing'"))?
                        .extract()?;
                    let components: Vec<Vec<f64>> = dict
                        .get_item("components")?
                        .ok_or_else(|| RitkPyError::io("displacement_field missing 'components'"))?
                        .extract()?;
                    TransformDescription::DisplacementField {
                        dims,
                        origin,
                        spacing,
                        components,
                    }
                }
                "bspline" => {
                    let grid_dims: Vec<usize> = dict
                        .get_item("grid_dims")?
                        .ok_or_else(|| RitkPyError::io("bspline missing 'grid_dims'"))?
                        .extract()?;
                    let grid_origin: Vec<f64> = dict
                        .get_item("grid_origin")?
                        .ok_or_else(|| RitkPyError::io("bspline missing 'grid_origin'"))?
                        .extract()?;
                    let grid_spacing: Vec<f64> = dict
                        .get_item("grid_spacing")?
                        .ok_or_else(|| RitkPyError::io("bspline missing 'grid_spacing'"))?
                        .extract()?;
                    let components: Vec<Vec<f64>> = dict
                        .get_item("components")?
                        .ok_or_else(|| RitkPyError::io("bspline missing 'components'"))?
                        .extract()?;
                    TransformDescription::BSpline {
                        grid_dims,
                        grid_origin,
                        grid_spacing,
                        components,
                    }
                }
                other => {
                    return Err(RitkPyError::io(format!("unknown transform type '{other}'")));
                }
            }),
        };

        if td.implied_dimensionality() != Some(dimensionality) {
            return Err(RitkPyError::io("inconsistent transform dimensions"));
        }
        composite.transforms.push(td);
    }

    composite
        .save_json(path)
        .map_err(|e| RitkPyError::io(format!("Transform write error: {e}")))
}
