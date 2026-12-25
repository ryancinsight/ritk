//! ITK Insight Transform File v1.0 (`.tfm`) writer (#1606).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use super::io::{CompositeTransform, TransformDescription};
use super::tfm::{check_finite, check_len, TfmError, TFM_HEADER};

impl CompositeTransform {
    /// Serialize this composite transform as an ITK `.tfm` v1.0 string.
    ///
    /// Supports 2-D and 3-D `Translation`, `Rigid`, and `Affine` transforms.
    /// Non-parametric transforms (`DisplacementField`, `BSpline`) return
    /// [`TfmError::UnsupportedTransform`].
    ///
    /// # Errors
    /// Returns [`TfmError`] on unsupported transforms, parameter count mismatch,
    /// or non-finite values.
    pub fn to_tfm_string(&self) -> Result<String, TfmError> {
        let d = self.dimensionality;
        if d != 2 && d != 3 {
            return Err(TfmError::UnsupportedTransform(format!(
                "{d}D transform (only 2D and 3D are supported)"
            )));
        }
        if self.transforms.is_empty() {
            return Err(TfmError::Empty);
        }

        let mut out = String::from(TFM_HEADER);
        out.push('\n');
        for (idx, desc) in self.transforms.iter().enumerate() {
            let _ = writeln!(out, "#Transform {idx}");
            match desc {
                TransformDescription::Translation { offset } => {
                    check_len("Translation", "Parameters", d, offset.len())?;
                    check_finite("Translation", "Parameters", offset)?;
                    let _ = writeln!(out, "Transform: TranslationTransform_double_{d}_{d}");
                    write_param_line(&mut out, "Parameters", offset);
                    writeln_zeros(&mut out, "FixedParameters", 0);
                }
                TransformDescription::Rigid {
                    rotation,
                    translation,
                } => {
                    check_len("Rigid", "Parameters", d * d, rotation.len())?;
                    check_len("Rigid", "Parameters", d, translation.len())?;
                    check_finite("Rigid", "Parameters", rotation)?;
                    check_finite("Rigid", "Parameters", translation)?;
                    let mut params = Vec::with_capacity(d * d + d);
                    params.extend_from_slice(rotation);
                    params.extend_from_slice(translation);
                    let _ = writeln!(out, "Transform: AffineTransform_double_{d}_{d}");
                    write_param_line(&mut out, "Parameters", &params);
                    writeln_zeros(&mut out, "FixedParameters", d);
                }
                TransformDescription::Affine { matrix } => {
                    let side = d + 1;
                    check_len("Affine", "Parameters", side * side, matrix.len())?;
                    check_finite("Affine", "Parameters", matrix)?;
                    let mut params = Vec::with_capacity(d * d + d);
                    for row in 0..d {
                        params.extend_from_slice(&matrix[row * side..row * side + d]);
                    }
                    for row in 0..d {
                        params.push(matrix[row * side + d]);
                    }
                    let _ = writeln!(out, "Transform: AffineTransform_double_{d}_{d}");
                    write_param_line(&mut out, "Parameters", &params);
                    writeln_zeros(&mut out, "FixedParameters", d);
                }
                TransformDescription::DisplacementField { .. } => {
                    return Err(TfmError::UnsupportedTransform(
                        "DisplacementField requires HDF5 (.h5 via consus-hdf5)".to_owned(),
                    ));
                }
                TransformDescription::BSpline { .. } => {
                    return Err(TfmError::UnsupportedTransform(
                        "BSpline requires HDF5 (.h5 via consus-hdf5)".to_owned(),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Write this composite transform to an ITK `.tfm` file on disk.
    ///
    /// # Errors
    /// Returns [`TfmError`] on serialization or I/O failure.
    pub fn write_tfm<P: AsRef<Path>>(&self, path: P) -> Result<(), TfmError> {
        let content = self.to_tfm_string()?;
        fs::write(path, content)?;
        Ok(())
    }
}

fn write_param_line(out: &mut String, key: &str, values: &[f64]) {
    let _ = write!(out, "{key}:");
    for v in values {
        let _ = write!(out, " {v}");
    }
    out.push('\n');
}

fn writeln_zeros(out: &mut String, key: &str, count: usize) {
    let _ = write!(out, "{key}:");
    for _ in 0..count {
        out.push_str(" 0");
    }
    out.push('\n');
}
