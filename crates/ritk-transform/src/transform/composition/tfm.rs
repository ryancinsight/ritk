//! ITK Insight Transform File v1.0 (`.tfm`) reader (#1606).
//!
//! Parses the plain-text ITK `.tfm` format:
//! ```text
//! #Insight Transform File V1.0
//! #Transform 0
//! Transform: AffineTransform_double_3_3
//! Parameters: m00 m01 m02 m10 m11 m12 m20 m21 m22 t0 t1 t2
//! FixedParameters: c0 c1 c2
//! ```
//!
//! For `AffineTransform` / `MatrixOffsetTransformBase` with center `c`, ITK
//! evaluates `x' = A (x - c) + t + c = A x + (t + c - A c)`. Reading folds
//! `t + c - A c` directly into the homogeneous `(D+1)×(D+1)` matrix stored by
//! [`TransformDescription::Affine`].
//!
//! Note: HDF5 (`.h5`) and MATLAB (`.mat`) transforms should be implemented via
//! `consus-hdf5` and `consus-mat` rather than duplicating container IO here.

use std::fs;
use std::io;
use std::path::Path;

use thiserror::Error;

use super::io::{CompositeTransform, TransformDescription};

pub(super) const TFM_HEADER: &str = "#Insight Transform File V1.0";

/// Errors produced when reading or writing ITK `.tfm` transform files.
#[derive(Debug, Error)]
pub enum TfmError {
    /// Underlying filesystem error.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// Missing or unrecognized `#Insight Transform File V1.0` header.
    #[error("invalid .tfm header: expected '{TFM_HEADER}'")]
    InvalidHeader,
    /// No `#Transform` blocks were present in the file.
    #[error(".tfm file contains no transforms")]
    Empty,
    /// Malformed line or invalid numeric value.
    #[error("parse error at line {line}: {message}")]
    Parse {
        /// 1-based line number.
        line: usize,
        /// Description of the failure.
        message: String,
    },
    /// Transform type is not representable in `.tfm` by this module.
    #[error("unsupported .tfm transform type: {0}")]
    UnsupportedTransform(String),
    /// Wrong number of `Parameters` or `FixedParameters`.
    #[error("transform '{name}' expected {expected} {field}, got {actual}")]
    ParameterCount {
        /// ITK transform type name.
        name: String,
        /// Field name (`Parameters` or `FixedParameters`).
        field: &'static str,
        /// Expected count.
        expected: usize,
        /// Actual count.
        actual: usize,
    },
    /// A parameter value was NaN or infinite.
    #[error("transform '{name}' contains non-finite value in {field}")]
    NonFinite {
        /// ITK transform type name.
        name: String,
        /// Field name (`Parameters` or `FixedParameters`).
        field: &'static str,
    },
    /// Multiple transforms in one file disagree on spatial dimensionality.
    #[error("dimensionality mismatch: expected {expected}D, got {actual}D for '{name}'")]
    DimensionalityMismatch {
        /// First transform's dimensionality.
        expected: usize,
        /// Conflicting transform's dimensionality.
        actual: usize,
        /// Conflicting transform type name.
        name: String,
    },
}

struct RawBlock {
    name: String,
    parameters: Vec<f64>,
    fixed_parameters: Vec<f64>,
}

impl CompositeTransform {
    /// Parse an ITK Insight Transform File v1.0 (`.tfm`) from a string.
    ///
    /// # Errors
    /// Returns [`TfmError`] on invalid headers, syntax errors, non-finite
    /// parameters, unsupported transform types, or inconsistent dimensionality.
    pub fn from_tfm_str(input: &str) -> Result<Self, TfmError> {
        let mut lines = input.lines().enumerate();
        let header = lines
            .find(|(_, line)| !line.trim().is_empty())
            .map(|(_, line)| line.trim());
        if header != Some(TFM_HEADER) {
            return Err(TfmError::InvalidHeader);
        }

        let mut blocks = Vec::new();
        let mut current: Option<RawBlock> = None;

        for (idx, raw_line) in lines {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with("#Transform") {
                if let Some(block) = current.take() {
                    blocks.push(block);
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let (key, value) = line.split_once(':').ok_or_else(|| TfmError::Parse {
                line: idx + 1,
                message: format!("expected 'Key: value', got '{line}'"),
            })?;
            let key = key.trim();
            let value = value.trim();
            match key {
                "Transform" => {
                    if let Some(block) = current.take() {
                        blocks.push(block);
                    }
                    current = Some(RawBlock {
                        name: value.to_owned(),
                        parameters: Vec::new(),
                        fixed_parameters: Vec::new(),
                    });
                }
                "Parameters" => {
                    let block = current.as_mut().ok_or_else(|| TfmError::Parse {
                        line: idx + 1,
                        message: "Parameters appeared before Transform".to_owned(),
                    })?;
                    block.parameters = parse_f64_list(value, idx + 1)?;
                }
                "FixedParameters" => {
                    let block = current.as_mut().ok_or_else(|| TfmError::Parse {
                        line: idx + 1,
                        message: "FixedParameters appeared before Transform".to_owned(),
                    })?;
                    block.fixed_parameters = parse_f64_list(value, idx + 1)?;
                }
                _ => {
                    return Err(TfmError::Parse {
                        line: idx + 1,
                        message: format!("unknown key '{key}'"),
                    });
                }
            }
        }
        if let Some(block) = current {
            blocks.push(block);
        }
        if blocks.is_empty() {
            return Err(TfmError::Empty);
        }

        let mut dimensionality = None;
        let mut transforms = Vec::with_capacity(blocks.len());
        for block in blocks {
            let (dim, desc) = parse_block(block)?;
            match dimensionality {
                None => dimensionality = Some(dim),
                Some(expected) if expected != dim => {
                    return Err(TfmError::DimensionalityMismatch {
                        expected,
                        actual: dim,
                        name: format!("{dim}D transform"),
                    });
                }
                Some(_) => {}
            }
            transforms.push(desc);
        }

        Ok(Self {
            dimensionality: dimensionality.unwrap_or(3),
            description: String::new(),
            transforms,
        })
    }

    /// Read a [`CompositeTransform`] from an ITK `.tfm` file on disk.
    ///
    /// # Errors
    /// Returns [`TfmError`] on I/O or parse failure.
    pub fn read_tfm<P: AsRef<Path>>(path: P) -> Result<Self, TfmError> {
        let content = fs::read_to_string(path)?;
        Self::from_tfm_str(&content)
    }
}

fn parse_block(block: RawBlock) -> Result<(usize, TransformDescription), TfmError> {
    let (base, dim) = parse_transform_header(&block.name)?;
    check_finite(&block.name, "Parameters", &block.parameters)?;
    check_finite(&block.name, "FixedParameters", &block.fixed_parameters)?;

    match base {
        "IdentityTransform" => Ok((
            dim,
            TransformDescription::Translation {
                offset: vec![0.0; dim],
            },
        )),
        "TranslationTransform" => {
            check_len(&block.name, "Parameters", dim, block.parameters.len())?;
            Ok((
                dim,
                TransformDescription::Translation {
                    offset: block.parameters,
                },
            ))
        }
        "AffineTransform" | "MatrixOffsetTransformBase" => {
            let expected_params = dim * dim + dim;
            check_len(
                &block.name,
                "Parameters",
                expected_params,
                block.parameters.len(),
            )?;
            if !block.fixed_parameters.is_empty() && block.fixed_parameters.len() != dim {
                return Err(TfmError::ParameterCount {
                    name: block.name,
                    field: "FixedParameters",
                    expected: dim,
                    actual: block.fixed_parameters.len(),
                });
            }
            let center = if block.fixed_parameters.is_empty() {
                vec![0.0; dim]
            } else {
                block.fixed_parameters
            };
            let linear = &block.parameters[..dim * dim];
            let translation = &block.parameters[dim * dim..];
            let side = dim + 1;
            let mut matrix = vec![0.0; side * side];
            for row in 0..dim {
                let mut ac = 0.0;
                for col in 0..dim {
                    let a_rc = linear[row * dim + col];
                    matrix[row * side + col] = a_rc;
                    ac += a_rc * center[col];
                }
                matrix[row * side + dim] = translation[row] + center[row] - ac;
            }
            matrix[dim * side + dim] = 1.0;
            Ok((dim, TransformDescription::Affine { matrix }))
        }
        _ => Err(TfmError::UnsupportedTransform(block.name)),
    }
}

fn parse_transform_header(name: &str) -> Result<(&str, usize), TfmError> {
    if let Some(rest) = name
        .strip_suffix("_double_3_3")
        .or_else(|| name.strip_suffix("_float_3_3"))
    {
        Ok((rest, 3))
    } else if let Some(rest) = name
        .strip_suffix("_double_2_2")
        .or_else(|| name.strip_suffix("_float_2_2"))
    {
        Ok((rest, 2))
    } else {
        Err(TfmError::UnsupportedTransform(name.to_owned()))
    }
}

fn parse_f64_list(value: &str, line: usize) -> Result<Vec<f64>, TfmError> {
    value
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>().map_err(|err| TfmError::Parse {
                line,
                message: format!("invalid float '{tok}': {err}"),
            })
        })
        .collect()
}

pub(super) fn check_len(
    name: &str,
    field: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), TfmError> {
    if actual != expected {
        return Err(TfmError::ParameterCount {
            name: name.to_owned(),
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

pub(super) fn check_finite(
    name: &str,
    field: &'static str,
    values: &[f64],
) -> Result<(), TfmError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(TfmError::NonFinite {
            name: name.to_owned(),
            field,
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests_tfm.rs"]
mod tests;
