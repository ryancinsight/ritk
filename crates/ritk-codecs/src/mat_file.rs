//! MATLAB MAT-file codec for named real numeric arrays.
//!
//! Neuroimaging sidecars and transform files use MATLAB's binary container:
//! SPM and nibabel keep an Analyze pair's voxel-to-world affine in a `.mat`
//! beside it, and ITK's `MatlabTransformIO` stores transforms the same way.
//! Those consumers need named real matrices only, so this codec carries
//! exactly that and nothing of MATLAB's object model.
//!
//! # Level 4
//!
//! A Level 4 file (MATLAB v4, the layout `scipy.io.savemat(format='4')`
//! writes) is a sequence of variables, each a 20-byte header of five `i32`
//! values followed by the name and the data:
//!
//! | Field    | Meaning                                                        |
//! |----------|----------------------------------------------------------------|
//! | `type`   | `M·1000 + O·100 + P·10 + T`: byte order, zero, precision, class |
//! | `mrows`  | Row count                                                      |
//! | `ncols`  | Column count                                                   |
//! | `imagf`  | 1 when an imaginary part follows the real part                 |
//! | `namlen` | Name length in bytes, including its NUL terminator             |
//!
//! `M` is 0 for IEEE little-endian and 1 for IEEE big-endian, and the header
//! itself is stored in that order. `P` selects the element type (0 `f64`,
//! 1 `f32`, 2 `i32`, 3 `i16`, 4 `u16`, 5 `u8`) and `T` the class (0 full
//! numeric, 1 text, 2 sparse). Data follows column-major. [`write_mat4`]
//! writes full `f64` matrices; Level 4 has no compression, so a written file
//! can be gzipped as a whole, which is why nibabel writes SPM sidecars in it.
//!
//! # Level 5
//!
//! A Level 5 file (MATLAB v5 to v7, `save -v6`, SPM's default `mat.format`)
//! starts with a 128-byte header whose last four bytes hold the version
//! (`0x0100`) and the endian indicator `IM` (little-endian) or `MI`
//! (big-endian), followed by tagged data elements. [`read_mat`] reads each
//! `miMATRIX` element of a numeric class into a [`MatArray`], whatever integer
//! or floating storage type MATLAB chose for its values. A compressed
//! (`miCOMPRESSED`, MATLAB v7's default) element is inflated as zlib and its
//! elements read the same way, as scipy's `loadmat` does; all of a file's
//! compressed elements together may inflate to at most 64 MiB. A v7.3 file is
//! an HDF5 container and is reported as unsupported.
//!
//! # What is read
//!
//! [`read_mat`] returns every real, full, numeric variable, converted to
//! `f64`. Text, sparse, logical, complex, cell, structure and object
//! variables are skipped, the way a consumer that looks variables up by name
//! would ignore them. Every size is checked against the bytes present before
//! anything is allocated, so a malformed or hostile file is an error and never
//! a panic or an oversized allocation.

use consus_core::{read_integer, write_integer, EndianScalar};
use thiserror::Error;

use crate::sample::consus_byte_order;
use crate::ByteOrder;

mod level4;
mod level5;

/// A named, real, column-major numeric array.
#[derive(Clone, Debug, PartialEq)]
pub struct MatArray {
    name: String,
    dims: Vec<usize>,
    values: Vec<f64>,
}

impl MatArray {
    /// A two-dimensional `rows × cols` matrix of column-major `values`.
    ///
    /// # Errors
    ///
    /// Returns [`MatFileError::InvalidArray`] when `name` is not a MATLAB
    /// identifier (an ASCII letter, then ASCII letters, digits or `_`) or
    /// `values` does not hold `rows · cols` elements.
    pub fn matrix(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        values: Vec<f64>,
    ) -> Result<Self, MatFileError> {
        let name = name.into();
        if !is_matlab_identifier(&name) {
            return Err(MatFileError::InvalidArray {
                reason: format!("{name:?} is not a MATLAB variable name"),
            });
        }
        Self::from_parts(name, vec![rows, cols], values).ok_or_else(|| MatFileError::InvalidArray {
            reason: format!("a {rows} x {cols} matrix needs {rows} x {cols} values"),
        })
    }

    /// Builds an array read from a file, whose name is taken as stored.
    fn from_parts(name: String, dims: Vec<usize>, values: Vec<f64>) -> Option<Self> {
        let count = element_count(&dims)?;
        (count == values.len() && dims.len() >= 2).then_some(Self { name, dims, values })
    }

    /// The variable name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The extent of every dimension; at least two.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The elements in column-major order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The element at `(row, col)` of the first two-dimensional page, the
    /// matrix MATLAB's `A(:, :, 1)` selects.
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        let rows = self.dims[0];
        if row >= rows || col >= self.dims[1] {
            return None;
        }
        self.values.get(col * rows + row).copied()
    }
}

/// Why a MAT-file could not be read or written.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatFileError {
    /// The file ends inside a header or a data block.
    #[error("MAT-file is truncated: the {what} at byte {offset} needs {needed} bytes")]
    Truncated {
        /// The structure being read.
        what: &'static str,
        /// Byte offset of that structure.
        offset: usize,
        /// Bytes the structure needs from `offset`.
        needed: usize,
    },
    /// A field holds a value the format does not define.
    #[error("malformed MAT-file at byte {offset}: {reason}")]
    Malformed {
        /// Byte offset of the field.
        offset: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// The file uses a defined feature this codec does not read.
    #[error("unsupported MAT-file content at byte {offset}: {reason}")]
    Unsupported {
        /// Byte offset of the feature.
        offset: usize,
        /// The feature.
        reason: String,
    },
    /// An array cannot be represented in the requested file.
    #[error("invalid MAT array: {reason}")]
    InvalidArray {
        /// Why it cannot be represented.
        reason: String,
    },
}

/// Encodes `arrays` as a Level 4 MAT-file in `byte_order`.
///
/// Each array is written as a full `f64` matrix (`P = 0`, `T = 0`), in the
/// order given, exactly as `scipy.io.savemat(..., format='4')` does.
///
/// # Errors
///
/// Returns [`MatFileError::InvalidArray`] for an array that is not
/// two-dimensional or whose row count, column count or name length exceeds
/// the header's `i32` fields.
pub fn write_mat4(arrays: &[MatArray], byte_order: ByteOrder) -> Result<Vec<u8>, MatFileError> {
    let order = consus_byte_order(byte_order);
    let machine = match byte_order {
        ByteOrder::LeastSignificantByteFirst => 0,
        ByteOrder::MostSignificantByteFirst => 1000,
    };
    let mut out = Vec::new();
    for array in arrays {
        let &[rows, cols] = array.dims() else {
            return Err(MatFileError::InvalidArray {
                reason: format!(
                    "{} has {} dimensions; Level 4 stores matrices only",
                    array.name,
                    array.dims.len()
                ),
            });
        };
        let header_field = |value: usize, field: &str| {
            i32::try_from(value).map_err(|_| MatFileError::InvalidArray {
                reason: format!(
                    "{} {field} {value} exceeds the Level 4 i32 field",
                    array.name
                ),
            })
        };
        let header = [
            machine,
            header_field(rows, "row count")?,
            header_field(cols, "column count")?,
            0,
            header_field(array.name.len() + 1, "name length")?,
        ];
        for field in header {
            push_scalar(&mut out, field, order);
        }
        out.extend_from_slice(array.name.as_bytes());
        out.push(0);
        for &value in &array.values {
            push_scalar(&mut out, value, order);
        }
    }
    Ok(out)
}

/// Decodes every real, full, numeric variable of a Level 4 or Level 5
/// MAT-file.
///
/// The level is told apart as `scipy.io.loadmat` does: a Level 4 file's first
/// `type` field is below 5000, so one of its first four bytes is zero, while a
/// Level 5 file starts with descriptive text. An empty input holds no
/// variables.
///
/// # Errors
///
/// Returns [`MatFileError`] when the bytes are truncated or malformed, or use
/// VAX or Cray number formats, compression or the v7.3 HDF5 container.
pub fn read_mat(bytes: &[u8]) -> Result<Vec<MatArray>, MatFileError> {
    match bytes.get(..4) {
        None if bytes.is_empty() => Ok(Vec::new()),
        None => Err(truncated("file header", 0, 4)),
        Some(lead) if lead.contains(&0) => level4::read(bytes),
        Some(_) => level5::read(bytes),
    }
}

/// Reads a scalar from a chunk already sized to its width.
fn scalar<T: EndianScalar>(bytes: &[u8], order: consus_core::ByteOrder) -> T {
    read_integer(bytes, order).expect("invariant: chunks are sized to the scalar width")
}

fn push_scalar<T: EndianScalar>(out: &mut Vec<u8>, value: T, order: consus_core::ByteOrder) {
    let start = out.len();
    out.resize(start + T::BYTE_WIDTH, 0);
    write_integer(&mut out[start..], value, order).expect("invariant: the buffer was extended");
}

/// The `len` bytes at `start`, or a truncation error naming `what`.
fn slice<'a>(
    bytes: &'a [u8],
    start: usize,
    len: usize,
    what: &'static str,
) -> Result<&'a [u8], MatFileError> {
    start
        .checked_add(len)
        .and_then(|end| bytes.get(start..end))
        .ok_or_else(|| truncated(what, start, len))
}

const fn truncated(what: &'static str, offset: usize, needed: usize) -> MatFileError {
    MatFileError::Truncated {
        what,
        offset,
        needed,
    }
}

/// Product of `dims`, or `None` when it overflows `usize`.
fn element_count(dims: &[usize]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
}

/// Names are bytes; Latin-1 maps each to one `char`, as scipy decodes them.
fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| char::from(byte)).collect()
}

fn is_matlab_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests;
