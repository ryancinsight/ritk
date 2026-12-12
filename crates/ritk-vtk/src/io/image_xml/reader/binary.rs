//! Binary-appended VTI reader entry points.
//!
//! Both delegate to the shared VTI parser, which handles every payload layout.

use super::parse::parse_vti_bytes;
use crate::domain::vtk_data_object::VtkImageData;
use anyhow::{Context, Result};
use std::path::Path;

/// Parse a binary-appended VTI byte buffer into a [`VtkImageData`].
///
/// # Format expected
/// VTK XML ImageData with an `<AppendedData>` section (`encoding="raw"` or
/// `"base64"`), as written by VTK, ParaView or pyvista. The `<VTKFile>`
/// `byte_order`, `header_type` and `compressor` attributes and each
/// `<DataArray type>` are honoured. Inline arrays in the same document are
/// decoded too.
///
/// # Errors
/// Returns `Err` if the document is malformed, if any DataArray
/// offset/length is out of range or disagrees with the extent, if a type,
/// encoding or compressor is unsupported, or if the grid's `Direction` is not
/// the identity.
pub fn read_vti_binary_appended_bytes(data: &[u8]) -> Result<VtkImageData> {
    parse_vti_bytes(data)
}

/// Read a binary-appended VTI XML file from disk into a [`VtkImageData`].
///
/// Reads the entire file into memory, then delegates to
/// [`read_vti_binary_appended_bytes`].
pub fn read_vti_binary_appended<P: AsRef<Path>>(path: P) -> Result<VtkImageData> {
    let bytes = std::fs::read(path.as_ref()).with_context(|| {
        format!(
            "cannot open binary-appended VTI: {}",
            path.as_ref().display()
        )
    })?;
    read_vti_binary_appended_bytes(&bytes)
}
