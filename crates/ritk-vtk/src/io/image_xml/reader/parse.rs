//! VTI reader core: `read_vti_image_data`, `parse_vti`, `parse_vti_bytes`.
//!
//! One parser serves every VTI payload layout (inline ASCII, inline base64,
//! appended raw or base64, optionally zlib-compressed, any element type and
//! byte order) through the shared [`XmlDocument`] DataArray decoder.

use super::xml_helpers::{
    attr_val, find_section, find_tag, parse_floats, parse_i64s, DEFAULT_ORIGIN_STR,
    DEFAULT_SPACING_STR,
};
use crate::domain::vtk_data_object::VtkImageData;
use crate::io::xml_data_array::XmlDocument;
use anyhow::{bail, Context, Result};
use std::path::Path;

/// Tolerance for treating an `<ImageData Direction>` matrix as identity.
const DIRECTION_IDENTITY_TOLERANCE: f64 = 1e-6;

/// Read a VTI XML file from disk into a [`VtkImageData`].
///
/// Accepts every VTK XML ImageData payload layout (see [`parse_vti_bytes`]).
pub fn read_vti_image_data<P: AsRef<Path>>(path: P) -> Result<VtkImageData> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("cannot open VTI: {}", path.as_ref().display()))?;
    parse_vti_bytes(&bytes)
}

/// Parse a VTI XML string into a [`VtkImageData`].
#[cfg(test)]
pub(crate) fn parse_vti(input: &str) -> Result<VtkImageData> {
    parse_vti_bytes(input.as_bytes())
}

/// Parse a VTI document of any payload layout into a [`VtkImageData`].
///
/// Reads `byte_order`, `header_type` and `compressor` from `<VTKFile>`,
/// `type`/`format`/`offset` from each `<DataArray>` and `encoding` from
/// `<AppendedData>`. Every attribute array must hold one tuple per point
/// (PointData) or cell (CellData).
///
/// # Errors
/// Returns `Err` when the document is malformed, an array uses an
/// unsupported type, encoding or compressor, an array length disagrees with
/// the extent, or `<ImageData Direction>` is not the identity: the
/// [`VtkImageData`] carrier has no orientation, so an oblique grid cannot be
/// represented without silently dropping its geometry.
pub(crate) fn parse_vti_bytes(data: &[u8]) -> Result<VtkImageData> {
    let doc = XmlDocument::parse(data)?;
    let input = doc.xml;

    // ── ImageData opening tag ────────────────────────────────────────────────
    let image_tag = find_tag(input, "ImageData")
        .ok_or_else(|| anyhow::anyhow!("missing <ImageData> tag in VTI document"))?;

    let extent_str = attr_val(&image_tag, "WholeExtent")
        .ok_or_else(|| anyhow::anyhow!("missing WholeExtent attribute in <ImageData> tag"))?;
    let extent_vals = parse_i64s(&extent_str);
    if extent_vals.len() < 6 {
        bail!(
            "WholeExtent must contain 6 integers, got {}",
            extent_vals.len()
        );
    }
    let mut whole_extent = [0i64; 6];
    whole_extent.copy_from_slice(&extent_vals[..6]);

    let origin_str =
        attr_val(&image_tag, "Origin").unwrap_or_else(|| DEFAULT_ORIGIN_STR.to_string());
    let origin_vals: Vec<f64> = parse_floats(&origin_str);
    let mut origin = [0.0f64; 3];
    for (i, dst) in origin.iter_mut().enumerate() {
        *dst = origin_vals.get(i).copied().unwrap_or(0.0);
    }

    let spacing_str =
        attr_val(&image_tag, "Spacing").unwrap_or_else(|| DEFAULT_SPACING_STR.to_string());
    let spacing_vals: Vec<f64> = parse_floats(&spacing_str);
    let mut spacing = [1.0f64; 3];
    for (i, dst) in spacing.iter_mut().enumerate() {
        *dst = spacing_vals.get(i).copied().unwrap_or(1.0);
    }

    if let Some(direction) = attr_val(&image_tag, "Direction") {
        check_identity_direction(&direction)?;
    }

    // ── Piece tag (required) ─────────────────────────────────────────────────
    let _piece = find_tag(input, "Piece")
        .ok_or_else(|| anyhow::anyhow!("missing <Piece> tag in VTI document"))?;

    let mut image = VtkImageData {
        whole_extent,
        origin,
        spacing,
        ..VtkImageData::default()
    };
    // Validate the extent before using it to size the attribute checks.
    image.validate().map_err(|e| anyhow::anyhow!("{e}"))?;

    // ── Attribute sections (optional) ────────────────────────────────────────
    image.point_data = find_section(input, "PointData")
        .map(|sec| doc.decode_attrs(&sec, Some(image.n_points())))
        .transpose()
        .context("VTI PointData")?
        .unwrap_or_default();
    image.cell_data = find_section(input, "CellData")
        .map(|sec| doc.decode_attrs(&sec, Some(image.n_cells())))
        .transpose()
        .context("VTI CellData")?
        .unwrap_or_default();

    image.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(image)
}

/// Accept an `<ImageData Direction>` only when it is the 3×3 identity.
fn check_identity_direction(text: &str) -> Result<()> {
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|t| {
            t.parse::<f64>()
                .with_context(|| format!("bad Direction value '{t}'"))
        })
        .collect::<Result<_>>()?;
    if values.len() != 9 {
        bail!(
            "ImageData Direction must hold 9 values, got {}",
            values.len()
        );
    }
    let identity = values.iter().enumerate().all(|(i, &v)| {
        let expected = if i % 4 == 0 { 1.0 } else { 0.0 };
        (v - expected).abs() <= DIRECTION_IDENTITY_TOLERANCE
    });
    if !identity {
        bail!(
            "ImageData Direction '{text}' is not the identity; VtkImageData carries no \
             orientation, so an oblique grid would be silently axis-aligned"
        );
    }
    Ok(())
}
