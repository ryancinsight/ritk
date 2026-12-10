//! Vendor-specific DICOM private-block extraction for diffusion metadata.
//!
//! When standard DICOM tags `(0018,9087)` Diffusion b-value and `(0018,9089)`
//! Diffusion Gradient Orientation are absent, this module attempts to extract
//! the equivalent metadata from manufacturer-specific private blocks.
//!
//! Currently supported:
//!
//! * **Siemens CSA header** — binary blob in `(0029,1020)` (series) or
//!   `(0029,1010)` (image).  Keys `B_value` and `DiffusionGradientDirection`
//!   are extracted with the same semantics as the standard tags.
//!
//! # Extension
//!
//! GE and Philips private groups are recognised as present but return
//! `Ok(None)`.  Adding a new vendor requires:
//!
//! 1. A private element lookup (via [`crate::attribute::DicomAttributeRead::optional_bytes`]).
//! 2. A format-specific decoder in this module.
//! 3. A new arm in [`try_vendor_pair`].

use anyhow::{bail, Context, Result};
use ritk_spatial::Vector;

use crate::attribute::{DicomAttributeRead, DicomTag};

/// DICOM private element carrying the Siemens CSA series header.
///
/// Private creator: `SIEMENS CSA HEADER` in `(0029,1008)`.
const SIEMENS_CSA_SERIES: DicomTag = DicomTag::new(0x0029, 0x1020);

/// Fallback Siemens CSA element at the image level.
const SIEMENS_CSA_IMAGE: DicomTag = DicomTag::new(0x0029, 0x1010);

// ── Public entry point ───────────────────────────────────────────────────

/// Attempt to extract a diffusion (b-value, gradient-direction) pair from
/// vendor private blocks when the standard top-level elements are absent.
///
/// Returns `Ok(None)` when no recognised vendor metadata is present.
pub(super) fn try_vendor_pair(
    object: &impl DicomAttributeRead,
) -> Result<Option<(f64, Vector<3>)>> {
    if let Some(pair) = try_siemens_csa(object)? {
        return Ok(Some(pair));
    }
    // GE and Philips are recognised as present but not yet decoded.
    // Add new arm here when a vendor decoder is implemented.
    Ok(None)
}

// ── Siemens CSA binary header ────────────────────────────────────────────

/// Siemens SV10 CSA magic bytes.
const CSA_SV10_MAGIC: &[u8; 4] = b"SV10";

/// A single key-value pair parsed from a CSA element table.
///
/// `items` holds the first `vm` item payloads (the remaining items of a CSA2
/// tag are zero-length placeholders), each one ASCII string borrowed from
/// the blob.
#[derive(Debug)]
struct CsaEntry<'a> {
    name: String,
    items: Vec<&'a [u8]>,
}

/// Read diffusion metadata from a Siemens CSA binary header.
///
/// Tries `(0029,1020)` (series level) first, then `(0029,1010)`
/// (image level). Only the CSA2 (`SV10`) layout is decoded; a blob in
/// another layout is skipped, and a malformed `SV10` blob is an error.
fn try_siemens_csa(object: &impl DicomAttributeRead) -> Result<Option<(f64, Vector<3>)>> {
    for (tag, level) in [(SIEMENS_CSA_SERIES, "series"), (SIEMENS_CSA_IMAGE, "image")] {
        let Some(blob) = object.optional_bytes(tag, "Siemens CSA header")? else {
            continue;
        };
        if let Some(pair) = parse_csa_blob(&blob)
            .with_context(|| format!("malformed Siemens CSA {level} header {tag:?}"))?
        {
            return Ok(Some(pair));
        }
    }
    Ok(None)
}

/// Parse a complete CSA binary blob into a diffusion pair.
///
/// Returns `Ok(None)` for a blob that is not `SV10` or carries no diffusion
/// keys, and an error for a malformed `SV10` blob or unparsable values.
fn parse_csa_blob(blob: &[u8]) -> Result<Option<(f64, Vector<3>)>> {
    if blob.len() < 4 || &blob[..4] != CSA_SV10_MAGIC {
        return Ok(None);
    }
    let entries = parse_csa_entries(blob)?;
    let values = |name: &str| -> Result<Option<Vec<f64>>> {
        entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| decode_csa_numbers(&e.items).with_context(|| format!("CSA {name}")))
            .transpose()
    };

    let b_value = match values("B_value")?.as_deref() {
        None | Some([]) => None,
        Some([b]) => Some(*b),
        Some(other) => bail!("CSA B_value has {} values, expected 1", other.len()),
    };
    let direction = match values("DiffusionGradientDirection")?.as_deref() {
        None | Some([]) => None,
        Some([x, y, z]) => Some([*x, *y, *z]),
        Some(other) => bail!(
            "CSA DiffusionGradientDirection has {} values, expected 3",
            other.len()
        ),
    };

    Ok(match (b_value, direction) {
        (Some(b), Some(dir)) => Some((b, Vector::new(dir))),
        // b=0 with no explicit direction is a valid b0 volume.
        (Some(b), None) if b == 0.0 => Some((b, Vector::new([0.0, 0.0, 0.0]))),
        _ => None,
    })
}

// ── CSA binary parser ────────────────────────────────────────────────────

/// Read a little-endian `i32` field at `offset`.
fn csa_signed_field(blob: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(
        blob[offset..offset + 4]
            .try_into()
            .expect("fixed-width byte field"),
    )
}

/// Parse all key-value entries from a Siemens CSA2 (`SV10`) binary blob.
///
/// Layout (nibabel `nicom/csareader.py`, dcm2niix): a 16-byte header
/// (`"SV10"`, 4 unused bytes, `n_tags: u32`, `77: u32`); per tag an 84-byte
/// header (`name[64]`, `vm`, `vr[4]`, `syngodt`, `n_items`, `xx`); per item a
/// 16-byte header of four `i32` with the payload length in the second, then
/// the payload padded to a multiple of 4 bytes.
fn parse_csa_entries(blob: &[u8]) -> Result<Vec<CsaEntry<'_>>> {
    if blob.len() < 16 || &blob[..4] != CSA_SV10_MAGIC {
        bail!("CSA header does not start with SV10 magic");
    }

    let n_tags = usize::try_from(u32::from_le_bytes(
        blob[8..12].try_into().expect("fixed-width byte field"),
    ))
    .context("CSA tag count does not fit in memory")?;
    // Sanity: a DICOM element is ≤ 4 GB, so n_tags must be reasonable.
    if n_tags == 0 {
        bail!("CSA header declares zero tags — malformed");
    }
    if n_tags > 10_000 {
        bail!("CSA header declares {n_tags} tags — unreasonable");
    }

    // Tag headers start at byte offset 16.
    let mut offset: usize = 16;
    let mut entries = Vec::with_capacity(n_tags);

    for _tag_index in 0..n_tags {
        if offset + 84 > blob.len() {
            bail!(
                "CSA tag header at offset {offset} extends past blob end ({})",
                blob.len()
            );
        }

        // Name — first 64 bytes, null-terminated.
        let name_bytes = &blob[offset..offset + 64];
        let name_len = name_bytes.iter().position(|&b| b == 0).unwrap_or(64);
        let name = String::from_utf8_lossy(&name_bytes[..name_len]).into_owned();

        let vm = usize::try_from(csa_signed_field(blob, offset + 64)).unwrap_or(0);
        let n_items = usize::try_from(u32::from_le_bytes(
            blob[offset + 76..offset + 80]
                .try_into()
                .expect("fixed-width byte field"),
        ))
        .context("CSA item count does not fit in memory")?;
        if n_items > blob.len() / 16 {
            bail!("CSA tag {name:?} declares {n_items} items — more than the blob can hold");
        }
        offset += 84;

        let mut items = Vec::with_capacity(vm.min(n_items));
        for item_index in 0..n_items {
            if offset + 16 > blob.len() {
                bail!("CSA item header at offset {offset} extends past blob end");
            }
            // CSA2 item header: x0, x1, x2, x3; the payload length is x1.
            let item_len = usize::try_from(csa_signed_field(blob, offset + 4))
                .context("CSA item length is negative")?;
            offset += 16;

            if item_len > blob.len() - offset {
                bail!("CSA item data of {item_len} bytes at offset {offset} extends past blob end");
            }
            if item_index < vm {
                items.push(&blob[offset..offset + item_len]);
            }
            offset += item_len;

            // Align to 4-byte boundary.
            let remainder = offset % 4;
            if remainder != 0 {
                offset = (offset + 4 - remainder).min(blob.len());
            }
        }

        // Only keep entries we actually need.
        if name == "B_value" || name == "DiffusionGradientDirection" {
            entries.push(CsaEntry { name, items });
        }
    }

    Ok(entries)
}

// ── Value decoders ───────────────────────────────────────────────────────

/// Decode CSA items as ASCII decimals (NUL- and space-trimmed). Empty items
/// are skipped; a non-numeric item is an error.
fn decode_csa_numbers(items: &[&[u8]]) -> Result<Vec<f64>> {
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        let text = std::str::from_utf8(item).context("CSA item is not ASCII")?;
        let trimmed = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
        if trimmed.is_empty() {
            continue;
        }
        let value: f64 = trimmed
            .parse()
            .with_context(|| format!("CSA item {trimmed:?} is not a decimal number"))?;
        anyhow::ensure!(value.is_finite(), "CSA item {trimmed:?} is not finite");
        values.push(value);
    }
    Ok(values)
}

#[cfg(test)]
mod tests;
