//! NIfTI header extensions: the optional blocks between the fixed header and
//! `vox_offset` (`nifti1_extension` in `nifti1.h`, unchanged in `nifti2.h`).
//!
//! On disk the fixed header is followed by a four-byte extender whose first
//! byte is nonzero when extensions follow. Each extension is `esize` (int32,
//! the block length including these eight bytes, a multiple of 16), `ecode`
//! (int32) and `esize - 8` bytes of `edata`. Both integers use the header's
//! byte order; `edata` is opaque.

use anyhow::{bail, Context, Result};
use consus_core::{read_integer, ByteOrder};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// Byte length of the extender flag after the fixed header.
pub(crate) const EXTENDER_LEN: usize = 4;
/// `esize` and `ecode`.
const BLOCK_HEADER_LEN: usize = 8;
/// Extension blocks are padded to this alignment (`nifti1.h`).
const BLOCK_ALIGN: usize = 16;
/// Bound descriptor storage independently of payload size: a one-GiB
/// document can otherwise declare over a hundred million empty blocks.
const MAX_DESCRIPTOR_BYTES: usize = 64 * 1024 * 1024;

/// One header extension, with its payload kept byte for byte.
///
/// Unknown codes are kept like known ones, as NiBabel and `nifti1_io.c` do.
#[derive(Default)]
pub struct NiftiExtension {
    /// `ecode`, the registered meaning of the payload (`NIFTI_ECODE_*`).
    pub code: i32,
    data: ExtensionData,
}

// A document owns one immutable stream. Standalone metadata owns just its
// payloads, never an entire image. Keep the range private so it cannot become
// invalid, and copy only the selected payload when editing or detaching.
enum ExtensionData {
    Owned(Vec<u8>),
    Shared {
        bytes: Arc<Vec<u8>>,
        range: Range<usize>,
    },
}

impl Default for ExtensionData {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl Clone for NiftiExtension {
    fn clone(&self) -> Self {
        Self::new(self.code, self.data().to_vec())
    }
}

impl fmt::Debug for NiftiExtension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NiftiExtension")
            .field("code", &self.code)
            .field("data", &self.data())
            .finish()
    }
}

impl PartialEq for NiftiExtension {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code && self.data() == other.data()
    }
}

impl Eq for NiftiExtension {}

impl Hash for NiftiExtension {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.code.hash(state);
        self.data().hash(state);
    }
}

impl NiftiExtension {
    /// `NIFTI_ECODE_IGNORE`.
    pub const IGNORE: i32 = 0;
    /// `NIFTI_ECODE_DICOM`: DICOM attributes.
    pub const DICOM: i32 = 2;
    /// `NIFTI_ECODE_AFNI`: AFNI XML attributes.
    pub const AFNI: i32 = 4;
    /// `NIFTI_ECODE_COMMENT`: plain ASCII text.
    pub const COMMENT: i32 = 6;
    /// `NIFTI_ECODE_XCEDE`: XCEDE metadata.
    pub const XCEDE: i32 = 8;
    /// `NIFTI_ECODE_CIFTI`: CIFTI-2 XML.
    pub const CIFTI: i32 = 32;

    /// Creates an extension with the given code and payload.
    #[must_use]
    pub const fn new(code: i32, data: Vec<u8>) -> Self {
        Self {
            code,
            data: ExtensionData::Owned(data),
        }
    }

    /// Exact `edata` bytes, including any padding present in the input.
    /// A document exposes a view into its original bytes without copying.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        match &self.data {
            ExtensionData::Owned(data) => data,
            ExtensionData::Shared { bytes, range } => &bytes[range.clone()],
        }
    }

    /// Edit or resize the payload, detaching only this extension if needed.
    /// The original document and other extensions are never modified.
    pub fn data_mut(&mut self) -> &mut Vec<u8> {
        if matches!(&self.data, ExtensionData::Shared { .. }) {
            self.data = ExtensionData::Owned(self.data().to_vec());
        }
        match &mut self.data {
            ExtensionData::Owned(data) => data,
            ExtensionData::Shared { .. } => unreachable!("detached extension"),
        }
    }

    /// Replace the payload without copying the old data.
    pub fn replace_data(&mut self, data: Vec<u8>) {
        self.data = ExtensionData::Owned(data);
    }

    // Only use this for a clone that remains part of a document or a
    // short-lived writer header. Public Clone intentionally detaches.
    pub(crate) fn clone_shared(&self) -> Self {
        match &self.data {
            ExtensionData::Owned(_) => self.clone(),
            ExtensionData::Shared { bytes, range } => Self {
                code: self.code,
                data: ExtensionData::Shared {
                    bytes: Arc::clone(bytes),
                    range: range.clone(),
                },
            },
        }
    }

    /// `esize` of this block once padded to 16 bytes.
    fn encoded_len(&self) -> Result<usize> {
        let unpadded = self
            .data()
            .len()
            .checked_add(BLOCK_HEADER_LEN)
            .context("NIfTI extension size overflows usize")?;
        let padded = unpadded
            .checked_next_multiple_of(BLOCK_ALIGN)
            .context("NIfTI extension size overflows usize")?;
        i32::try_from(padded).context("NIfTI extension exceeds the int32 esize field")?;
        Ok(padded)
    }
}

/// Bytes from the end of the fixed header to the first sample: the extender
/// flag and every padded extension block.
pub(crate) fn extension_region_len(extensions: &[NiftiExtension]) -> Result<usize> {
    extensions
        .iter()
        .try_fold(EXTENDER_LEN, |total, extension| {
            total
                .checked_add(extension.encoded_len()?)
                .context("NIfTI extension region overflows usize")
        })
}

/// Reads the extension blocks of `region`, the bytes from the end of the fixed
/// header to `vox_offset`.
///
/// As in `nifti1_io.c`'s `nifti_read_extensions`, a set extender with fewer
/// than eight bytes left holds no extension, and reading stops at the first
/// block whose `esize` is shorter than its own eight-byte header or runs past
/// `vox_offset`; the earlier blocks are kept. An `esize` that is not a multiple
/// of 16 is accepted, as NiBabel accepts it.
pub(crate) fn parse_extensions(region: &[u8], order: ByteOrder) -> Result<Vec<NiftiExtension>> {
    parse_with(region, order, |code, range| {
        let payload = &region[range];
        let mut data = Vec::new();
        data.try_reserve_exact(payload.len())?;
        data.extend_from_slice(payload);
        Ok(NiftiExtension::new(code, data))
    })
}

/// Read payloads directly from the document's immutable byte allocation.
pub(crate) fn parse_shared_extensions(
    bytes: &Arc<Vec<u8>>,
    region: Range<usize>,
    order: ByteOrder,
) -> Result<Vec<NiftiExtension>> {
    let start = region.start;
    parse_with(&bytes[region], order, |code, range| {
        Ok(NiftiExtension {
            code,
            data: ExtensionData::Shared {
                bytes: Arc::clone(bytes),
                range: start + range.start..start + range.end,
            },
        })
    })
}

fn parse_with(
    region: &[u8],
    order: ByteOrder,
    mut extension: impl FnMut(i32, Range<usize>) -> Result<NiftiExtension>,
) -> Result<Vec<NiftiExtension>> {
    let Some((extender, mut blocks)) = region.split_first_chunk::<EXTENDER_LEN>() else {
        return Ok(Vec::new());
    };
    if extender[0] == 0 {
        return Ok(Vec::new());
    }
    let mut extensions = Vec::new();
    let max_descriptors = MAX_DESCRIPTOR_BYTES / size_of::<NiftiExtension>();
    let mut offset = EXTENDER_LEN;
    while let Some((size, code)) = block_header(blocks, order) {
        let Some(esize) = usize::try_from(size)
            .ok()
            .filter(|&esize| (BLOCK_HEADER_LEN..=blocks.len()).contains(&esize))
        else {
            tracing::warn!(
                esize = size,
                remaining = blocks.len(),
                "NIfTI extension size is invalid; ignoring it and any later extensions"
            );
            break;
        };
        // Reserve before materializing the payload, with geometric growth
        // capped independently of the byte budget of the original stream.
        reserve_descriptor(&mut extensions, max_descriptors)?;
        extensions.push(extension(code, offset + BLOCK_HEADER_LEN..offset + esize)?);
        blocks = &blocks[esize..];
        offset += esize;
    }
    Ok(extensions)
}

fn reserve_descriptor(extensions: &mut Vec<NiftiExtension>, limit: usize) -> Result<()> {
    if extensions.len() >= limit {
        bail!("NIfTI extension descriptors exceed the allocation budget");
    }
    if extensions.len() == extensions.capacity() {
        let target = (extensions.capacity().max(2) * 2).min(limit);
        extensions.try_reserve_exact(target - extensions.len())?;
    }
    Ok(())
}

fn block_header(blocks: &[u8], order: ByteOrder) -> Option<(i32, i32)> {
    let size = read_integer::<i32>(blocks, order)?;
    let code = read_integer::<i32>(blocks.get(4..)?, order)?;
    Some((size, code))
}

/// Appends the extender flag and every extension, little-endian, each padded
/// to a 16-byte block as `nifti1.h` requires.
pub(crate) fn encode_extensions(out: &mut Vec<u8>, extensions: &[NiftiExtension]) -> Result<()> {
    out.extend_from_slice(&[u8::from(!extensions.is_empty()), 0, 0, 0]);
    for extension in extensions {
        let esize = extension.encoded_len()?;
        let Ok(size) = i32::try_from(esize) else {
            bail!("NIfTI extension exceeds the int32 esize field");
        };
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&extension.code.to_le_bytes());
        out.extend_from_slice(extension.data());
        out.resize(
            out.len() + esize - BLOCK_HEADER_LEN - extension.data().len(),
            0,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_budget_bounds_growth_without_bounding_payload_size() {
        let mut extensions = Vec::new();
        for _ in 0..5 {
            reserve_descriptor(&mut extensions, 5).expect("within budget");
            extensions.push(NiftiExtension::new(0, Vec::new()));
        }
        assert!(extensions.capacity() <= 5);
        assert!(reserve_descriptor(&mut extensions, 5).is_err());
    }

    #[test]
    fn shared_view_detaches_on_mutation_without_affecting_other_views() {
        let bytes = Arc::new(vec![1, 2, 3, 4, 5, 6]);
        let mut extension = NiftiExtension {
            code: 6,
            data: ExtensionData::Shared {
                bytes: Arc::clone(&bytes),
                range: 1..4,
            },
        };
        let other = extension.clone_shared();
        assert_eq!(Arc::strong_count(&bytes), 3);
        extension.data_mut().push(7);
        assert_eq!(extension.data(), &[2, 3, 4, 7]);
        assert_eq!(other.data(), &[2, 3, 4]);
        assert_eq!(Arc::strong_count(&bytes), 2);
        assert_eq!(bytes.as_slice(), &[1, 2, 3, 4, 5, 6]);
    }
}
