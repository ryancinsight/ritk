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

/// Byte length of the extender flag after the fixed header.
pub(crate) const EXTENDER_LEN: usize = 4;
/// `esize` and `ecode`.
const BLOCK_HEADER_LEN: usize = 8;
/// Extension blocks are padded to this alignment (`nifti1.h`).
const BLOCK_ALIGN: usize = 16;

/// One header extension, with its payload kept byte for byte.
///
/// Unknown codes are kept like known ones, as NiBabel and `nifti1_io.c` do.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct NiftiExtension {
    /// `ecode`, the registered meaning of `data` (`NIFTI_ECODE_*`).
    pub code: i32,
    /// `edata`. A block read from a file holds `esize - 8` bytes, trailing
    /// padding included; on write it is zero-padded to a 16-byte block.
    pub data: Vec<u8>,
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
        Self { code, data }
    }

    /// `esize` of this block once padded to 16 bytes.
    fn encoded_len(&self) -> Result<usize> {
        let unpadded = self
            .data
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
pub(crate) fn parse_extensions(region: &[u8], order: ByteOrder) -> Vec<NiftiExtension> {
    let Some((extender, mut blocks)) = region.split_first_chunk::<EXTENDER_LEN>() else {
        return Vec::new();
    };
    if extender[0] == 0 {
        return Vec::new();
    }
    let mut extensions = Vec::new();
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
        extensions.push(NiftiExtension::new(
            code,
            blocks[BLOCK_HEADER_LEN..esize].to_vec(),
        ));
        blocks = &blocks[esize..];
    }
    extensions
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
        out.extend_from_slice(&extension.data);
        out.resize(
            out.len() + esize - BLOCK_HEADER_LEN - extension.data.len(),
            0,
        );
    }
    Ok(())
}
