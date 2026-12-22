//! Translate only the two framing fields. All other fields and extension
//! bytes remain in file byte order for the ordinary single-file parser.
use super::raw::read_field;
use super::types::{
    NIFTI1_HEADER_LEN, NIFTI1_MAGIC_SINGLE_FILE, NIFTI2_HEADER_LEN, NIFTI2_MAGIC_SINGLE_FILE,
};
use super::{HeaderVersion, NiftiHeader};
use anyhow::{ensure, Result};
use consus_core::write_integer;

const NI1: &[u8; 4] = b"ni1\0";
const NI2: &[u8; 8] = b"ni2\0\r\n\x1a\n";

/// Return the offset in the separate image, after validating the normalized header.
pub(crate) fn normalize_pair(bytes: &mut Vec<u8>) -> Result<u64> {
    let (version, order) = NiftiHeader::layout(bytes)?;
    let size = match version {
        HeaderVersion::One => NIFTI1_HEADER_LEN,
        HeaderVersion::Two => NIFTI2_HEADER_LEN,
    };
    ensure!(bytes.len() >= size, "truncated paired NIfTI header");
    if bytes.len() == size {
        bytes.extend_from_slice(&[0; 4]);
    }
    ensure!(bytes.len() >= size + 4, "truncated NIfTI extender");
    let start = bytes.len();
    let skip = match version {
        HeaderVersion::One => {
            ensure!(&bytes[344..348] == NI1, "expected paired NIfTI-1 magic ni1");
            let value = read_field::<f32>(bytes, 108, order)?;
            ensure!(
                value.is_finite() && value >= 0.0 && value.fract() == 0.0,
                "invalid paired NIfTI-1 vox_offset {value}"
            );
            ensure!(
                start as f32 as usize == start,
                "NIfTI-1 extension area too large to address exactly"
            );
            bytes[344..348].copy_from_slice(&NIFTI1_MAGIC_SINGLE_FILE);
            write_integer(&mut bytes[108..], start as f32, order).expect("validated header length");
            value as u64
        }
        HeaderVersion::Two => {
            ensure!(&bytes[4..12] == NI2, "expected paired NIfTI-2 magic ni2");
            let value = read_field::<i64>(bytes, 168, order)?;
            bytes[4..12].copy_from_slice(&NIFTI2_MAGIC_SINGLE_FILE);
            write_integer(&mut bytes[168..], i64::try_from(start)?, order)
                .expect("validated header length");
            u64::try_from(value)?
        }
    };
    let range = NiftiHeader::parse_without_extensions(bytes)?.volume_byte_range(usize::MAX)?;
    ensure!(
        (range.end as u64).saturating_add(skip) <= crate::document::MAX_DOCUMENT_BYTES,
        "paired NIfTI exceeds decoded size limit"
    );
    Ok(skip)
}

/// The first stored byte will be at offset zero in the new image member.
pub(crate) fn split_header(mut bytes: Vec<u8>, version: HeaderVersion) -> Vec<u8> {
    match version {
        HeaderVersion::One => {
            bytes[344..348].copy_from_slice(NI1);
            bytes[108..112].fill(0);
        }
        HeaderVersion::Two => {
            bytes[4..12].copy_from_slice(NI2);
            bytes[168..176].fill(0);
        }
    }
    bytes
}
