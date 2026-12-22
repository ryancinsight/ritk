//! Byte-order field primitives for NIfTI header (de)serialization.
//!
//! Bounds-checked scalar reads in either byte order and little-endian writes
//! over byte slices, through `consus_core`'s `EndianScalar`. No NIfTI
//! semantics live here, only the byte layer the generic header layout builds on.

use anyhow::{anyhow, Result};
use consus_core::{read_integer, write_integer, ByteOrder, EndianScalar};

pub(super) fn read_array<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N]> {
    bytes
        .get(offset..offset + N)
        .ok_or_else(|| anyhow!("NIfTI header truncated at byte {offset}"))?
        .try_into()
        .map_err(|_| anyhow!("NIfTI header field width mismatch at byte {offset}"))
}

/// Read the scalar field starting at `offset` in `order`.
pub(super) fn read_field<T: EndianScalar>(
    bytes: &[u8],
    offset: usize,
    order: ByteOrder,
) -> Result<T> {
    bytes
        .get(offset..)
        .and_then(|field| read_integer(field, order))
        .ok_or_else(|| anyhow!("NIfTI header truncated at byte {offset}"))
}

/// Write `value` little-endian into the field starting at `offset`.
///
/// # Panics
///
/// When `out` ends before the field; the encoder sizes the header buffer for
/// every field it writes.
pub(super) fn write_field<T: EndianScalar>(out: &mut [u8], offset: usize, value: T) {
    write_integer(&mut out[offset..], value, ByteOrder::LittleEndian)
        .expect("invariant: the header buffer holds every field the encoder writes");
}
