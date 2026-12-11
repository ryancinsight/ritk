//! Reading the voxel payload: skip the declared offset, then read exactly
//! the expected byte count.

use crate::MifError;
use std::io::Read;
use std::path::Path;

/// Report an inline offset overrun in absolute file bytes.
pub(super) fn absolute_overrun(error: MifError, header_end: u64) -> MifError {
    match error {
        MifError::OffsetOverrun { offset, available } => MifError::OffsetOverrun {
            offset: offset + header_end,
            available,
        },
        other => other,
    }
}

/// Skips `offset` bytes of `source`, then reads exactly `expected_bytes`.
///
/// The offset is a number on a header line, not a fact about the file, so it
/// is discarded through a sink instead of sizing a buffer: `file: . 4000000000`
/// in a 300-byte file once zero-filled 4 GB and succeeded. Copying is bounded
/// by the bytes that arrive, so an overstated offset fails as
/// [`MifError::OffsetOverrun`]. Reading stops at `expected_bytes`.
pub(super) fn read_payload(
    mut source: impl Read,
    offset: u64,
    expected_bytes: usize,
    path: &Path,
) -> Result<Vec<u8>, MifError> {
    let read_error = |source| MifError::PayloadRead {
        path: path.to_path_buf(),
        source,
    };
    let skipped = std::io::copy(&mut source.by_ref().take(offset), &mut std::io::sink())
        .map_err(read_error)?;
    if skipped != offset {
        return Err(MifError::OffsetOverrun {
            offset,
            available: skipped,
        });
    }
    let mut bytes = Vec::new();
    source
        .take(u64::try_from(expected_bytes).unwrap_or(u64::MAX))
        .read_to_end(&mut bytes)
        .map_err(read_error)?;
    if bytes.len() < expected_bytes {
        return Err(MifError::PayloadTooShort {
            actual: bytes.len(),
            expected: expected_bytes,
        });
    }
    Ok(bytes)
}
