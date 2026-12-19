//! `miCOMPRESSED` elements: a zlib stream holding further tagged elements,
//! which MATLAB v7 writes by default and scipy's `loadmat` inflates.

use std::io::Read;

use consus_core::ByteOrder;
use flate2::read::ZlibDecoder;

use super::{next_element, read_matrix, MatArray, MatFileError, MI_MATRIX};

/// The most bytes one file's compressed elements may inflate to together. A
/// sidecar affine or a transform inflates to a few hundred bytes; this stops
/// a small file that inflates without bound.
pub(super) const INFLATE_LIMIT: usize = 64 << 20;

/// Inflates the compressed element whose tag is at `offset` and reads the
/// numeric arrays in it, taking its inflated size from `budget`.
///
/// # Errors
///
/// Returns [`MatFileError::Unsupported`] when the inflated data exceeds
/// `budget`, and [`MatFileError::Malformed`] when the data is not a zlib
/// stream or the elements inside it are malformed; offsets inside the
/// inflated data are named in the reason, since they are not file offsets.
pub(super) fn read(
    data: &[u8],
    offset: usize,
    order: ByteOrder,
    budget: &mut usize,
) -> Result<Vec<MatArray>, MatFileError> {
    let mut inflated = Vec::new();
    let limit = u64::try_from(*budget).map_or(u64::MAX, |budget| budget.saturating_add(1));
    ZlibDecoder::new(data)
        .take(limit)
        .read_to_end(&mut inflated)
        .map_err(|error| MatFileError::Malformed {
            offset,
            reason: format!("the compressed element is not a zlib stream: {error}"),
        })?;
    *budget = budget
        .checked_sub(inflated.len())
        .ok_or_else(|| MatFileError::Unsupported {
            offset,
            reason: format!("the compressed elements inflate past {INFLATE_LIMIT} bytes"),
        })?;

    let inside = |error: MatFileError| MatFileError::Malformed {
        offset,
        reason: format!("inside the compressed element, {error}"),
    };
    let mut arrays = Vec::new();
    let mut cursor = 0;
    while cursor < inflated.len() {
        let element = next_element(&inflated, cursor, order).map_err(inside)?;
        if element.data_type == MI_MATRIX {
            arrays.extend(read_matrix(element.data, element.offset, order).map_err(inside)?);
        }
        cursor = element.next;
    }
    Ok(arrays)
}
