//! Classify scanned series before decoding any pixels.

use anyhow::Result;
use ritk_io::{read_multiframe_info_from_bytes_with_budget, DicomReadBudget, MultiFrameInfo};

pub(super) fn is_enhanced_pet(series: &ritk_io::ScannedDicomSeries) -> bool {
    series
        .metadata
        .slices
        .first()
        .and_then(|slice| slice.sop_class_uid.as_deref())
        == Some("1.2.840.10008.5.1.4.1.1.130")
}

/// Keep the validated header and, for path-only descriptors, the exact
/// bytes that produced it. Normal disk scans already own those bytes.
pub(super) struct MultiFrame {
    pub(super) info: MultiFrameInfo,
    pub(super) fallback: Option<Vec<u8>>,
}

/// A mixed series would silently discard all but the first frame.
/// Inspect every member, but never parse a second header just for dispatch.
pub(super) fn multiframe_info_for_series(
    series: &ritk_io::ScannedDicomSeries,
    budget: &DicomReadBudget,
) -> Result<Option<MultiFrame>> {
    budget.checked_instances(series.metadata.slices.len())?;
    let mut total = 0usize;
    for slice in &series.metadata.slices {
        let fallback = if slice.part10_bytes.is_none() {
            Some(ritk_io::format::read_file_with_budget(
                &slice.path,
                &budget.parser(),
            )?)
        } else {
            None
        };
        let bytes = slice
            .part10_bytes
            .as_deref()
            .or(fallback.as_deref())
            .ok_or_else(|| anyhow::anyhow!("missing DICOM source"))?;
        total = total
            .checked_add(bytes.len())
            .ok_or_else(|| anyhow::anyhow!("DICOM member length overflow"))?;
        budget.checked_retained_bytes(total)?;
        let info = read_multiframe_info_from_bytes_with_budget(&slice.path, bytes, budget)?;
        if info.n_frames == 1 {
            continue;
        }
        if series.metadata.slices.len() != 1 {
            anyhow::bail!(
                "DICOM series mixes multi-frame and single-frame members; select one multi-frame object"
            );
        }
        return Ok(Some(MultiFrame { info, fallback }));
    }
    Ok(None)
}
