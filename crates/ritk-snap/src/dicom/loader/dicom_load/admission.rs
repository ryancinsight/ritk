//! Classify scanned series before decoding any pixels.

use anyhow::Result;
use ritk_io::{read_multiframe_info, read_multiframe_info_from_bytes};

pub(super) fn is_enhanced_pet(series: &ritk_io::ScannedDicomSeries) -> bool {
    series
        .metadata
        .slices
        .first()
        .and_then(|slice| slice.sop_class_uid.as_deref())
        == Some("1.2.840.10008.5.1.4.1.1.130")
}

/// Return the frame count carried by a scanned member, using its retained
/// Part-10 bytes whenever available. The scanner's retained payload is the
/// same object whose metadata was validated, so frame admission cannot drift
/// from the subsequent decode.
fn multiframe_count(slice: &ritk_io::DicomSliceMetadata) -> Result<usize> {
    let info = match slice.part10_bytes.as_deref() {
        Some(bytes) => read_multiframe_info_from_bytes(&slice.path, bytes),
        None => read_multiframe_info(&slice.path),
    }?;
    Ok(info.n_frames)
}

/// Identify a single admitted multi-frame object and reject mixed layouts.
///
/// The current `LoadedVolume` contract has one spatial depth axis. A scanned
/// series containing more than one DICOM member is therefore a conventional
/// slice series; combining it with a multi-frame member would either duplicate
/// frames or silently discard all but frame zero.
pub(super) fn multiframe_count_for_series(
    series: &ritk_io::ScannedDicomSeries,
) -> Result<Option<usize>> {
    let mut count = None;
    for slice in &series.metadata.slices {
        let current = multiframe_count(slice)?;
        if current == 1 {
            continue;
        }
        if series.metadata.slices.len() != 1 {
            anyhow::bail!(
                "DICOM series mixes multi-frame and single-frame members; select one multi-frame object"
            );
        }
        if count.replace(current).is_some() {
            anyhow::bail!("DICOM series contains more than one multi-frame object");
        }
    }
    Ok(count)
}
