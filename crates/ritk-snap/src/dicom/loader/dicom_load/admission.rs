//! Classify scanned series before decoding any pixels.

use anyhow::{Context, Result};
use ritk_io::format::dicom::InspectedDicomMember;
use ritk_io::{read_multiframe_info_from_bytes_with_budget, DicomReadBudget, MultiFrameVolume};

pub(super) fn is_enhanced_pet(series: &ritk_io::ScannedDicomSeries) -> bool {
    series
        .metadata
        .slices
        .first()
        .and_then(|slice| slice.sop_class_uid.as_deref())
        == Some("1.2.840.10008.5.1.4.1.1.130")
}

pub(super) enum MultiFrame {
    Scalar(Box<(MultiFrameVolume, ritk_io::MultiFrameInfo)>),
    Color(Option<Vec<u8>>),
}

/// Only one parsed member is live at a time. Classic and color readers
/// recover their input, while scalar multi-frame decode reuses the parse.
pub(super) fn owned_member(
    series: &mut ritk_io::ScannedDicomSeries,
    budget: &DicomReadBudget,
) -> Result<Option<MultiFrame>> {
    let slices = &mut series.metadata.slices;
    let count = slices.len();
    budget.checked_instances(count)?;
    if slices.iter().any(|slice| slice.part10_bytes.is_none()) {
        return multiframe_info_for_series(series, budget);
    }
    let mut total = 0usize;
    for slice in slices {
        let bytes = slice.part10_bytes.take().context("missing DICOM source")?;
        total = total
            .checked_add(bytes.len())
            .context("DICOM member length overflow")?;
        budget.checked_retained_bytes(total)?;
        let member = InspectedDicomMember::inspect(&slice.path, bytes, budget)?;
        if member.frames() == 1 {
            slice.part10_bytes = Some(member.into_bytes());
            continue;
        }
        ensure_single_member(count)?;
        return match member.samples_per_pixel() {
            3 => Ok(Some(MultiFrame::Color(Some(member.into_bytes())))),
            1 => {
                let flat = member
                    .decode_scalar()
                    .context("failed to load DICOM multi-frame object")?;
                Ok(Some(MultiFrame::Scalar(Box::new(flat))))
            }
            _ => anyhow::bail!("DICOM multi-frame viewer requires scalar or RGB SamplesPerPixel"),
        };
    }
    Ok(None)
}

fn ensure_single_member(count: usize) -> Result<()> {
    anyhow::ensure!(
        count == 1,
        "DICOM series mixes multi-frame and single-frame members; select one multi-frame object"
    );
    Ok(())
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
        let owned = if slice.part10_bytes.is_none() {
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
            .or(owned.as_deref())
            .ok_or_else(|| anyhow::anyhow!("missing DICOM source"))?;
        total = total
            .checked_add(bytes.len())
            .ok_or_else(|| anyhow::anyhow!("DICOM member length overflow"))?;
        budget.checked_retained_bytes(total)?;
        let info = read_multiframe_info_from_bytes_with_budget(&slice.path, bytes, budget)?;
        if info.n_frames == 1 {
            continue;
        }
        ensure_single_member(series.metadata.slices.len())?;
        return match info.samples_per_pixel {
            3 => Ok(Some(MultiFrame::Color(owned))),
            1 => {
                let flat = if let Some(payload) = owned {
                    ritk_io::format::dicom::load_dicom_multiframe_flat_from_owned_with_budget(
                        &slice.path,
                        payload,
                        budget,
                    )
                } else {
                    ritk_io::load_dicom_multiframe_flat_from_bytes_with_budget(
                        &slice.path,
                        bytes,
                        budget,
                    )
                }
                .context("failed to load DICOM multi-frame object")?;
                Ok(Some(MultiFrame::Scalar(Box::new((flat, info)))))
            }
            _ => anyhow::bail!("DICOM multi-frame viewer requires scalar or RGB SamplesPerPixel"),
        };
    }
    Ok(None)
}
