//! Verify the source patient key without exposing either value in diagnostics.
use super::LoadedVolume;
use anyhow::{ensure, Context, Result};
use ritk_io::{DicomSliceMetadata, DicomTag};

const INVALID: &str = "Inconsistent or unreadable patient identifiers or issuers";

fn issuer(slice: &DicomSliceMetadata) -> Result<&str> {
    let tag = DicomTag::new(0x10, 0x21);
    let source = &slice.preservation;
    ensure!(
        !source.losses.iter().any(|item| item.tag == tag)
            && !source.preserved.iter().any(|item| item.tag == tag),
        INVALID
    );
    let Some(node) = source.object.get(tag) else {
        return Ok("");
    };
    ensure!(node.vr.as_deref() == Some("LO"), INVALID);
    let text = node.value.as_text().context(INVALID)?.trim_matches(' ');
    ensure!(
        !text.contains('\\') && !text.chars().any(char::is_control),
        INVALID
    );
    Ok(text)
}

/// An empty patient key on both sides leaves the independent study and
/// frame checks in force. An explicit key on one side cannot match a blank
/// or different key on another slice. Names are not identifiers.
fn patient(volume: &LoadedVolume) -> Result<(&str, &str)> {
    let metadata = volume.metadata.as_deref().context(INVALID)?;
    let (first, rest) = metadata.slices.split_first().context(INVALID)?;
    let authority = issuer(first)?;
    for slice in rest {
        ensure!(issuer(slice)? == authority, INVALID);
    }
    // The reader checks Patient ID while assembling each selected series.
    let id = metadata
        .patient_id
        .as_deref()
        .unwrap_or_default()
        .trim_matches(' ');
    ensure!(
        volume
            .patient_id
            .as_deref()
            .unwrap_or_default()
            .trim_matches(' ')
            == id,
        INVALID
    );
    Ok((id, authority))
}

pub(crate) fn check_patient_pair(primary: &LoadedVolume, secondary: &LoadedVolume) -> Result<()> {
    ensure!(
        patient(primary)? == patient(secondary)?,
        "Conflicting patient identifiers or issuers"
    );
    Ok(())
}

/// Both the interactive comparison and imported heatmap require the active
/// reconstruction. An unqualified Enhanced PET must never fall through to
/// classic instance geometry or interpolated CT depth.
pub(crate) fn enhanced_reference(
    volume: &LoadedVolume,
) -> Result<Option<(&str, &str)>, super::FusionError> {
    use super::FusionError::{MissingFrameOfReference, MissingPatientGeometry};
    let meta = volume.metadata.as_deref().ok_or(MissingFrameOfReference)?;
    let Some(selection) = &meta.enhanced_pet_selection else {
        if meta
            .slices
            .iter()
            .any(|s| s.sop_class_uid.as_deref() == Some("1.2.840.10008.5.1.4.1.1.130"))
        {
            return Err(MissingPatientGeometry);
        }
        return Ok(None);
    };
    let (study, series, frame) = selection
        .selected_spatial_reference()
        .ok_or(MissingPatientGeometry)?;
    if !selection.matches_source_instances(&meta.slices)
        || meta.study_instance_uid.as_deref() != Some(study)
        || meta.series_instance_uid.as_deref() != Some(series)
        || meta.frame_of_reference_uid.as_deref() != Some(frame)
        || meta.common_spatial_reference() != Some((study, frame))
    {
        return Err(MissingFrameOfReference);
    }
    let selected = &selection.volumes()[selection.selected_index()];
    let calibration = match (&meta.enhanced_pet_suv, &selected.suv_bw) {
        (Some(loaded), Some(expected)) => loaded.shares_samples_with(expected),
        (None, None) => true,
        _ => false,
    };
    if volume.modality.as_deref() != Some("PT")
        || meta.modality.as_deref() != Some("PT")
        || meta.slices.iter().any(|s| s.mr_stack.is_some())
        || !matches!(volume.measurement_spacing(), Some((_, Some(_))))
        || &volume.padding != selection.selected_padding()
        || !calibration
    {
        return Err(MissingPatientGeometry);
    }
    Ok(Some((study, frame)))
}
