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
