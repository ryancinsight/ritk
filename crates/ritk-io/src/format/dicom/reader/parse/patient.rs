//! A selected stack cannot mix patient identifiers. Check each source
//! during parsing without copying identifiers into the preservation model.
use super::{DicomFile, DicomTag, SeriesFirstSeen};
use anyhow::{ensure, Result};
use ritk_dicom::dataset::VR;

pub(super) fn observe(series: &mut SeriesFirstSeen, object: &DicomFile) -> Result<()> {
    const INVALID: &str = "Inconsistent or unreadable patient identifiers within one DICOM series";
    let value = object
        .get(DicomTag::new(0x10, 0x20))
        .map(|element| {
            ensure!(element.vr() == VR::LO, INVALID);
            let text = element.to_str().map_err(|_| anyhow::anyhow!(INVALID))?;
            ensure!(
                !text.contains('\\') && !text.chars().any(char::is_control),
                INVALID
            );
            Ok::<_, anyhow::Error>(text)
        })
        .transpose()?;
    let key = value.as_deref().unwrap_or_default().trim_matches(' ');
    if series.patient_checked {
        ensure!(
            series
                .patient_id
                .as_deref()
                .unwrap_or_default()
                .trim_matches(' ')
                == key,
            INVALID
        );
    } else {
        series.patient_id = value.map(String::from);
        series.patient_checked = true;
    }
    Ok(())
}
