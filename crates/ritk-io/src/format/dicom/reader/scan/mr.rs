//! Select a tagged classic MR stack from the instance chosen by the caller.

use anyhow::{Context, Result};
use ritk_dicom::{dataset::DicomFile, DicomTag};

/// EchoNumbers has VM 1-n. A missing attribute is distinct from a declared zero.
#[derive(PartialEq)]
pub(super) struct MrStack {
    echoes: Vec<i32>,
    temporal_position: Option<i32>,
}

impl MrStack {
    pub(super) fn from_instance(object: &DicomFile) -> Result<Option<Self>> {
        if object
            .meta()
            .media_storage_sop_class_uid
            .trim_end_matches([' ', '\0'])
            != "1.2.840.10008.5.1.4.1.1.4"
        {
            return Ok(None);
        }
        let mut echoes = Vec::new();
        if let Some(value) = object.get(DicomTag::new(0x0018, 0x0086)) {
            let text = value.to_str()?;
            if !text.trim().is_empty() {
                for component in text.split('\\') {
                    echoes.push(component.trim().parse().context("invalid MR EchoNumbers")?);
                }
            }
        }
        let temporal_position = object
            .get(DicomTag::new(0x0020, 0x0100))
            .map(|v| v.to_str())
            .transpose()?
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .transpose()
            .context("invalid MR TemporalPositionIdentifier")?;
        Ok(Some(Self {
            echoes,
            temporal_position,
        }))
    }
}
