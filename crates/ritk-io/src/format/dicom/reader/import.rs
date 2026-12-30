//! Compatibility admission for image import, not a replacement for strict
//! Part 10 parsing or anonymization. Keep the exact dataset byte stream.

use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::{DicomFile, VR};
use ritk_dicom::{
    scan_native_dataset_attributes, scan_part10_attributes, tags, validate_part10,
    DatasetAttributes, DicomTag, ParseBudget, TransferSyntaxKind,
};

use crate::format::dicom::export_source::has_part10_prefix_bytes;
use crate::format::dicom::identity::uid_is_valid;
use crate::format::dicom::repair::{detect_native_syntax, recover_native_dataset};
use crate::format::dicom::DicomSourceFraming;

/// A validated object and the bytes to retain for the existing decoders.
/// Reconstructed framing encloses the exact native source dataset, not a
/// second re-encoded image. The caller records its origin in slice metadata.
pub(super) struct ImportedInstance {
    pub(super) object: DicomFile,
    pub(super) bytes: bytes::Bytes,
    pub(super) framing: DicomSourceFraming,
}

fn native_syntax(bytes: &[u8], budget: &ParseBudget) -> Result<TransferSyntaxKind> {
    let syntax = detect_native_syntax(bytes, budget).context("identify native DICOM encoding")?;
    let identities = [tags::SOP_CLASS_UID, tags::SOP_INSTANCE_UID];
    let selected = scan_native_dataset_attributes(bytes, &syntax, budget, identities)?;
    for tag in identities {
        let text = selected.primitive(tag)?.context("missing SOP identity")?;
        let uid = std::str::from_utf8(text)?.trim_end_matches(['\0', ' ']);
        if selected.primitive_vr(tag) != Some(VR::UI) || !uid_is_valid(uid) {
            bail!("native DICOM identity {tag} requires explicit study repair before import");
        }
    }
    Ok(syntax)
}

/// Borrow selected attributes without allocating or decoding pixel payloads.
pub(in crate::format::dicom) fn scan_import_attributes<'a, const N: usize>(
    bytes: &'a [u8],
    budget: &ParseBudget,
    wanted: [DicomTag; N],
) -> Result<DatasetAttributes<'a, N>> {
    if has_part10_prefix_bytes(bytes) {
        return scan_part10_attributes(bytes, budget, wanted);
    }
    let syntax = native_syntax(bytes, budget)?;
    scan_native_dataset_attributes(bytes, &syntax, budget, wanted)
}

/// Admit bytes for viewing. Never retry corrupt framed inputs as bare data.
pub(super) fn import_instance(
    mut bytes: Vec<u8>,
    budget: &ParseBudget,
) -> Result<ImportedInstance> {
    if has_part10_prefix_bytes(&bytes) {
        let mut bytes = bytes::Bytes::from(bytes);
        let mut object = crate::format::dicom::classic::parse_shared(&bytes, budget)?;
        crate::format::dicom::classic::omit_empty_overlays(&mut object);
        let framing = if object.restore_part10_preamble() {
            let mut restored = Vec::from(bytes);
            prepend_header(&mut restored, &[0; 128], budget)?;
            bytes = restored.into();
            DicomSourceFraming::RestoredPreamble
        } else {
            DicomSourceFraming::OriginalPart10
        };
        return Ok(ImportedInstance {
            object,
            bytes,
            framing,
        });
    }

    let syntax = native_syntax(&bytes, budget)?;
    // Like the framed borrowed parse, the materialized object temporarily owns
    // a copy of the encoded buffer. The retained vector is still the original
    // source bytes; only the missing header is inserted into it.
    let object = recover_native_dataset(bytes.clone(), Some(&syntax), budget)?
        .into_part10()
        .context("construct native DICOM file metadata")?;
    let mut header = Vec::new();
    object.meta().write_header(&mut header)?;
    prepend_header(&mut bytes, &header, budget)?;
    Ok(ImportedInstance {
        object,
        bytes: bytes.into(),
        framing: DicomSourceFraming::ReconstructedPart10,
    })
}

fn prepend_header(bytes: &mut Vec<u8>, header: &[u8], budget: &ParseBudget) -> Result<()> {
    let original_len = bytes.len();
    let length = original_len
        .checked_add(header.len())
        .context("reconstructed DICOM length overflow")?;
    if length > budget.max_alloc_bytes {
        bail!("reconstructed DICOM input exceeds parse budget");
    }
    bytes.try_reserve_exact(header.len())?;
    bytes.resize(length, 0);
    bytes.copy_within(..original_len, header.len());
    bytes[..header.len()].copy_from_slice(header);
    validate_part10(bytes, budget)?;
    Ok(())
}
