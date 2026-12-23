//! Verify the index against the referenced object before extracting membership.
use super::super::import::import_instance;
use super::{normalize_text, required_text, DirectoryRecord};
use anyhow::{bail, Context, Result};
use ritk_dicom::{read_file_within_root_with_budget, DicomTag, ParseBudget};
use std::path::Path;

pub(super) fn verify_record_identity(
    record: &DirectoryRecord,
    path: &Path,
    root: &Path,
    budget: &ParseBudget,
) -> Result<ritk_dicom::dataset::DicomFile> {
    let expected_class = record
        .referenced_sop_class_uid
        .as_deref()
        .context("DICOMDIR image record missing ReferencedSOPClassUID")?;
    let expected_instance = record
        .referenced_sop_instance_uid
        .as_deref()
        .context("DICOMDIR image record missing ReferencedSOPInstanceUID")?;
    let expected_transfer = record
        .referenced_transfer_syntax_uid
        .as_deref()
        .context("DICOMDIR image record missing ReferencedTransferSyntaxUID")?;
    let bytes = read_file_within_root_with_budget(path, root, budget)
        .context("failed to read DICOMDIR referenced file")?;
    // A legacy file set may reference an otherwise recoverable bare dataset.
    // Apply the same bounded import rules as the later catalog and load, then
    // require all three record identities to agree. Never infer a codec from
    // an inconsistent index or retry a malformed framed file.
    let object = import_instance(bytes, budget)
        .context("failed to parse DICOMDIR referenced file")?
        .object;
    let actual_class = required_text(&object, DicomTag::new(0x0008, 0x0016), "SOPClassUID")?;
    let actual_instance = required_text(&object, DicomTag::new(0x0008, 0x0018), "SOPInstanceUID")?;
    let meta_class = normalize_text(object.meta().media_storage_sop_class_uid());
    let meta_instance = normalize_text(object.meta().media_storage_sop_instance_uid());
    let actual_transfer = normalize_text(object.meta().transfer_syntax());
    if expected_class != actual_class || actual_class != meta_class {
        bail!("DICOMDIR ReferencedSOPClassUID does not match the referenced file");
    }
    if expected_instance != actual_instance || actual_instance != meta_instance {
        bail!("DICOMDIR ReferencedSOPInstanceUID does not match the referenced file");
    }
    if expected_transfer != actual_transfer {
        bail!("DICOMDIR ReferencedTransferSyntaxUID does not match the referenced file");
    }
    Ok(object)
}
