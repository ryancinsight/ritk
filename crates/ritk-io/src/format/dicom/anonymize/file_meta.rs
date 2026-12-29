//! The file meta group of a de-identified object.
//!
//! PS3.10 Table 7.1-1 lets the group name the application entities a file
//! passed through, (0002,0016), (0002,0017) and (0002,0018), and carry
//! private information under a creator UID, (0002,0100) and (0002,0102).
//! These describe the source site, so a de-identified object carries none.
//! A file whose group length (0002,0000) ends early hands its remaining
//! group 0002 elements to the data set reader, and an encoder can write one
//! inside a sequence item; [`remove_misplaced`] removes them from one data
//! set, and the profile walk applies it to every nesting level.
//!
//! PS3.10 Table 7.1-1 defines Media Storage SOP Instance UID (0002,0003) as
//! the SOP Instance UID of the data set the file holds. A de-identified data
//! set whose file meta still carries the source UID is inconsistent, and the
//! stale value links the export back to the source instance.

use super::verify::VerifyIssue;
use crate::format::dicom::identity::uid_is_valid;
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, FileMeta};

const SOP_INSTANCE_UID: DicomTag = DicomTag::new(0x0008, 0x0018);
const SOP_CLASS_UID: DicomTag = DicomTag::new(0x0008, 0x0016);

fn unpadded(uid: &str) -> &str {
    uid.trim_end_matches(['\0', ' '])
}

fn data_set_uid(object: &DicomFile) -> Option<String> {
    let element = object.element(SOP_INSTANCE_UID).ok()?;
    let text = element.to_str().ok()?;
    let uid = unpadded(&text);
    (!uid.is_empty()).then(|| uid.to_owned())
}

/// Set Media Storage SOP Instance UID (0002,0003) to the data set's
/// SOPInstanceUID, without padding, and recompute the group length
/// (0002,0000).
///
/// Nothing changes when the data set's SOPInstanceUID is absent, empty or not
/// a single UID (PS3.5 section 9.1), which file metadata requires. [`media_storage_uid_issue`] reports a
/// non-empty value left differing this way, and nothing for an absent or
/// empty one.
///
/// Returns whether the file meta group named another UID before the call;
/// a value differing only in trailing padding is rewritten but not counted.
pub(in crate::format::dicom) fn align_media_storage_uid(object: &mut DicomFile) -> bool {
    let Some(uid) = data_set_uid(object).filter(|uid| uid_is_valid(uid)) else {
        return false;
    };
    let named_another = object.meta().media_storage_sop_instance_uid() != uid;
    object.update_meta(|meta| meta.media_storage_sop_instance_uid = uid);
    named_another
}

/// Keep only the storage identity and data-set syntax from the source
/// (PS3.10 §7.1). Do not copy origin fields or opaque extra meta elements.
pub(super) fn rewrap(mut object: DicomFile) -> DicomFile {
    let source = object.meta();
    let mut meta = FileMeta::default();
    meta.media_storage_sop_class_uid = source.media_storage_sop_class_uid().to_owned();
    meta.media_storage_sop_instance_uid = source.media_storage_sop_instance_uid().to_owned();
    meta.transfer_syntax = source.transfer_syntax().to_owned();
    meta.implementation_version_name = Some("RITK_DEID_1".to_owned());
    // DicomFile::new supplies a fresh zero preamble; none of the input
    // preamble is interpreted or copied into the export.
    DicomFile::new(meta, std::mem::take(&mut *object))
}

/// Remove every element of group 0002 from `dataset`, whatever its element
/// number. Data sets nested in its sequences are not visited.
pub(super) fn remove_misplaced(dataset: &mut Dataset) {
    let misplaced: Vec<DicomTag> = dataset
        .iter()
        .map(|element| element.tag())
        .filter(|tag| tag.group == 0x0002)
        .collect();
    for tag in misplaced {
        dataset.remove_element(tag);
    }
}

/// The issue raised when the file meta group names another instance than the
/// data set does.
pub(super) fn media_storage_uid_issue(object: &DicomFile) -> Option<VerifyIssue> {
    let expected = data_set_uid(object)?;
    let found = object.meta().media_storage_sop_instance_uid();
    (found != expected).then(|| VerifyIssue::UidMismatch {
        tag: "MediaStorageSOPInstanceUID".to_owned(),
        expected,
        found: found.to_owned(),
    })
}

/// The issue raised when Media Storage SOP Class UID (0002,0002) differs
/// from a non-empty SOP Class UID (0008,0016) in the data set (PS3.10
/// Table 7.1-1). Nothing is reported for an absent or empty data set value.
pub(super) fn media_storage_class_issue(object: &DicomFile) -> Option<VerifyIssue> {
    let element = object.element(SOP_CLASS_UID).ok()?;
    let text = element.to_str().ok()?;
    let expected = unpadded(&text);
    let found = object.meta().media_storage_sop_class_uid();
    (!expected.is_empty() && found != expected).then(|| VerifyIssue::UidMismatch {
        tag: "MediaStorageSOPClassUID".to_owned(),
        expected: expected.to_owned(),
        found: found.to_owned(),
    })
}
