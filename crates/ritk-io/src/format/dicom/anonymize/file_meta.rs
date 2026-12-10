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
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, IMPLEMENTATION_CLASS_UID};

const SOP_INSTANCE_UID: DicomTag = DicomTag::new(0x0008, 0x0018);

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

/// Remove Source, Sending and Receiving Application Entity Title, Private
/// Information Creator UID and Private Information from the file meta group
/// and recompute the group length (0002,0000). The data set is not read.
pub(super) fn remove_origin(object: &mut DicomFile) {
    object.update_meta(|meta| {
        meta.source_application_entity_title = None;
        meta.sending_application_entity_title = None;
        meta.receiving_application_entity_title = None;
        meta.private_information_creator_uid = None;
        meta.private_information = None;
    });
}

/// Replace the source's Implementation Class UID (0002,0012) and
/// Implementation Version Name (0002,0013) with ritk's own.
///
/// Those elements name the application that wrote the source file — source
/// provenance of exactly the kind the rest of this group is stripped of —
/// so a de-identified object does not carry them. ritk's own identifiers
/// are its file-meta defaults: the class UID constant and no version name.
pub(super) fn replace_implementation_identifiers(object: &mut DicomFile) {
    object.update_meta(|meta| {
        meta.implementation_class_uid = IMPLEMENTATION_CLASS_UID.to_owned();
        meta.implementation_version_name = None;
    });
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
