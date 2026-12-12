//! Profile actions on attributes present at the current data set level.

use std::collections::HashMap;

use ritk_dicom::dataset::{Dataset, DicomTag, PrimitiveValue, SmallVec, VR};

use super::uid::generate_uid_from_hash;
use super::{AnonymizeOptions, AnonymizeResult, TagAction};
use crate::format::overlay::is_overlay_group;

const PATIENT_NAME: DicomTag = DicomTag::new(0x0010, 0x0010);
const PATIENT_ID: DicomTag = DicomTag::new(0x0010, 0x0020);
const CLINICAL_TRIAL_SUBJECT_ID: DicomTag = DicomTag::new(0x0012, 0x0040);

pub(super) fn apply_action(
    dataset: &mut Dataset,
    tag: DicomTag,
    action: TagAction,
    options: &AnonymizeOptions,
    result: &mut AnonymizeResult,
    uid_map: &mut HashMap<String, String>,
) {
    let Ok(source) = dataset.element(tag) else {
        return;
    };
    match action {
        TagAction::Keep => {}
        TagAction::Remove => {
            dataset.remove_element(tag);
            result.tags_deleted += 1;
        }
        TagAction::Dummy => {
            // The patient-ID dummy serves every D-coded identifier that
            // names the patient; the name dummy serves PatientName.
            let (vr, text) = if tag == PATIENT_ID || tag == CLINICAL_TRIAL_SUBJECT_ID {
                (VR::LO, &options.patient_id)
            } else {
                debug_assert_eq!(tag, PATIENT_NAME);
                (VR::PN, &options.patient_name)
            };
            dataset.put_value(tag, vr, text.as_str());
            result.tags_zeroed += 1;
        }
        TagAction::Empty => {
            dataset.put_value(tag, source.vr(), PrimitiveValue::Empty);
            result.tags_zeroed += 1;
        }
        TagAction::ReplaceUid => {
            let Ok(text) = source.to_str() else {
                return;
            };
            // UI permits multiple values for tags such as Irradiation Event UID.
            // Map every value independently so references to it remain valid.
            let mapped: SmallVec<[String; 2]> = text
                .split('\\')
                .filter(|uid| !uid.is_empty())
                .map(|uid| {
                    uid_map
                        .entry(uid.to_owned())
                        .or_insert_with(|| generate_uid_from_hash(uid, &options.uid_salt))
                        .clone()
                })
                .collect();
            if !mapped.is_empty() {
                dataset.put_value(tag, VR::UI, PrimitiveValue::Strs(mapped));
                result.uids_remapped += 1;
            }
        }
    }
}

/// Remove every element of the Overlay Plane Module's repeating groups.
///
/// PS3.15 Annex E Table E.1-1 gives Overlay Data (60xx,3000) and Overlay
/// Comments (60xx,4000) action X. Removing only those would leave the rest of
/// the module, whose Overlay Rows, Columns, Type, Origin, Bits Allocated, Bit
/// Position and Data are Type 1 (PS3.3 C.9.2): the output would declare a
/// plane without data, and descriptions, labels and ROI statistics can hold
/// free text. So the whole of each even group 6000–601E goes, as a group
/// wildcard like the private-group rule.
pub(super) fn remove_overlay_groups(dataset: &mut Dataset, result: &mut AnonymizeResult) {
    let overlay_tags: Vec<DicomTag> = dataset
        .iter()
        .map(|element| element.tag())
        .filter(|tag| is_overlay_group(tag.group))
        .collect();
    for tag in overlay_tags {
        if dataset.remove_element(tag).is_some() {
            result.tags_deleted += 1;
        }
    }
}
