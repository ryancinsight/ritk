//! Profile actions on attributes present at the current data set level.

use std::collections::HashMap;

use ritk_dicom::dataset::{
    smallvec, DataElement, Dataset, DicomTag, Length, PrimitiveValue, Sequence, SmallVec, Value, VR,
};

use super::profile::table;
use super::uid::generate_uid_from_hash;
use super::{AnonymizeOptions, AnonymizeResult, TagAction};
use crate::format::overlay::is_overlay_group;

/// Text of every D-coded string attribute without a configured replacement.
const DUMMY_TEXT: &str = "ANONYMIZED";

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
            // names the patient; the name dummy serves PatientName; every
            // other D-coded attribute takes a dummy of its own VR.
            if tag == PATIENT_ID || tag == CLINICAL_TRIAL_SUBJECT_ID {
                dataset.put_value(tag, VR::LO, options.patient_id.as_str());
            } else if tag == PATIENT_NAME {
                dataset.put_value(tag, VR::PN, options.patient_name.as_str());
            } else {
                let vr = source.vr();
                let value = match vr {
                    VR::SQ => {
                        Value::Sequence(Sequence::new(vec![Dataset::new()], Length::Undefined))
                    }
                    VR::UI => {
                        // A dummy UID is the consistent replacement, so
                        // references to the source UID still resolve.
                        let text = source.to_str().map(|text| text.into_owned());
                        let mut mapped = text
                            .as_deref()
                            .map(|text| remap_uids(text, options, uid_map))
                            .unwrap_or_default();
                        if mapped.is_empty() {
                            mapped
                                .push(generate_uid_from_hash(&tag.to_string(), &options.uid_salt));
                        }
                        Value::Primitive(PrimitiveValue::Strs(mapped))
                    }
                    _ => Value::Primitive(dummy_value(vr)),
                };
                dataset.put(DataElement::new(tag, vr, value));
            }
            result.tags_zeroed += 1;
        }
        TagAction::Empty => {
            // A zero-length sequence is one without items.
            let value = match source.vr() {
                VR::SQ => Value::Sequence(Sequence::new(Vec::new(), Length::Defined)),
                _ => Value::Primitive(PrimitiveValue::Empty),
            };
            dataset.put(DataElement::new(tag, source.vr(), value));
            result.tags_zeroed += 1;
        }
        TagAction::ReplaceUid => {
            let Ok(text) = source.to_str() else {
                return;
            };
            let mapped = remap_uids(&text, options, uid_map);
            if !mapped.is_empty() {
                dataset.put_value(tag, VR::UI, PrimitiveValue::Strs(mapped));
                result.uids_remapped += 1;
            }
        }
    }
}

/// Map every value of the UI text `text` through `uid_map`.
///
/// UI permits multiple values for tags such as Irradiation Event UID; each
/// is mapped independently so references to it remain valid.
fn remap_uids(
    text: &str,
    options: &AnonymizeOptions,
    uid_map: &mut HashMap<String, String>,
) -> SmallVec<[String; 2]> {
    text.split('\\')
        .filter(|uid| !uid.is_empty())
        .map(|uid| {
            uid_map
                .entry(uid.to_owned())
                .or_insert_with(|| generate_uid_from_hash(uid, &options.uid_salt))
                .clone()
        })
        .collect()
}

/// A non-empty value of `vr` that carries nothing of the source.
///
/// Table E.1-1 action D asks for "a non-zero length value that may be a
/// dummy value and consistent with the VR" (PS3.15 E.1.1). Sequences and
/// UIDs are handled by the caller.
fn dummy_value(vr: VR) -> PrimitiveValue {
    match vr {
        VR::DA => PrimitiveValue::from("19000101"),
        VR::DT => PrimitiveValue::from("19000101000000"),
        VR::TM => PrimitiveValue::from("000000"),
        VR::AS => PrimitiveValue::from("000Y"),
        VR::DS | VR::IS => PrimitiveValue::from("0"),
        VR::US => PrimitiveValue::from(0_u16),
        VR::SS => PrimitiveValue::from(0_i16),
        VR::UL => PrimitiveValue::from(0_u32),
        VR::SL => PrimitiveValue::from(0_i32),
        VR::UV => PrimitiveValue::from(0_u64),
        VR::SV => PrimitiveValue::from(0_i64),
        VR::FL => PrimitiveValue::from(0_f32),
        VR::FD => PrimitiveValue::from(0_f64),
        VR::AT => PrimitiveValue::Tags(smallvec![DicomTag::new(0, 0)]),
        // Byte payloads keep an even length that is a whole number of words.
        VR::OB | VR::OW | VR::UN => PrimitiveValue::from(vec![0_u8; 2]),
        VR::OF | VR::OL => PrimitiveValue::from(vec![0_u8; 4]),
        VR::OD | VR::OV => PrimitiveValue::from(vec![0_u8; 8]),
        VR::AE
        | VR::CS
        | VR::LO
        | VR::LT
        | VR::PN
        | VR::SH
        | VR::ST
        | VR::UC
        | VR::UR
        | VR::UT
        | VR::UI
        | VR::SQ => PrimitiveValue::from(DUMMY_TEXT),
    }
}

/// Remove every element of the Overlay Plane Module's repeating groups and
/// every element a wildcard row of Table E.1-1 removes.
///
/// PS3.15 Annex E Table E.1-1 gives Overlay Data (60xx,3000) and Overlay
/// Comments (60xx,4000) action X. Removing only those would leave the rest of
/// the module, whose Overlay Rows, Columns, Type, Origin, Bits Allocated, Bit
/// Position and Data are Type 1 (PS3.3 C.9.2): the output would declare a
/// plane without data, and descriptions, labels and ROI statistics can hold
/// free text. So the whole of each even group 6000–601E goes, as a group
/// wildcard like the private-group rule. The wildcard rows add the retired
/// Curve groups (50xx,xxxx).
pub(super) fn remove_repeating_groups(dataset: &mut Dataset, result: &mut AnonymizeResult) {
    let repeating_tags: Vec<DicomTag> = dataset
        .iter()
        .map(|element| element.tag())
        .filter(|tag| is_overlay_group(tag.group) || table::pattern_removes(*tag))
        .collect();
    for tag in repeating_tags {
        if dataset.remove_element(tag).is_some() {
            result.tags_deleted += 1;
        }
    }
}
