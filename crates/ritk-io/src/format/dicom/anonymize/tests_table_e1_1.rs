//! Conformance of the profiles with the static Table E.1-1 rows (#1362,
//! #1363, #1364, #1365).
//!
//! Each row's Basic Profile code (PS3.15 Annex E Table E.1-1, codes defined
//! in E.1.1) must resolve to one effective action in every profile, and an
//! export must show that action on readback for the attribute both at the
//! top level and inside a sequence item.

use std::path::Path;

use super::profile::table::{self, BasicCode, RowOptions, TableRow};
use super::tests_verify::build_object;
use super::verify::{verify_dicom_file, VerifyOptions};
use super::{anonymize_object, AnonymizationProfile, AnonymizeOptions, TagAction};
use crate::format::overlay::{is_curve_group, is_overlay_group};
use ritk_dicom::dataset::{
    DataElement, Dataset, DicomFile, DicomTag, PrimitiveValue, Sequence, Value, VR,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const PROFILES: [AnonymizationProfile; 4] = [
    AnonymizationProfile::Basic,
    AnonymizationProfile::BasicReplaceUids,
    AnonymizationProfile::Aggressive,
    AnonymizationProfile::Enhanced,
];
/// Anatomic Region Sequence: no row acts on it, so the walk reaches the
/// attribute planted in its item.
const CARRIER: DicomTag = DicomTag::new(0x0008, 0x2218);
const ROWS: DicomTag = DicomTag::new(0x0028, 0x0010);
const REFERENCED_SOP_INSTANCE_UID: DicomTag = DicomTag::new(0x0008, 0x1155);

#[test]
fn table_rows_are_in_strictly_ascending_tag_order() {
    let tags: Vec<DicomTag> = table::rows().map(|row| row.tag).collect();
    assert_eq!(tags.len(), 512);
    for pair in tags.windows(2) {
        assert!(pair[0] < pair[1], "{:?} then {:?}", pair[0], pair[1]);
    }
}

#[test]
fn every_table_e11_row_has_an_action() {
    for profile in PROFILES {
        let options = profile.row_options();
        let actions = profile.tag_actions();
        for row in table::rows() {
            let effective: Vec<TagAction> = actions
                .iter()
                .filter(|(tag, _)| *tag == row.tag)
                .map(|(_, action)| *action)
                .collect();
            assert_eq!(
                effective,
                [row.action(options)],
                "{profile:?} {} {}",
                row.tag,
                row.name
            );
        }
    }
}

/// The note to PS3.15 Table E.1-1 picks among a combined code's actions by
/// the attribute's type in the IOD. Without the IOD, Z serves X/Z and X/Z/D
/// (private, and conformant for Type 2 and 3); X/D stays X.
#[test]
fn combined_codes_take_the_private_action_most_iod_types_allow() {
    for replaces_uids in [false, true] {
        for code in [BasicCode::X, BasicCode::XOrD] {
            assert_eq!(code.action(replaces_uids), TagAction::Remove, "{code:?}");
        }
        for code in [
            BasicCode::Z,
            BasicCode::XOrZ,
            BasicCode::ZOrD,
            BasicCode::XOrZOrD,
        ] {
            assert_eq!(code.action(replaces_uids), TagAction::Empty, "{code:?}");
        }
        assert_eq!(BasicCode::D.action(replaces_uids), TagAction::Dummy);
        // U* is met by remapping the contained instance UIDs in the walk.
        assert_eq!(
            BasicCode::XOrZOrUStar.action(replaces_uids),
            TagAction::Keep
        );
    }
    assert_eq!(BasicCode::U.action(false), TagAction::Keep);
    assert_eq!(BasicCode::U.action(true), TagAction::ReplaceUid);
    // X/Z: the Type 2 Acquisition Context Sequence of the enhanced IODs
    // stays, without items, in every profile.
    let acquisition_context = DicomTag::new(0x0040, 0x0555);
    for profile in PROFILES {
        assert!(profile
            .tag_actions()
            .contains(&(acquisition_context, TagAction::Empty)));
    }
}

#[test]
fn image_comments_and_image_presentation_comments_are_both_removed() {
    // #1316: (0028,4000) once carried the label of (0020,4000).
    for profile in PROFILES {
        let actions = profile.tag_actions();
        for tag in [DicomTag::new(0x0020, 0x4000), DicomTag::new(0x0028, 0x4000)] {
            assert!(
                actions.contains(&(tag, TagAction::Remove)),
                "{profile:?} {tag}"
            );
        }
    }
}

/// The wildcard rows (50xx,xxxx), (60xx,3000) and (60xx,4000), all X, act
/// through the whole-group removal of the even curve and overlay groups.
#[test]
fn wildcard_rows_remove_curve_groups_and_overlay_data_and_comments() {
    for group in [0x5000, 0x501E, 0x6000, 0x6002] {
        assert!(
            is_curve_group(group) || is_overlay_group(group),
            "{group:04X}"
        );
    }
    // Odd groups are private, and 5020 lies past the sixteen curve groups.
    for group in [0x5001, 0x5020, 0x50FE, 0x4000, 0x0008] {
        assert!(!is_curve_group(group), "{group:04X}");
    }
    let mut object = build_object("2.25.50", "2.25.51", "2.25.52");
    object.put_value(DicomTag::new(0x5000, 0x0005), VR::US, 1_u16); // Curve Dimensions
    object.put_value(DicomTag::new(0x5002, 0x2500), VR::LO, "curve by Doe"); // Curve Label
    object.put_value(DicomTag::new(0x6000, 0x4000), VR::LT, "overlay by Doe"); // Overlay Comments
    let (output, _) =
        anonymize_object(object, &AnonymizeOptions::default()).expect("anonymization succeeds");
    assert!(output.iter().all(|element| {
        let group = element.tag().group;
        !is_curve_group(group) && !is_overlay_group(group)
    }));
}

/// A source value of `vr` that is unique to `tag`, and the text the leak
/// scan must not find after an action that discards it.
fn source_value(tag: DicomTag, vr: VR) -> (Value, Option<String>) {
    let token = format!("SRC{:04X}{:04X}", tag.group, tag.element);
    let uid = format!("1.2.826.0.1.3680043.10.{}.{}", tag.group, tag.element);
    let text = |value: &str| Value::Primitive(PrimitiveValue::from(value));
    match vr {
        VR::DA => (text("20240102"), Some("20240102".to_owned())),
        VR::DT => (text("20240102030405"), Some("20240102030405".to_owned())),
        VR::TM => (text("030405"), None),
        VR::AS => (text("045Y"), None),
        VR::DS => (text("12.5"), None),
        VR::IS => (text("7"), None),
        VR::US => (Value::Primitive(PrimitiveValue::from(7_u16)), None),
        VR::UR => (
            text("https://example.org/src"),
            Some("https://example.org/src".to_owned()),
        ),
        VR::UI => (text(&uid), Some(uid)),
        VR::OB | VR::UN => {
            let bytes = format!("{token}!").into_bytes();
            (Value::Primitive(PrimitiveValue::from(bytes)), Some(token))
        }
        VR::SQ => {
            let item = Dataset::from_elements([
                DataElement::new(ROWS, VR::US, PrimitiveValue::from(512_u16)),
                DataElement::new(
                    REFERENCED_SOP_INSTANCE_UID,
                    VR::UI,
                    PrimitiveValue::from(uid.as_str()),
                ),
            ]);
            (Value::Sequence(Sequence::from(vec![item])), Some(uid))
        }
        _ => (text(&token), Some(token)),
    }
}

/// Text of a primitive element, without padding.
fn text_of(element: &DataElement) -> String {
    element
        .to_str()
        .map(|text| text.trim_end_matches(['\0', ' ']).to_owned())
        .unwrap_or_default()
}

/// Check the effective action of `row` on `dataset` under a profile that
/// applies `options`, returning a failure.
fn check(
    dataset: &Dataset,
    row: &TableRow,
    options: RowOptions,
    source: &Value,
    uid_map: &std::collections::HashMap<String, String>,
    place: &str,
) -> Option<String> {
    let action = row.action(options);
    let fail = |what: &str| format!("{} {} {place}: {what}", row.tag, row.name);
    let element = dataset.get(row.tag);
    let Some(element) = element else {
        return (action != TagAction::Remove && row.tag.group != 0x0002).then(|| fail("absent"));
    };
    let items = element.items();
    let mapped = |text: &str| uid_map.get(text).cloned();
    let source_text = match source {
        Value::Primitive(value) => value.to_str().into_owned(),
        _ => String::new(),
    };
    match action {
        TagAction::Remove => Some(fail("present after X")),
        TagAction::Empty => match items {
            Some(items) if !items.is_empty() => Some(fail("items after Z")),
            Some(_) => None,
            None => (!text_of(element).is_empty()
                || element.to_bytes().is_ok_and(|b| !b.is_empty()))
            .then(|| fail("value after Z")),
        },
        TagAction::Dummy => match items {
            Some([item]) if item.iter().next().is_none() => None,
            Some(_) => Some(fail("D sequence is not one empty item")),
            None if row.vr == VR::UI => (Some(text_of(element)) != mapped(&source_text))
                .then(|| fail("D UID is not the consistent replacement")),
            None => {
                let bytes = element.to_bytes().map(|b| b.to_vec()).unwrap_or_default();
                let unchanged = text_of(element) == source_text && !source_text.is_empty();
                (bytes.is_empty() || unchanged).then(|| fail("D value is empty or unchanged"))
            }
        },
        TagAction::ReplaceUid => (Some(text_of(element)) != mapped(&source_text))
            .then(|| fail("U value is not the shared uid_map replacement")),
        TagAction::Keep => match source {
            // X/Z/U*: the sequence stays, and its contained UID is remapped
            // wherever the profile replaces UIDs.
            Value::Sequence(sequence) => {
                let nested = items
                    .and_then(|items| items.first())
                    .and_then(|item| item.get(REFERENCED_SOP_INSTANCE_UID))
                    .map(text_of);
                let expected = sequence
                    .items()
                    .first()
                    .and_then(|item| item.get(REFERENCED_SOP_INSTANCE_UID))
                    .map(text_of)
                    .and_then(|uid| {
                        if options.retain_uids {
                            Some(uid)
                        } else {
                            mapped(&uid)
                        }
                    });
                (nested.is_none() || nested != expected).then(|| fail("U* UID not as expected"))
            }
            // A retained UID or a date kept by the full-dates option.
            _ => (text_of(element) != source_text.trim_end_matches(['\0', ' ']))
                .then(|| fail("kept value changed")),
        },
    }
}

/// Export one object carrying `row` at the top level and in a carrier item
/// under `profile`.
fn export_row(
    profile: &AnonymizationProfile,
    row: &TableRow,
    dir: &Path,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let (source, prohibited) = source_value(row.tag, row.vr);
    let mut object: DicomFile = build_object("2.25.1362", "2.25.1363", "2.25.1364");
    object.put(DataElement::new(row.tag, row.vr, source.clone()));
    let item = Dataset::from_elements([DataElement::new(row.tag, row.vr, source.clone())]);
    object.put(DataElement::new(
        CARRIER,
        VR::SQ,
        Value::Sequence(Sequence::from(vec![item])),
    ));
    let row_options = profile.row_options();
    let options = AnonymizeOptions::with_fresh_salt(profile.clone())?;
    let (output, result) = anonymize_object(object, &options).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{:04X}{:04X}.dcm", row.tag.group, row.tag.element));
    output.write_to_file(&path)?;
    let readback = DicomFile::open(&path)?;
    let mut failures = Vec::new();
    failures.extend(check(
        &readback,
        row,
        row_options,
        &source,
        &result.uid_map,
        "top level",
    ));
    let carrier_item = readback
        .get(CARRIER)
        .and_then(|carrier| carrier.items())
        .and_then(|items| items.first());
    match carrier_item {
        Some(item) => failures.extend(check(
            item,
            row,
            row_options,
            &source,
            &result.uid_map,
            "in an item",
        )),
        None => failures.push(format!("{} {}: carrier item lost", row.tag, row.name)),
    }
    let discards = !matches!(row.action(row_options), TagAction::Keep);
    // A kept X/Z/U* sequence still hides its referenced UID where UIDs are
    // replaced; under Retain UIDs the UID is meant to stay.
    let remaps_nested = row.vr == VR::SQ && !row_options.retain_uids;
    if let Some(value) = prohibited.filter(|_| discards || remaps_nested) {
        let verify = VerifyOptions {
            prohibited_values: vec![value],
            ..VerifyOptions::default()
        };
        let report = verify_dicom_file(&path, &verify)?;
        if !report.issues.is_empty() {
            failures.push(format!(
                "{} {}: verify found {:?}",
                row.tag, row.name, report.issues
            ));
        }
    }
    Ok(failures)
}

/// Under Basic, U rows and the dates the full-dates option marks K keep
/// their values, D on a UID still remaps it, and the referenced UIDs of an
/// X/Z/U* sequence are retained; under BasicReplaceUids, U rows and those
/// referenced UIDs remap.
#[test]
fn every_table_e11_row_is_acted_on_at_the_top_level_and_in_a_sequence_item() -> TestResult {
    let dir = tempfile::tempdir()?;
    let mut failures = Vec::new();
    for profile in [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
    ] {
        assert!(profile.tag_actions().iter().all(|(tag, _)| *tag != CARRIER));
        for row in table::rows() {
            failures.extend(
                export_row(&profile, row, dir.path())?
                    .into_iter()
                    .map(|failure| format!("{profile:?} {failure}")),
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
