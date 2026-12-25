//! SUNRISE-II request v1.0 §§4–6 on synthetic CT objects (no patient data).
//! Cases S2-01-001 to S2-01-006 vary where the Table A identifiers sit.
use super::{SunriseIiProfile, SunriseIiSession};
use crate::format::dicom::anonymize::verify::VerifyIssue;
use crate::format::dicom::anonymize::{SubjectIdError, TagAction};
use ritk_dicom::dataset::{
    DataElement, Dataset, DicomFile, DicomTag as Tag, FileMetaBuilder, Length, PrimitiveValue,
    Sequence, Value, VR,
};

const CLASS: &str = "1.2.840.10008.5.1.4.1.1.2";
const NAME: Tag = Tag::new(0x0010, 0x0010);
const ID: Tag = Tag::new(0x0010, 0x0020);
const PRIVATE: Tag = Tag::new(0x0029, 0x1010);
const REFERENCED_IMAGES: Tag = Tag::new(0x0008, 0x1140);

fn ct(instance: u16) -> DicomFile {
    let mut data = Dataset::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0005, VR::CS, "ISO_IR 100"),
        (0x0008, 0x0008, VR::CS, "ORIGINAL\\PRIMARY\\AXIAL"),
        (0x0008, 0x0016, VR::UI, CLASS),
        (0x0008, 0x0020, VR::DA, "20240311"),
        (0x0008, 0x0030, VR::TM, "101500"),
        (0x0008, 0x0060, VR::CS, "CT"),
        (0x0020, 0x000D, VR::UI, "1.2.826.0.1.3680043.2.1125.1"),
        (0x0020, 0x000E, VR::UI, "1.2.826.0.1.3680043.2.1125.1.2"),
        (0x0020, 0x0011, VR::IS, "2"),
        (0x0020, 0x0032, VR::DS, "-125\\-125\\40.5"),
        (0x0020, 0x0037, VR::DS, "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, VR::CS, "MONOCHROME2"),
        (0x0028, 0x0030, VR::DS, "0.488\\0.488"),
        (0x0028, 0x1050, VR::DS, "40"),
        (0x0028, 0x1051, VR::DS, "400"),
        (0x0028, 0x1052, VR::DS, "-1024"),
        (0x0028, 0x1053, VR::DS, "1"),
        (0x0010, 0x0010, VR::PN, "Synthetic^Person"),
        (0x0010, 0x0020, VR::LO, "MRN-0001"),
    ] {
        data.put_value(Tag::new(group, element), vr, value);
    }
    let sop = format!("1.2.826.0.1.3680043.2.1125.1.2.{instance}");
    data.put_value(Tag::new(0x0008, 0x0018), VR::UI, sop.as_str());
    data.put_value(
        Tag::new(0x0020, 0x0013),
        VR::IS,
        instance.to_string().as_str(),
    );
    for (element, value) in [(0x0002, 1), (0x0010, 2), (0x0011, 2), (0x0100, 16)] {
        data.put_value(
            Tag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value as u16),
        );
    }
    for (element, value) in [(0x0101, 12), (0x0102, 11), (0x0103, 1)] {
        data.put_value(
            Tag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value as u16),
        );
    }
    data.put_value(
        Tag::new(0x7FE0, 0x0010),
        VR::OW,
        vec![0x18_u8, 0xFC, 0, 0, 1, 0, 0xFF, 0xFF],
    );
    data.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(CLASS)
            .media_storage_sop_instance_uid(sop)
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("synthetic metadata valid")
}

fn fill_table_a(data: &mut Dataset) {
    for &(tag, vr) in &SunriseIiProfile::TABLE_A_EMPTY {
        data.put_value(tag, vr, if vr == VR::DA { "19700101" } else { "X1" });
    }
    for &tag in SunriseIiProfile::TABLE_A_REMOVE
        .iter()
        .chain(&SunriseIiProfile::FREE_TEXT_REMOVE)
    {
        if !matches!(
            (tag.group, tag.element),
            (0x0010, 0x1002) | (0x0008, 0x1032) | (0x0032, 0x1064) | (0x0040, 0x0008)
        ) {
            data.put_value(tag, VR::LO, "Synthetic Identifier");
        }
    }
}

fn item(data: Dataset) -> Value {
    Value::Sequence(Sequence::new(vec![data], Length::Undefined))
}

/// Case 1: top level. 2: nested item. 3: Empty attributes absent at the
/// source. 4: private groups at two depths. 5: identifier sequences.
/// 6: every one of them together.
fn case(number: u16) -> DicomFile {
    let mut object = ct(number);
    let mut nested = Dataset::new();
    nested.put_value(
        Tag::new(0x0008, 0x1155),
        VR::UI,
        "1.2.826.0.1.3680043.2.1125.9",
    );
    if matches!(number, 1 | 6) {
        fill_table_a(&mut object);
    }
    if matches!(number, 2 | 6) {
        fill_table_a(&mut nested);
    }
    if matches!(number, 4 | 6) {
        object.put_value(Tag::new(0x0029, 0x0010), VR::LO, "VENDOR");
        object.put_value(PRIVATE, VR::LO, "Synthetic Private");
        nested.put_value(Tag::new(0x0009, 0x1001), VR::LO, "Synthetic Private");
    }
    if matches!(number, 5 | 6) {
        let mut other = Dataset::new();
        other.put_value(ID, VR::LO, "OTHER-ID");
        object.put(DataElement::new(
            Tag::new(0x0010, 0x1002),
            VR::SQ,
            item(other),
        ));
        let mut code = Dataset::new();
        code.put_value(Tag::new(0x0008, 0x0104), VR::LO, "Synthetic Procedure");
        object.put(DataElement::new(
            Tag::new(0x0008, 0x1032),
            VR::SQ,
            item(code),
        ));
    }
    object.put(DataElement::new(REFERENCED_IMAGES, VR::SQ, item(nested)));
    object
}

fn session(code: &str) -> SunriseIiSession {
    let profile = SunriseIiProfile::default();
    let id = profile.subject_id(code).expect("valid code");
    profile.session(id).expect("salt")
}

#[test]
fn cases_one_to_six_leave_no_table_a_tag_and_one_code_in_both_targets() {
    for number in 1..=6 {
        let code = format!("S2-01-00{number}");
        let session = session(&code);
        let source = case(number);
        let (copy, _) = session.anonymize(source.clone()).expect("anonymized");
        assert_eq!(session.verify(&source, &copy), [], "case {code}");
        for tag in [NAME, ID] {
            assert_eq!(
                copy.element(tag).expect("target").to_str().expect("text"),
                code
            );
        }
        for (tag, _) in SunriseIiProfile::TABLE_A_EMPTY {
            assert!(copy
                .element(tag)
                .expect("kept")
                .to_bytes()
                .expect("bytes")
                .is_empty());
        }
        for tag in SunriseIiProfile::TABLE_A_REMOVE {
            assert!(copy.get(tag).is_none(), "case {code} kept {tag}");
        }
        let nested = copy
            .element(REFERENCED_IMAGES)
            .expect("kept")
            .value()
            .items()
            .expect("items")[0]
            .clone();
        assert!(nested.iter().all(
            |e| e.tag().group & 1 == 0 && !SunriseIiProfile::TABLE_A_REMOVE.contains(&e.tag())
        ));
        assert!(copy.iter().all(|e| e.tag().group & 1 == 0));
        assert_eq!(
            copy.get(Tag::new(0x7FE0, 0x0010)),
            source.get(Tag::new(0x7FE0, 0x0010))
        );
    }
}

#[test]
fn a_batch_keeps_one_study_and_series_mapping_and_rejects_a_divergent_copy() {
    let session = session("S2-01-007");
    let sources = [case(1), case(2), case(3)];
    let copies: Vec<DicomFile> = sources
        .iter()
        .map(|s| session.anonymize(s.clone()).expect("copy").0)
        .collect();
    assert_eq!(session.verify_batch(sources.iter().zip(&copies)), []);
    let series = Tag::new(0x0020, 0x000E);
    let mut split = copies.clone();
    split[2].put_value(series, VR::UI, "2.25.1234");
    assert_eq!(
        session.verify_batch(sources.iter().zip(&split)),
        [(3, VerifyIssue::UidMappingInconsistent { tag: series })]
    );
}

#[test]
fn verify_fails_when_table_b_is_stripped_or_clock_geometry_or_meta_uids_change() {
    let session = session("S2-01-008");
    let source = case(6);
    let (copy, _) = session.anonymize(source.clone()).expect("copy");
    let date = Tag::new(0x0008, 0x0020);
    let slope = Tag::new(0x0028, 0x1053);
    let mut stripped = copy.clone();
    stripped.remove_element(Tag::new(0x0028, 0x0030));
    stripped.put(DataElement::new(date, VR::DA, PrimitiveValue::Empty));
    stripped.put_value(slope, VR::DS, "1.0");
    stripped.update_meta(|m| m.media_storage_sop_class_uid = "1.2.840.10008.5.1.4.1.1.4".into());
    let issues = session.verify(&source, &stripped);
    for expected in [
        VerifyIssue::RequiredAttributeMissing {
            tag: Tag::new(0x0028, 0x0030),
        },
        VerifyIssue::RequiredAttributeMissing { tag: date },
        VerifyIssue::RetainedValueChanged { tag: date },
        VerifyIssue::RetainedValueChanged { tag: slope },
    ] {
        assert!(
            issues.contains(&expected),
            "missing {expected:?} in {issues:?}"
        );
    }
    assert!(issues.iter().any(
        |i| matches!(i, VerifyIssue::UidMismatch { tag, .. } if tag == "MediaStorageSOPClassUID")
    ));
    for issue in &issues {
        let text = issue.to_string();
        assert!(!text.contains("2024") && !text.contains("S2-01"), "{text}");
    }
}

/// §6.3: a copy that keeps the source Study, Series and SOP Instance UIDs
/// maps them one to one, so only the replacement check can reject it.
#[test]
fn verify_fails_when_study_series_or_instance_uids_are_kept() {
    let session = session("S2-01-012");
    let source = case(2);
    let (mut copy, _) = session.anonymize(source.clone()).expect("copy");
    for tag in SunriseIiProfile::REPLACED_UIDS {
        copy.put(source.element(tag).expect("source UID").clone());
    }
    let issues = session.verify(&source, &copy);
    for tag in SunriseIiProfile::REPLACED_UIDS {
        assert!(
            issues.contains(&VerifyIssue::ValueNotReplaced { tag }),
            "{tag} in {issues:?}"
        );
    }
    let kept = [source.clone(), source.clone()];
    let copies = [copy.clone(), copy];
    assert!(session
        .verify_batch(kept.iter().zip(&copies))
        .iter()
        .all(|(_, issue)| !matches!(issue, VerifyIssue::UidMappingInconsistent { .. })));
}

#[test]
fn verify_flags_a_leaked_identifier_private_tag_and_wrong_code() {
    let session = session("S2-01-009");
    let source = case(1);
    let (mut copy, _) = session.anonymize(source.clone()).expect("copy");
    copy.put_value(Tag::new(0x0008, 0x0080), VR::LO, "Synthetic Hospital");
    copy.put_value(PRIVATE, VR::LO, "Synthetic Private");
    copy.put_value(Tag::new(0x0008, 0x0050), VR::SH, "ACC");
    copy.put_value(NAME, VR::PN, "S2-01-010");
    let issues = session.verify(&source, &copy);
    for expected in [
        VerifyIssue::ActionNotApplied {
            tag: Tag::new(0x0008, 0x0080),
            action: TagAction::Remove,
        },
        VerifyIssue::ActionNotApplied {
            tag: PRIVATE,
            action: TagAction::Remove,
        },
        VerifyIssue::ActionNotApplied {
            tag: Tag::new(0x0008, 0x0050),
            action: TagAction::Empty,
        },
        VerifyIssue::RequiredAttributeMissing { tag: NAME },
    ] {
        assert!(issues.contains(&expected), "missing {expected:?}");
    }
}

#[test]
fn transfer_syntax_allowlist_and_configurable_code_format() {
    let session = session("S2-01-011");
    let source = case(1);
    let (mut copy, _) = session.anonymize(source.clone()).expect("copy");
    for uid in ["1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.50"] {
        copy.update_meta(|m| m.transfer_syntax = uid.into());
        assert!(session
            .verify(&source, &copy)
            .contains(&VerifyIssue::TransferSyntaxNotAllowed { uid: uid.into() }));
    }
    let profile = SunriseIiProfile::with_subject_id_pattern(r"S3-[A-Z]\d{4}").expect("pattern");
    assert!(profile.subject_id("S3-A0001").is_ok());
    assert_eq!(
        profile.subject_id("S2-01-001").err(),
        Some(SubjectIdError::Format)
    );
    assert_eq!(
        SunriseIiProfile::default().subject_id("S2-1-001").err(),
        Some(SubjectIdError::Format)
    );
}

/// §6.5: the five receiver encodings pass; lossy JPEG, JPEG-LS near-lossless,
/// JPEG 2000 (both modes), HT-JPEG 2000 and non-first-order JPEG Lossless fail.
#[test]
fn receiver_allowlist_admits_exactly_the_five_section_6_5_syntaxes() {
    let policy = SunriseIiProfile::transfer_syntaxes();
    for (uid, allowed) in [
        ("1.2.840.10008.1.2", true),
        ("1.2.840.10008.1.2.1", true),
        ("1.2.840.10008.1.2.5", true),
        ("1.2.840.10008.1.2.4.70", true),
        ("1.2.840.10008.1.2.4.80", true),
        ("1.2.840.10008.1.2.4.50", false),
        ("1.2.840.10008.1.2.4.51", false),
        ("1.2.840.10008.1.2.4.57", false),
        ("1.2.840.10008.1.2.4.81", false),
        ("1.2.840.10008.1.2.4.90", false),
        ("1.2.840.10008.1.2.4.91", false),
        ("1.2.840.10008.1.2.4.201", false),
        ("1.2.840.10008.1.2.2", false),
    ] {
        assert_eq!(
            policy.allows(&ritk_dicom::TransferSyntaxKind::from_uid(uid)),
            allowed,
            "{uid}"
        );
    }
}

/// The operator-facing format and the error that quotes it come from the
/// profile, and every digit placeholder admits a digit.
#[test]
fn operator_format_hint_matches_the_default_pattern() {
    let profile = SunriseIiProfile::default();
    let example = SunriseIiProfile::SUBJECT_ID_FORMAT.replace('N', "7");
    assert!(profile.subject_id(&example).is_ok());
    assert!(profile
        .subject_id(SunriseIiProfile::SUBJECT_ID_FORMAT)
        .is_err());
    let message = crate::format::dicom::anonymize::CodedExportError::Code.to_string();
    assert!(
        message.contains(SunriseIiProfile::SUBJECT_ID_FORMAT),
        "{message}"
    );
}
