//! Protocol checks against the source: retention, syntax allowlist, UID
//! mapping, profile actions and the file meta SOP class (PS3.10 Table 7.1-1).
use super::build_object;
use crate::format::dicom::anonymize::verify::{
    check_retention, check_tag_actions, verify_object, RetentionPolicy, TransferSyntaxPolicy,
    UidConsistency, VerifyIssue, VerifyOptions,
};
use crate::format::dicom::anonymize::TagAction;
use ritk_dicom::dataset::{
    DataElement, Dataset, DicomTag, Length, PrimitiveValue, Sequence, Value, VR,
};
use ritk_dicom::TransferSyntaxKind as Syntax;

const STUDY_DATE: DicomTag = DicomTag::new(0x0008, 0x0020);
const CHARSET: DicomTag = DicomTag::new(0x0008, 0x0005);
const SLOPE: DicomTag = DicomTag::new(0x0028, 0x1053);
const SYNTAX: DicomTag = DicomTag::new(0x0002, 0x0010);

#[test]
fn retention_reports_missing_conditional_and_changed_tags_by_number_only() {
    let mut source = build_object("1.2.3", "1.2.3.4", "1.2.3.4.5");
    source.put_value(STUDY_DATE, VR::DA, "20240102");
    source.put_value(CHARSET, VR::CS, "ISO_IR 100");
    source.put_value(SLOPE, VR::DS, "1");
    let mut copy = source.clone();
    let policy = RetentionPolicy {
        required: &[STUDY_DATE, SLOPE, SYNTAX],
        required_if_in_source: &[CHARSET],
        unchanged: &[STUDY_DATE, SLOPE, SYNTAX],
        replaced: &[],
    };
    assert!(check_retention(&source, &copy, &policy).is_empty());

    copy.put(DataElement::new(STUDY_DATE, VR::DA, PrimitiveValue::Empty));
    copy.remove_element(CHARSET);
    copy.put_value(SLOPE, VR::DS, "1.0");
    let issues = check_retention(&source, &copy, &policy);
    assert_eq!(
        issues,
        [
            VerifyIssue::RequiredAttributeMissing { tag: STUDY_DATE },
            VerifyIssue::RequiredAttributeMissing { tag: CHARSET },
            VerifyIssue::RetainedValueChanged { tag: STUDY_DATE },
            VerifyIssue::RetainedValueChanged { tag: SLOPE },
        ]
    );
    for issue in &issues {
        assert!(!issue.to_string().contains("2024"));
    }

    // Absent in the source: the conditional tag is not required in the copy.
    source.remove_element(CHARSET);
    assert!(!check_retention(&source, &copy, &policy)
        .contains(&VerifyIssue::RequiredAttributeMissing { tag: CHARSET }));
}

#[test]
fn retention_reports_identifiers_the_copy_kept_from_the_source() {
    let sop = DicomTag::new(0x0008, 0x0018);
    let meta_sop = DicomTag::new(0x0002, 0x0003);
    let source = build_object("1.2.3", "1.2.3.4", "1.2.3.4.5");
    let policy = RetentionPolicy {
        replaced: &[sop, meta_sop],
        ..RetentionPolicy::default()
    };
    assert_eq!(
        check_retention(&source, &source, &policy),
        [
            VerifyIssue::ValueNotReplaced { tag: sop },
            VerifyIssue::ValueNotReplaced { tag: meta_sop },
        ]
    );
    let mut copy = source.clone();
    copy.put_value(sop, VR::UI, "2.25.7");
    copy.update_meta(|m| m.media_storage_sop_instance_uid = "2.25.7".into());
    assert!(check_retention(&source, &copy, &policy).is_empty());
    // Absence is a `required` finding, not a kept value.
    copy.remove_element(sop);
    assert!(check_retention(&source, &copy, &policy).is_empty());
}

#[test]
fn allowlist_rejects_lossy_and_jpeg_2000_and_accepts_explicit_little_endian() {
    let policy = TransferSyntaxPolicy {
        allowed: &[Syntax::ExplicitVrLittleEndian, Syntax::RleLossless],
    };
    let mut object = build_object("1.2.3", "1.2.3.4", "1.2.3.4.5");
    assert_eq!(policy.check(&object), None);
    for uid in [
        "1.2.840.10008.1.2.4.50",
        "1.2.840.10008.1.2.4.90",
        "1.2.840.10008.1.2.4.91",
        "1.2.999",
    ] {
        object.update_meta(|meta| meta.transfer_syntax = uid.to_owned());
        assert_eq!(
            policy.check(&object),
            Some(VerifyIssue::TransferSyntaxNotAllowed {
                uid: uid.to_owned()
            })
        );
    }
}

#[test]
fn uid_mapping_must_be_one_to_one_across_the_batch() {
    let source = |series: &str, sop: &str| build_object("1.2.3", series, sop);
    let copy = |series: &str, sop: &str| build_object("2.25.9", series, sop);
    let mut batch = UidConsistency::default();
    assert_eq!(
        batch.observe(&source("1.1", "1"), &copy("2.1", "7")),
        Ok(())
    );
    assert_eq!(
        batch.observe(&source("1.1", "2"), &copy("2.1", "8")),
        Ok(())
    );
    assert_eq!(
        batch.observe(&source("1.2", "3"), &copy("2.2", "9")),
        Ok(())
    );
    let series = VerifyIssue::UidMappingInconsistent {
        tag: DicomTag::new(0x0020, 0x000E),
    };
    // One source series split into two, and two source series merged into one.
    assert_eq!(
        batch.observe(&source("1.1", "4"), &copy("2.3", "10")),
        Err(series.clone())
    );
    assert_eq!(
        batch.observe(&source("1.4", "5"), &copy("2.1", "11")),
        Err(series)
    );
    let study = DicomTag::new(0x0020, 0x000D);
    let mut moved = copy("2.1", "12");
    moved.put_value(study, VR::UI, "2.25.10");
    assert_eq!(
        batch.observe(&source("1.1", "6"), &moved),
        Err(VerifyIssue::UidMappingInconsistent { tag: study })
    );
}

#[test]
fn unapplied_actions_are_found_in_nested_items_and_private_groups() {
    let removed = DicomTag::new(0x0008, 0x0080);
    let emptied = DicomTag::new(0x0008, 0x0050);
    let private = DicomTag::new(0x0009, 0x0010);
    let actions = [(emptied, TagAction::Empty), (removed, TagAction::Remove)];
    let mut item = Dataset::new();
    item.put_value(removed, VR::LO, "Hospital");
    item.put_value(private, VR::LO, "Vendor");
    let mut data = Dataset::new();
    data.put(DataElement::new(emptied, VR::SH, PrimitiveValue::Empty));
    data.put(DataElement::new(
        DicomTag::new(0x0040, 0x0275),
        VR::SQ,
        Value::Sequence(Sequence::new(vec![item], Length::Undefined)),
    ));
    assert_eq!(
        check_tag_actions(&data, &actions),
        [
            VerifyIssue::ActionNotApplied {
                tag: removed,
                action: TagAction::Remove
            },
            VerifyIssue::ActionNotApplied {
                tag: private,
                action: TagAction::Remove
            },
        ]
    );
    data.put_value(emptied, VR::SH, "ACC1");
    assert!(
        check_tag_actions(&data, &actions).contains(&VerifyIssue::ActionNotApplied {
            tag: emptied,
            action: TagAction::Empty
        })
    );
}

#[test]
fn file_meta_sop_class_must_match_the_data_set() {
    let mut object = build_object("1.2.3", "1.2.3.4", "1.2.3.4.5");
    let class = DicomTag::new(0x0008, 0x0016);
    object.put_value(class, VR::UI, "1.2.840.10008.5.1.4.1.1.2");
    let path = std::path::Path::new("in-memory");
    assert!(verify_object(&object, path, &VerifyOptions::default()).is_clean());
    object.put_value(class, VR::UI, "1.2.840.10008.5.1.4.1.1.4");
    let report = verify_object(&object, path, &VerifyOptions::default());
    assert!(matches!(
        report.issues.as_slice(),
        [VerifyIssue::UidMismatch { tag, .. }] if tag == "MediaStorageSOPClassUID"
    ));
}
