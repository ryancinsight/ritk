//! Value-free verification diagnostics for nested and overlapping matches.
use super::{
    build_object, verify_dicom_file, write_to_temp, DataElement, Dataset, DicomTag, PrimitiveValue,
    VerifyIssue, VerifyOptions, VR,
};

#[test]
fn verification_diagnostics_omit_uid_values_and_free_form_error_details() {
    let sensitive = "Smith_John_MRN12345";
    let geometry_tag = DicomTag::new(0x7FE0, 0x0010);
    for (issue, expected) in [
        (
            VerifyIssue::ParseFailure(sensitive.into()),
            "DICOM parse failure",
        ),
        (
            VerifyIssue::InvalidUid {
                tag: "StudyInstanceUID".into(),
                value: sensitive.into(),
            },
            "invalid UID at StudyInstanceUID",
        ),
        (
            VerifyIssue::UidMismatch {
                tag: "SeriesInstanceUID".into(),
                expected: sensitive.into(),
                found: sensitive.into(),
            },
            "UID mismatch at SeriesInstanceUID",
        ),
        (
            VerifyIssue::DuplicateSopInstanceUid {
                value: sensitive.into(),
            },
            "duplicate SOPInstanceUID",
        ),
        (
            VerifyIssue::ResidualIdentifier {
                tag: "PatientID".into(),
                value: sensitive.into(),
            },
            "residual identifier at PatientID",
        ),
        (
            VerifyIssue::GeometryMismatch {
                tag: geometry_tag,
                detail: sensitive.into(),
            },
            "pixel geometry mismatch at (7FE0,0010)",
        ),
    ] {
        assert_eq!(issue.to_string(), expected);
    }
}

fn leak_options(values: &[&str]) -> VerifyOptions {
    VerifyOptions {
        prohibited_values: values.iter().map(|value| (*value).to_owned()).collect(),
        ..Default::default()
    }
}

#[test]
fn a_prohibited_value_inside_a_sequence_item_is_reported() -> anyhow::Result<()> {
    let mut item = Dataset::new();
    item.put(DataElement::new(
        DicomTag::new(0x0040, 0xA123),
        VR::PN,
        PrimitiveValue::from("Doe^John"),
    ));
    let mut obj = build_object("1.2.3.4.5.6", "1.2.3.4.5.7", "1.2.3.4.5.8");
    obj.put(DataElement::new(
        DicomTag::new(0x0040, 0xA730),
        VR::SQ,
        ritk_dicom::dataset::Sequence::from(vec![item]),
    ));
    let path = write_to_temp(&obj, "nested.dcm");

    let report = verify_dicom_file(&path, &leak_options(&["Doe^John"]))?;

    assert_eq!(
        report.issues,
        [VerifyIssue::PatientLeak {
            tag: DicomTag::new(0x0040, 0xA123)
        }]
    );
    Ok(())
}

#[test]
fn a_short_identifier_is_found_as_a_word_and_not_inside_uids_or_numbers() -> anyhow::Result<()> {
    let mut obj = build_object("1.2.3.4.5.6", "1.2.3.4.5.7", "1.2.3.4.5.8");
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x103E),
        VR::LO,
        PrimitiveValue::from("series 17 axial 740"),
    ));
    let path = write_to_temp(&obj, "short.dcm");

    for inside in ["7", "74", "40"] {
        let report = verify_dicom_file(&path, &leak_options(&[inside]))?;
        assert_eq!(
            report.issues,
            [],
            "{inside} adjoins a digit wherever it occurs"
        );
    }

    let word = verify_dicom_file(&path, &leak_options(&["17"]))?;
    assert_eq!(
        word.issues,
        [VerifyIssue::PatientLeak {
            tag: DicomTag::new(0x0008, 0x103E)
        }]
    );
    Ok(())
}

#[test]
fn an_empty_prohibited_value_matches_nothing() -> anyhow::Result<()> {
    let mut obj = build_object("1.2.3.4.5.6", "1.2.3.4.5.7", "1.2.3.4.5.8");
    // Between the space and the hyphen an empty string has no letter or digit
    // on either side, so only the emptiness rule keeps it from matching.
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x103E),
        VR::LO,
        PrimitiveValue::from("ward - 7"),
    ));
    let path = write_to_temp(&obj, "empty.dcm");
    let report = verify_dicom_file(&path, &leak_options(&[""]))?;
    assert_eq!(report.issues, []);
    Ok(())
}

#[test]
fn an_occurrence_overlapping_a_rejected_one_is_still_found() -> anyhow::Result<()> {
    let mut obj = build_object("1.2.3.4.5.6", "1.2.3.4.5.7", "1.2.3.4.5.8");
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x103E),
        VR::LO,
        PrimitiveValue::from("112-12-12"),
    ));
    let path = write_to_temp(&obj, "overlap.dcm");

    let report = verify_dicom_file(&path, &leak_options(&["12-12"]))?;

    assert_eq!(
        report.issues,
        [VerifyIssue::PatientLeak {
            tag: DicomTag::new(0x0008, 0x103E)
        }]
    );
    Ok(())
}

#[test]
fn a_uid_or_date_is_leaked_only_as_a_whole_value() -> anyhow::Result<()> {
    let mut obj = build_object("1.2.3.4.5.6", "1.2.3.4.5.7", "1.2.3.4.5.8");
    obj.put(DataElement::new(
        DicomTag::new(0x0010, 0x0030),
        VR::DA,
        PrimitiveValue::from("19750101"),
    ));
    let path = write_to_temp(&obj, "values.dcm");

    for (whole, tag) in [
        ("19750101", DicomTag::new(0x0010, 0x0030)),
        ("1.2.3.4.5.7", DicomTag::new(0x0020, 0x000E)),
    ] {
        let report = verify_dicom_file(&path, &leak_options(&[whole]))?;
        assert_eq!(report.issues, [VerifyIssue::PatientLeak { tag }]);
    }
    for part in ["7", "1975", "1.2.3"] {
        let report = verify_dicom_file(&path, &leak_options(&[part]))?;
        assert_eq!(report.issues, [], "{part} is only part of a value");
    }
    Ok(())
}
