//! Subject identifier patterns and the dual write (SUNRISE-II v1.0 §6.1).
use super::{SubjectIdError, SubjectIdPattern, PATIENT_NAME_AND_ID};
use ritk_dicom::dataset::{Dataset, DicomTag, VR};

const SUNRISE: &str = r"^S2-\d{2}-\d{3}$";

#[test]
fn sunrise_pattern_accepts_only_whole_ascii_codes() {
    let pattern = SubjectIdPattern::new(SUNRISE).expect("pattern");
    assert!(pattern.validate("S2-01-001").is_ok());
    for (entry, error) in [
        ("S2-01-0011", SubjectIdError::Format),
        ("xS2-01-001", SubjectIdError::Format),
        ("s2-01-001", SubjectIdError::Format),
        ("S2-0١-001", SubjectIdError::Representation),
        ("S2-01-001 ", SubjectIdError::Representation),
        ("S2-01-001\\X", SubjectIdError::Representation),
        ("S2^01", SubjectIdError::Representation),
        ("", SubjectIdError::Representation),
    ] {
        assert_eq!(
            pattern.validate(entry).err(),
            Some(error),
            "entry {entry:?}"
        );
    }
}

#[test]
fn unanchored_patterns_still_match_the_whole_entry() {
    let pattern = SubjectIdPattern::new(r"\d{3}").expect("pattern");
    assert!(pattern.validate("123").is_ok());
    assert_eq!(pattern.validate("A123").err(), Some(SubjectIdError::Format));
    assert_eq!(pattern.as_str(), r"\d{3}");
}

/// Wrapped as `^(?:P)$`, an unbalanced `P` closes the group early and
/// leaves an unanchored alternative (`^(?:S2)|(.*)$` accepts anything).
#[test]
fn unbalanced_patterns_cannot_escape_the_anchors() {
    for pattern in [r"S2)|(.*", r"S2-\d{2})|(\d", r"S2-\d{2}-\d{3})|(?:"] {
        assert_eq!(
            SubjectIdPattern::new(pattern).err(),
            Some(SubjectIdError::Pattern),
            "pattern {pattern:?}"
        );
    }
}

#[test]
fn custom_patterns_configure_other_protocols_and_bad_ones_are_refused() {
    let pattern = SubjectIdPattern::new(r"TRIAL[A-Z]{2}-\d+").expect("pattern");
    assert!(pattern.validate("TRIALAB-7").is_ok());
    assert_eq!(
        SubjectIdPattern::new("(").err(),
        Some(SubjectIdError::Pattern)
    );
}

#[test]
fn one_identifier_is_written_identically_to_both_targets() {
    let id = SubjectIdPattern::new(SUNRISE)
        .and_then(|p| p.validate("S2-01-004"))
        .expect("valid code");
    let mut data = Dataset::new();
    data.put_value(DicomTag::new(0x0010, 0x0020), VR::LO, "MRN-77");
    assert_eq!(
        id.first_mismatch(&data, &PATIENT_NAME_AND_ID),
        Some(DicomTag::new(0x0010, 0x0010))
    );
    id.write_to(&mut data, &PATIENT_NAME_AND_ID);
    assert_eq!(id.first_mismatch(&data, &PATIENT_NAME_AND_ID), None);
    for (tag, vr) in PATIENT_NAME_AND_ID {
        let element = data.get(tag).expect("written");
        assert_eq!(element.vr(), vr);
        assert_eq!(element.to_str().expect("text"), "S2-01-004");
    }
    data.put_value(DicomTag::new(0x0010, 0x0010), VR::LO, "S2-01-004");
    assert_eq!(
        id.first_mismatch(&data, &PATIENT_NAME_AND_ID),
        Some(DicomTag::new(0x0010, 0x0010)),
        "a target with the wrong VR does not hold the identifier"
    );
}

#[test]
fn debug_and_errors_never_show_the_identifier() {
    let pattern = SubjectIdPattern::new(SUNRISE).expect("pattern");
    let id = pattern.validate("S2-09-123").expect("valid");
    assert!(!format!("{id:?}").contains("S2-09"));
    let error = pattern.validate("MRN123456").expect_err("refused");
    assert!(!error.to_string().contains("MRN"));
}
