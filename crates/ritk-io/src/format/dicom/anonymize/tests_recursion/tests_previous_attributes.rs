//! Original-attribute records and encrypted recovery must not survive export.

use super::*;

#[test]
fn enhanced_removes_original_attribute_records_and_encrypted_recovery() {
    const MODIFIED: DicomTag = DicomTag::new(0x0400, 0x0550);
    const NONCONFORMING: DicomTag = DicomTag::new(0x0400, 0x0551);
    const NONCONFORMING_VALUE: DicomTag = DicomTag::new(0x0400, 0x0552);
    const ENCRYPTED: DicomTag = DicomTag::new(0x0400, 0x0500);
    let archive = sequence(
        ORIGINAL_ATTRIBUTES_SEQUENCE,
        vec![Dataset::from_elements([
            text(
                DicomTag::new(0x0400, 0x0564),
                VR::LO,
                "Fictional Audit Source",
            ),
            sequence(
                MODIFIED,
                vec![Dataset::from_elements([text(
                    PATIENT_ID,
                    VR::LO,
                    "ORIGINAL-MRN-SENTINEL",
                )])],
            ),
            sequence(
                NONCONFORMING,
                vec![Dataset::from_elements([DataElement::new(
                    NONCONFORMING_VALUE,
                    VR::OB,
                    PrimitiveValue::from(vec![1_u8, 2]),
                )])],
            ),
        ])],
    );
    let object = with_meta(Dataset::from_elements([
        archive,
        sequence(
            NONCONFORMING,
            vec![Dataset::from_elements([DataElement::new(
                NONCONFORMING_VALUE,
                VR::OB,
                PrimitiveValue::from(vec![3_u8, 4]),
            )])],
        ),
        DataElement::new(
            NONCONFORMING_VALUE,
            VR::OB,
            PrimitiveValue::from(vec![5_u8, 6]),
        ),
        sequence(
            ENCRYPTED,
            vec![Dataset::from_elements([DataElement::new(
                DicomTag::new(0x0400, 0x0520),
                VR::OB,
                PrimitiveValue::from(vec![7_u8, 8]),
            )])],
        ),
        DataElement::new(ROWS, VR::US, PrimitiveValue::from(32_u16)),
    ]));
    let (result, _) =
        anonymize_object(object, &enhanced_options()).expect("fixture export succeeds");
    for tag in [
        ORIGINAL_ATTRIBUTES_SEQUENCE,
        NONCONFORMING,
        NONCONFORMING_VALUE,
        ENCRYPTED,
    ] {
        assert!(result.element(tag).is_err(), "retained {tag:?}");
    }
    assert_eq!(read_item(&result, ROWS).as_deref(), Some("32"));
}
