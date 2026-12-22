use super::{acquisition_stack_key, stack_qualifiers, DiffusionAttribute};
use crate::format::dicom::series::types::AcquisitionStackKey;
use ritk_dicom::dataset::VR;
use ritk_dicom::TransferSyntaxKind;

fn key(echoes: &[i32], temporal: Option<i32>, acquisition: Option<i32>) -> AcquisitionStackKey {
    AcquisitionStackKey {
        echoes: echoes.to_vec(),
        temporal_position: temporal,
        acquisition_number: acquisition,
        ..AcquisitionStackKey::default()
    }
}

#[test]
fn uniform_keys_have_no_qualifier() {
    let keys = [key(&[1], None, Some(1)), key(&[1], None, Some(1))];
    assert_eq!(stack_qualifiers(&keys), [None, None]);
}

#[test]
fn qualifiers_name_only_the_component_that_splits_the_series() {
    assert_eq!(
        stack_qualifiers(&[key(&[1], None, Some(4)), key(&[2], None, Some(4))]),
        [Some("echo 1".to_owned()), Some("echo 2".to_owned())]
    );
    assert_eq!(
        stack_qualifiers(&[key(&[], Some(1), None), key(&[], Some(2), None)]),
        [Some("phase 1".to_owned()), Some("phase 2".to_owned())]
    );
    assert_eq!(
        stack_qualifiers(&[key(&[], None, Some(1)), key(&[], None, Some(2))]),
        [
            Some("acquisition 1".to_owned()),
            Some("acquisition 2".to_owned())
        ]
    );
}

#[test]
fn malformed_optional_integers_are_absent_and_zero_stays_distinct() {
    let parsed =
        acquisition_stack_key(Some("1\\2"), Some(" 3 "), None, None, None).expect("stack key");
    assert_eq!(parsed, key(&[1, 2], Some(3), None));
    assert_eq!(
        acquisition_stack_key(Some("  "), None, Some(""), None, None).expect("absent"),
        key(&[], None, None)
    );
    assert_eq!(
        acquisition_stack_key(Some("x"), None, None, None, None).expect("malformed echo"),
        key(&[], None, None)
    );
    assert_eq!(
        acquisition_stack_key(None, Some("1\\2"), None, None, None).expect("malformed phase"),
        key(&[], None, None)
    );
    let b0 = acquisition_stack_key(
        None,
        None,
        None,
        Some(DiffusionAttribute::new(
            b"0",
            VR::DS,
            &TransferSyntaxKind::ExplicitVrLittleEndian,
        )),
        None,
    )
    .expect("b 0");
    let absent = acquisition_stack_key(None, None, None, None, None).expect("no b");
    assert_ne!(b0.diffusion_b_value, absent.diffusion_b_value);
    assert_eq!(b0.diffusion_b_value, Some(0));
}
