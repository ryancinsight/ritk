//! Preserve signature-bearing source bytes and existing correction history.

use super::*;
use crate::format::dicom::repair::{repair_dicom_study_with_input, StudyRepairInput};
use ritk_dicom::dataset::{DicomFile, Sequence};
use ritk_dicom::TransferSyntaxKind;

#[test]
fn repair_preserves_signed_sources_without_blocking_unsigned_repair() -> TestResult {
    let root = tempfile::tempdir()?;
    let input = root.path().join("study");
    let output = root.path().join("copy");
    let signed = input.join("a.dcm");
    write(
        &signed,
        (CT_IMAGE_STORAGE, "2.25.71"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "2.25.71"),
            (STUDY_DATE, VR::DA, "1994.07.21"),
        ],
    )?;
    let mut signed_file = DicomFile::open(&signed)?;
    let mut nested = Dataset::new();
    // Deliberate synthetic signature marker: detection/preservation, not
    // cryptographic verification of a real signature.
    nested.put(DataElement::new(
        DicomTag::new(0xfffa, 0xfffa),
        VR::SQ,
        Sequence::from(vec![Dataset::new()]),
    ));
    signed_file.put(DataElement::new(
        DicomTag::new(0x0008, 0x1115),
        VR::SQ,
        Sequence::from(vec![nested]),
    ));
    signed_file.write_to_file(&signed)?;
    let bytes = std::fs::read(&signed)?;
    let native = input.join("b.ima");
    signed_file.put_value(SOP_INSTANCE_UID, VR::UI, "2.25.72");
    let mut raw = Vec::new();
    signed_file.write_dataset(&mut raw, &TransferSyntaxKind::ExplicitVrLittleEndian)?;
    std::fs::write(&native, &raw)?;
    let unsigned = input.join("c.dcm");
    write(
        &unsigned,
        (CT_IMAGE_STORAGE, "2.25.73"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "2.25.73"),
            (STUDY_DATE, VR::DA, "1994.07.21"),
        ],
    )?;
    let mut emitted = 0;
    let report = repair_dicom_study_with_input(
        &input,
        &output,
        StudyRepairInput::RecoverNative,
        |_, _| emitted += 1,
    )?;
    assert_eq!(report.instances_written, 3);
    assert_eq!(report.instances_repaired, 1);
    assert_eq!(report.signed_instances_preserved, 2);
    assert_eq!(report.signed_native_instances_preserved, 1);
    assert_eq!(report.native_headers_recovered, 0);
    assert_eq!(report.values.dates, 1);
    assert_eq!(emitted, 0);
    assert_eq!(std::fs::read(output.join("a.dcm"))?, bytes);
    assert_eq!(std::fs::read(output.join("b.ima"))?, raw);
    assert_eq!(std::fs::read(signed)?, bytes);
    assert_eq!(std::fs::read(native)?, raw);
    assert_eq!(
        stored(&output.join("c.dcm"), &[STUDY_DATE])?[2],
        "19940721"
    );
    Ok(())
}

#[test]
fn repair_keeps_existing_original_attributes_and_their_historical_group_lengths() -> TestResult {
    let root = tempfile::tempdir()?;
    let source = root.path().join("history.dcm");
    let output = root.path().join("copy");
    write(
        &source,
        (CT_IMAGE_STORAGE, "2.25.81"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "2.25.81"),
            (STUDY_DATE, VR::DA, "1994.07.22"),
        ],
    )?;
    let history = DicomTag::new(0x0400, 0x0561);
    let group_length = DicomTag::new(0x0008, 0x0000);
    let mut prior = Dataset::new();
    prior.put_value(group_length, VR::UL, 17_u32);
    prior.put_value(STUDY_DATE, VR::DA, "1994.07.21");
    let mut file = DicomFile::open(&source)?;
    file.put(DataElement::new(
        history,
        VR::SQ,
        Sequence::from(vec![prior]),
    ));
    file.write_to_file(&source)?;
    let original = std::fs::read(&source)?;
    let report = repair_dicom_study(&source, &output)?;
    assert_eq!(report.values.dates, 1);
    assert_eq!(report.retired_group_lengths_removed, 0);
    let repaired = DicomFile::open(output.join("history.dcm"))?;
    assert_eq!(repaired.element(STUDY_DATE)?.to_str()?, "19940722");
    let items = repaired
        .element(history)?
        .items()
        .ok_or("history missing")?;
    assert_eq!(items[0].element(STUDY_DATE)?.to_str()?, "1994.07.21");
    assert_eq!(items[0].element(group_length)?.to_num::<u32>()?, 17);
    assert_eq!(std::fs::read(source)?, original);
    Ok(())
}
