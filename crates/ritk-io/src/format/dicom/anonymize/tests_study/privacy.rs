//! Selected-series export regressions for identifying DICOM metadata.

use super::*;

#[test]
fn strict_selection_removes_identifiers_outside_the_name_and_id_fields() -> TestResult {
    use ritk_dicom::dataset::{Sequence, Value};

    let source = tempfile::tempdir()?;
    let parent = tempfile::tempdir()?;
    let output = parent.path().join("export");
    let path = source.path().join("instance.dcm");
    let mut object = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    let pixel_data = DicomTag::new(0x7FE0, 0x0010);
    let alternate_ids = DicomTag::new(0x0010, 0x1002);
    let issuer_qualifiers = DicomTag::new(0x0010, 0x0024);
    let issuer = Dataset::from_elements([
        text(
            DicomTag::new(0x0040, 0x0032),
            VR::UT,
            "urn:example:fictional-issuer",
        ),
        text(DicomTag::new(0x0040, 0x0033), VR::CS, "URI"),
    ]);
    let alternate = Dataset::from_elements([
        text(PATIENT_ID, VR::LO, "FICTIONAL-ALTERNATE"),
        DataElement::new(
            issuer_qualifiers,
            VR::SQ,
            Value::Sequence(Sequence::from(vec![issuer])),
        ),
    ]);
    object.put(DataElement::new(
        alternate_ids,
        VR::SQ,
        Value::Sequence(Sequence::from(vec![alternate])),
    ));
    let fields = [
        (DicomTag::new(0x0010, 0x1060), VR::PN, "FICTIONAL^MOTHER"),
        (DicomTag::new(0x0010, 0x21B0), VR::LT, "FICTIONAL-HISTORY"),
        (DicomTag::new(0x0010, 0x4000), VR::LT, "FICTIONAL-COMMENT"),
        (DicomTag::new(0x0040, 0x0011), VR::SH, "FICTIONAL-WARD"),
        (DicomTag::new(0x0040, 0x0250), VR::DA, "20170419"),
        (DicomTag::new(0x0040, 0x0251), VR::TM, "173256"),
        (DicomTag::new(0x0040, 0x0253), VR::SH, "FICTIONAL-ID"),
        (
            DicomTag::new(0x0040, 0x0254),
            VR::LO,
            "FICTIONAL-DESCRIPTION",
        ),
    ];
    for (tag, vr, value) in fields {
        object.put(text(tag, vr, value));
    }
    write(&object, &path)?;
    let source_bytes = std::fs::read(&path)?;
    let source_obj = DicomFile::open(&path)?;
    let forbidden = fields
        .map(|(tag, _, _)| tag)
        .into_iter()
        .chain([alternate_ids]);
    for tag in forbidden.clone() {
        source_obj.element(tag)?;
    }
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Enhanced,
        ..options()
    };
    let report = anonymize_dicom_selection(source.path(), &[path.as_path()], &output, &opts)?;
    assert_eq!(report.instances_written, 1);
    assert_eq!(listing(&output)?, ["000001.dcm"]);
    let result = DicomFile::open(output.join("000001.dcm"))?;
    let retained = forbidden
        .filter(|tag| result.element(*tag).is_ok())
        .collect::<Vec<_>>();
    assert!(retained.is_empty(), "Strict retained {retained:?}");
    assert_eq!(std::fs::read(path)?, source_bytes);
    assert_eq!(
        result.element(pixel_data)?.to_bytes()?,
        source_obj.element(pixel_data)?.to_bytes()?
    );
    Ok(())
}
