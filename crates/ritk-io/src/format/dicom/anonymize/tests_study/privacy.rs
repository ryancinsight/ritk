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

#[test]
fn verified_selection_rejects_a_lone_name_component() -> TestResult {
    // StudyDescription is kept by the Basic profile. A description carrying
    // only the given-name component of the source Patient Name must fail
    // the verified export (#1315): the prohibited set covers the name's
    // components, not just the full PN string, which almost never recurs
    // verbatim in free text.
    let source = tempfile::tempdir()?;
    let parent = tempfile::tempdir()?;
    let output = parent.path().join("export");
    let path = source.path().join("instance.dcm");
    let mut object = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    object.put(text(
        DicomTag::new(0x0008, 0x1030),
        VR::LO,
        "John follow-up scan",
    ));
    write(&object, &path)?;
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        ..options()
    };
    let result = anonymize_dicom_selection(source.path(), &[path.as_path()], &output, &opts);
    assert!(
        result.is_err(),
        "a lone name component in a kept field must fail verification"
    );
    Ok(())
}

#[test]
fn verified_selection_rejects_the_source_accession_number() -> TestResult {
    // The prohibited set also covers the source Accession Number (#1315):
    // Basic empties the Accession Number element itself, but the value
    // quoted in a kept free-text field must still fail the gate.
    let source = tempfile::tempdir()?;
    let parent = tempfile::tempdir()?;
    let output = parent.path().join("export");
    let path = source.path().join("instance.dcm");
    let mut object = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    object.put(text(DicomTag::new(0x0008, 0x0050), VR::SH, "ACC778"));
    object.put(text(
        DicomTag::new(0x0008, 0x1030),
        VR::LO,
        "ACC778 follow-up scan",
    ));
    write(&object, &path)?;
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        ..options()
    };
    let result = anonymize_dicom_selection(source.path(), &[path.as_path()], &output, &opts);
    assert!(
        result.is_err(),
        "the source accession number in a kept field must fail verification"
    );
    Ok(())
}

#[test]
fn selection_removes_both_image_comment_attributes() -> TestResult {
    use tracing_subscriber::fmt::format::FmtSpan;

    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let comments = [
        (DicomTag::new(0x0020, 0x4000), "Fictional acquisition note"),
        (DicomTag::new(0x0028, 0x4000), "Fictional presentation note"),
    ];
    let modality = DicomTag::new(0x0008, 0x0060);
    let pixel_data = DicomTag::new(0x7FE0, 0x0010);
    let (source, parent, path, source_bytes, source_obj) = tracing::info_span!("arrange")
        .in_scope(|| -> Result<_, Box<dyn std::error::Error>> {
            let source = tempfile::tempdir()?;
            let parent = tempfile::tempdir()?;
            let path = source.path().join("instance.dcm");
            let mut object = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
            for (tag, content) in comments {
                object.put(text(tag, VR::LT, content));
            }
            object.put(text(modality, VR::CS, "CT"));
            write(&object, &path)?;
            let source_bytes = std::fs::read(&path)?;
            let source_obj = DicomFile::open(&path)?;
            for (tag, content) in comments {
                assert_eq!(source_obj.element(tag)?.to_str()?.trim_end(), content);
            }
            Ok((source, parent, path, source_bytes, source_obj))
        })?;

    for (label, profile) in [
        ("basic-uids", AnonymizationProfile::BasicReplaceUids),
        ("basic", AnonymizationProfile::Basic),
        ("aggressive", AnonymizationProfile::Aggressive),
        ("enhanced", AnonymizationProfile::Enhanced),
    ] {
        let _profile = tracing::info_span!("profile", label).entered();
        let output = parent.path().join(label);
        let opts = AnonymizeOptions {
            profile,
            ..options()
        };
        let report = tracing::info_span!("act").in_scope(|| {
            anonymize_dicom_selection(source.path(), &[path.as_path()], &output, &opts)
        })?;
        tracing::info_span!("assert").in_scope(|| -> TestResult {
            assert_eq!(report.instances_written, 1, "{label}");
            assert_eq!(listing(&output)?, ["000001.dcm"], "{label}");
            let result = DicomFile::open(output.join("000001.dcm"))?;
            for (tag, _) in comments {
                assert!(result.element(tag).is_err(), "{label} retained {tag:?}");
            }
            assert_eq!(result.element(modality)?.to_str()?.trim_end(), "CT");
            assert_eq!(
                result.element(pixel_data)?.to_bytes()?,
                source_obj.element(pixel_data)?.to_bytes()?
            );
            assert_eq!(std::fs::read(&path)?, source_bytes);
            Ok(())
        })?;
    }
    Ok(())
}
