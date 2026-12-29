#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
use super::super::write_dicom_series_with_metadata;
use super::fixtures::make_image;
use crate::format::dicom::object_model::{
    DicomElementClass, DicomObjectNode, DicomPreservationSet, DicomPreservedElement,
    DicomSequenceItem, DicomTag, DicomValue,
};
use arrayvec::ArrayString;

#[test]
fn test_preservation_writes_empty_values_as_zero_length_elements() {
    // `DicomValue::Empty` is a present, zero-length element (a Type 2
    // attribute such as an anonymized PatientBirthDate), at the top level and
    // inside a sequence item alike.
    let mut preservation = DicomPreservationSet::new();
    preservation.object.insert(DicomObjectNode {
        tag: DicomTag::new(0x0010, 0x2160),
        vr: Some(ArrayString::<2>::try_from("SH").unwrap_or_default()),
        value: DicomValue::Empty,
        element_class: DicomElementClass::Standard,
        source: None,
    });
    let mut seq_item = DicomSequenceItem::new();
    seq_item.insert(DicomObjectNode {
        tag: DicomTag::new(0x0040, 0x0007),
        vr: Some(ArrayString::<2>::try_from("LO").unwrap_or_default()),
        value: DicomValue::Empty,
        element_class: DicomElementClass::Standard,
        source: None,
    });
    preservation.object.insert(DicomObjectNode {
        tag: DicomTag::new(0x0040, 0x0275),
        vr: Some(ArrayString::<2>::try_from("SQ").unwrap_or_default()),
        value: DicomValue::Sequence(vec![seq_item]),
        element_class: DicomElementClass::Standard,
        source: None,
    });
    let mut meta = super::fixtures::make_test_metadata();
    meta.preservation = preservation;

    let image = make_image(1, 4, 4, 10.0);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("empty_rt_series");
    write_dicom_series_with_metadata(&path, &image, Some(&meta)).expect("write must succeed");

    let obj = ritk_dicom::dataset::DicomFile::open(path.join("slice_0000.dcm"))
        .expect("must open written DICOM");
    let ethnic_group = obj
        .element(DicomTag::new(0x0010, 0x2160))
        .expect("an empty preserved value must still be written");
    assert!(ethnic_group
        .to_bytes()
        .expect("preserved text can be encoded")
        .is_empty());
    let items = obj
        .element(DicomTag::new(0x0040, 0x0275))
        .expect("the preserved sequence must be written")
        .items()
        .expect("the element must be a sequence");
    assert_eq!(items.len(), 1);
    let nested = items[0]
        .element(DicomTag::new(0x0040, 0x0007))
        .expect("an empty value inside a sequence item must still be written");
    assert!(nested
        .to_bytes()
        .expect("preserved nested text can be encoded")
        .is_empty());
}

#[test]
fn test_preservation_private_text_round_trip() {
    let mut preservation = DicomPreservationSet::new();
    preservation.object.insert(DicomObjectNode::text(
        DicomTag::new(0x0009, 0x0010),
        "LO",
        "PRIVATE_ROUND_TRIP",
    ));
    let mut meta = super::fixtures::make_test_metadata();
    meta.preservation = preservation;

    let image = make_image(1, 4, 4, 10.0);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("priv_rt_series");
    write_dicom_series_with_metadata(&path, &image, Some(&meta)).expect("write must succeed");

    let dcm_path = path.join("slice_0000.dcm");
    let obj = ritk_dicom::dataset::DicomFile::open(&dcm_path).expect("must open written DICOM");
    let elem = obj
        .element(DicomTag::new(0x0009, 0x0010))
        .expect("private tag (0009,0010) must exist in written DICOM");
    assert_eq!(
        elem.to_str().unwrap().trim(),
        "PRIVATE_ROUND_TRIP",
        "private tag value must survive write"
    );
}

#[test]
fn test_preservation_sequence_round_trip() {
    let mut preservation = DicomPreservationSet::new();
    let mut seq_item = DicomSequenceItem::new();
    seq_item.insert(DicomObjectNode::text(
        DicomTag::new(0x0008, 0x0104),
        "LO",
        "TestCodeMeaning",
    ));
    preservation.object.insert(DicomObjectNode {
        tag: DicomTag::new(0x0008, 0x0096),
        vr: Some(ArrayString::<2>::try_from("SQ").unwrap_or_default()),
        value: DicomValue::Sequence(vec![seq_item]),
        element_class: DicomElementClass::Standard,
        source: None,
    });

    let mut meta = super::fixtures::make_test_metadata();
    meta.preservation = preservation;

    let image = make_image(1, 4, 4, 20.0);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("seq_rt_series");
    write_dicom_series_with_metadata(&path, &image, Some(&meta)).expect("write must succeed");

    let dcm_path = path.join("slice_0000.dcm");
    let obj = ritk_dicom::dataset::DicomFile::open(&dcm_path).expect("must open written DICOM");
    let seq_elem = obj
        .element(DicomTag::new(0x0008, 0x0096))
        .expect("sequence tag (0008,0096) must exist in written DICOM");
    assert_eq!(
        seq_elem.vr(),
        ritk_dicom::dataset::VR::SQ,
        "sequence element must have VR=SQ"
    );
    let items = seq_elem.value().items().expect("sequence must have items");
    assert_eq!(items.len(), 1, "sequence must have exactly one item");
    let code_meaning = items[0]
        .element(DicomTag::new(0x0008, 0x0104))
        .expect("(0008,0104) must exist inside sequence item");
    assert_eq!(
        code_meaning.to_str().unwrap().trim(),
        "TestCodeMeaning",
        "sequence item value must survive write"
    );
}

#[test]
fn test_preservation_raw_bytes_round_trip() {
    let mut preservation = DicomPreservationSet::new();
    preservation.preserve(DicomPreservedElement::new(
        DicomTag::new(0x0019, 0x1001),
        Some(ArrayString::<2>::try_from("OB").unwrap_or_default()),
        vec![0xDE_u8, 0xAD, 0xBE, 0xEF],
    ));

    let mut meta = super::fixtures::make_test_metadata();
    meta.preservation = preservation;

    let image = make_image(1, 4, 4, 30.0);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("raw_rt_series");
    write_dicom_series_with_metadata(&path, &image, Some(&meta)).expect("write must succeed");

    let dcm_path = path.join("slice_0000.dcm");
    let obj = ritk_dicom::dataset::DicomFile::open(&dcm_path).expect("must open written DICOM");
    let raw_elem = obj
        .element(DicomTag::new(0x0019, 0x1001))
        .expect("raw bytes tag (0019,1001) must exist in written DICOM");
    let bytes = raw_elem.to_bytes().expect("must get raw bytes");
    assert_eq!(
        bytes.as_ref(),
        &[0xDE_u8, 0xAD, 0xBE, 0xEF],
        "raw byte payload must survive write"
    );
}

#[test]
fn original_patient_key_cannot_replace_the_requested_output_identity() -> anyhow::Result<()> {
    use tracing_subscriber::fmt::format::FmtSpan;
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let temp = tempfile::tempdir()?;
    let source = temp.path().join("source");
    let tag = DicomTag::new(0x10, 0x20);
    let image = make_image(1, 4, 4, 10.0);
    let mut metadata = tracing::info_span!("arrange").in_scope(|| -> anyhow::Result<_> {
        let mut original = super::fixtures::make_test_metadata();
        original.patient_id = Some("SOURCE-ID".into());
        write_dicom_series_with_metadata(&source, &image, Some(&original))?;
        Ok(crate::scan_dicom_path(source.join("slice_0000.dcm"))?.metadata)
    })?;
    assert_eq!(metadata.patient_id.as_deref(), Some("SOURCE-ID"));
    // The public preserved object remains independent of the source ID.
    assert_eq!(metadata.slices[0].preservation.object.get(tag), None);
    for expected in ["REPLACEMENT", ""] {
        let dir = tempfile::tempdir()?;
        let output = tracing::info_span!("act").in_scope(|| -> anyhow::Result<_> {
            metadata.patient_id = (!expected.is_empty()).then(|| expected.to_owned());
            write_dicom_series_with_metadata(dir.path(), &image, Some(&metadata))?;
            ritk_dicom::dataset::DicomFile::open(dir.path().join("slice_0000.dcm"))
        })?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(output.element(tag)?.to_str()?.trim(), expected);
    }
    Ok(())
}
