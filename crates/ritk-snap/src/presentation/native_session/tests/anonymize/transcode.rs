//! Native selection, coded conversion and actual viewer readback of signed CT.
use super::*;
use ritk_codecs::jpeg_2000::encoder::{encode_grayscale_j2k, Jpeg2000Encoding, QuantizationStep};
use ritk_dicom::{
    dataset::{DataElement, DicomFile, DicomTag as Tag, PixelFragments, PrimitiveValue, VR},
    PixelSignedness, TransferSyntaxKind as Syntax,
};
use ritk_io::format::dicom::anonymize::CodedStudyProfile;

#[test]
fn native_coded_lossless_jpeg2000_reopens_exact_ct_values() -> anyhow::Result<()> {
    verify_ct(
        Syntax::Jpeg2000Lossless,
        Jpeg2000Encoding::Lossless {
            decomposition_levels: 2,
        },
    )
}

#[test]
fn native_coded_lossy_jpeg2000_reopens_exact_decoded_ct() -> anyhow::Result<()> {
    verify_ct(
        Syntax::Jpeg2000Lossy,
        Jpeg2000Encoding::Lossy {
            decomposition_levels: 2,
            quantization_step: QuantizationStep::new(4.0)?,
        },
    )
}

fn verify_ct(syntax: Syntax, encoding: Jpeg2000Encoding) -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let (mut viewer, _initial) = session();
    let input = tempfile::tempdir()?;
    let parent = tempfile::tempdir()?;
    let output = parent.path().join("coded");
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/3_head_ct_mridir/DICOM");
    let mut originals = Vec::new();
    for index in 1..=3 {
        let name = format!("{index:08}.dcm");
        let mut file = DicomFile::open(fixtures.join(&name))?;
        for (element, n) in [
            (0x10, 64u16),
            (0x11, 64),
            (0x101, 12),
            (0x102, 11),
            (0x103, 1),
        ] {
            file.put_value(Tag::new(0x28, element), VR::US, PrimitiveValue::from(n));
        }
        let values: Vec<_> = (0..4096)
            .map(|i| (i * 37 + index * 19) % 4096 - 2048)
            .collect();
        let frame = encode_grayscale_j2k(&values, 64, 64, 12, PixelSignedness::Signed, encoding)?;
        file.update_meta(|m| m.transfer_syntax = syntax.uid().into());
        file.put(DataElement::new(
            Tag::new(0x7fe0, 0x10),
            VR::OB,
            PixelFragments::from_fragments([frame]),
        ));
        file.write_to_file(input.path().join(name))?;
        originals.push(values);
    }
    let profile = CodedStudyProfile::new("S2-99-017")?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    viewer.open_study_path(input.path())?;
    let before = viewer
        .app
        .loaded
        .as_ref()
        .expect("JPEG 2000 volume")
        .data
        .clone();
    viewer.anonymize_to(
        &output,
        AnonymizationScope::Study,
        Deidentification::Coded(profile),
    )?;
    let status = viewer.app.status_message.clone();
    viewer.open_study_path(&output)?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    let copy = viewer.app.loaded.as_ref().expect("native volume");
    assert_eq!(copy.shape, [3, 64, 64]);
    assert_eq!(copy.patient_id.as_deref(), Some("S2-99-017"));
    assert_eq!(copy.data.len(), 3 * 4096);
    assert_eq!(before.len(), copy.data.len());
    assert!(before
        .iter()
        .zip(copy.data.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    if syntax == Syntax::Jpeg2000Lossy {
        assert!(status.contains("Review only"));
    }
    let mut changed = false;
    for (path, expected) in exported(&output).iter().zip(&originals) {
        let file = DicomFile::open(path)?;
        assert_eq!(
            file.meta().transfer_syntax(),
            Syntax::ExplicitVrLittleEndian.uid()
        );
        let bytes = file.element(Tag::new(0x7fe0, 0x10))?.to_bytes()?;
        assert_eq!(bytes.len(), expected.len() * 2);
        for (cell, &sample) in bytes.chunks_exact(2).zip(expected) {
            changed |= i32::from(i16::from_le_bytes([cell[0], cell[1]])) != sample;
        }
        if syntax == Syntax::Jpeg2000Lossy {
            assert_eq!(file.element(Tag::new(0x28, 0x2110))?.to_str()?.trim(), "01");
        }
    }
    assert_eq!(changed, syntax == Syntax::Jpeg2000Lossy);
    Ok(())
}
