//! The same public entry point must handle a real MR and a real CT.
use super::*;

fn mr() -> Result<DicomFile> {
    DicomFile::open(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/2_head_mri_t2/DICOM/00000001.dcm"),
    )
}
const SLOPE: Tag = Tag::new(0x28, 0x1053);
const INTERCEPT: Tag = Tag::new(0x28, 0x1052);
const MODALITY: Tag = Tag::new(8, 0x60);
const CENTER: Tag = Tag::new(0x28, 0x1050);
const WIDTH: Tag = Tag::new(0x28, 0x1051);

#[test]
fn classic_mri_retains_samples_without_inventing_ct_fields() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let mut image = mr()?;
    assert!(image.get(SLOPE).is_none() && image.get(INTERCEPT).is_none());
    let a = encode(&image)?;
    for tag in [CENTER, WIDTH, Tag::new(8, 5)] {
        image.remove_element(tag);
    }
    image.put_value(Tag::new(0x20, 0x13), VR::IS, "0");
    let b = encode(&image)?;
    image.put_value(SLOPE, VR::DS, "0.5");
    image.put_value(INTERCEPT, VR::DS, "-2");
    let c = encode(&image)?;
    drop(arrange);
    for data in [a, b, c] {
        let act = tracing::info_span!("act").entered();
        let output = profile
            .export_buffers(vec![(Path::new("scan"), &data)])?
            .output;
        let parse =
            |bytes: Vec<u8>| DicomFile::parse(bytes.into(), &ritk_dicom::ParseBudget::DEFAULT);
        let copy = parse(output[0].1.clone())?;
        let source = parse(data)?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        for tag in [
            SLOPE,
            INTERCEPT,
            CENTER,
            WIDTH,
            MODALITY,
            Tag::new(8, 5),
            Tag::new(8, 0x30),
            Tag::new(0x7fe0, 0x10),
            Tag::new(0x20, 0x32),
            Tag::new(0x20, 0x37),
            Tag::new(0x18, 0x81),
        ] {
            assert_eq!(source.get(tag), copy.get(tag), "{tag}");
        }
        assert_eq!(copy.element(MODALITY)?.to_str()?, "MR");
        assert_eq!(copy.element(Tag::new(0x10, 0x20))?.to_str()?, "S2-99-017");
        assert_ne!(
            source.get(Tag::new(0x20, 0x0d)),
            copy.get(Tag::new(0x20, 0x0d))
        );
    }
    Ok(())
}

#[test]
fn modality_must_match_and_ct_must_keep_its_rescale() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let mut ct = phantom(1)?;
    use CodedExportError::{Attribute, Study};
    let mut bad = vec![];
    ct.put_value(MODALITY, VR::CS, "MR");
    bad.push((encode(&ct)?, Study));
    ct.put_value(MODALITY, VR::CS, "CT");
    ct.remove_element(SLOPE);
    ct.remove_element(INTERCEPT);
    bad.push((encode(&ct)?, Attribute(INTERCEPT)));
    let mut image = mr()?;
    image.put_value(MODALITY, VR::CS, "CT");
    bad.push((encode(&image)?, Study));
    image = mr()?;
    image.remove_element(WIDTH);
    bad.push((encode(&image)?, Attribute(WIDTH)));
    image = mr()?;
    image.put_value(SLOPE, VR::DS, "1");
    bad.push((encode(&image)?, Attribute(INTERCEPT)));
    image = mr()?;
    image.put_value(Tag::new(8, 0x30), VR::TM, "240000");
    bad.push((encode(&image)?, Attribute(Tag::new(8, 0x30))));
    drop(arrange);
    for (bytes, expected) in bad {
        let actual = tracing::info_span!("act")
            .in_scope(|| profile.export_buffers(vec![(Path::new("scan"), &bytes)]));
        tracing::info_span!("assert")
            .in_scope(|| assert_eq!(actual.expect_err("invalid modality fields"), expected));
    }
    Ok(())
}

#[test]
fn two_individually_valid_modalities_with_the_same_study_identity_cannot_mix() -> Result<()> {
    use ritk_io::format::dicom::anonymize::CodedExportError;
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let ct = phantom(1)?;
    let mut mri = mr()?;
    for tag in [
        Tag::new(8, 0x20),
        Tag::new(8, 0x30),
        Tag::new(0x10, 0x10),
        Tag::new(0x10, 0x20),
        Tag::new(0x10, 0x21),
        Tag::new(0x20, 0x0d),
    ] {
        mri.remove_element(tag);
        if let Some(value) = ct.get(tag) {
            mri.put(value.clone());
        }
    }
    let a = encode(&ct)?;
    let b = encode(&mri)?;
    let ct = (Path::new("a"), a.as_slice());
    let mr = (Path::new("b"), b.as_slice());
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let ct_copy = profile.export_buffers(vec![ct])?.output;
    let mr_copy = profile.export_buffers(vec![mr])?.output;
    let mixed = profile.export_buffers(vec![ct, mr]);
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!((ct_copy.len(), mr_copy.len()), (1, 1));
    assert_eq!(mixed.err(), Some(CodedExportError::Study));
    Ok(())
}
