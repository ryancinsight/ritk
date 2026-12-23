//! A bad AS value never licenses skipping a slice or changing other data.
use super::*;
use ritk_dicom::ParseBudget;
use ritk_io::{
    format::dicom::{anonymize::anonymize_dicom_buffers, decode_dicom_series_borrowed},
    scan_dicom_files, scan_dicom_import_catalog_owned, scan_dicom_part10_bytes, AnonymizeOptions,
    DicomReadBudget,
};
const AGE: Tag = Tag::new(0x0010, 0x1010);
const PIXELS: Tag = Tag::new(0x7fe0, 0x0010);
const EXPLICIT: &str = "1.2.840.10008.1.2.1";
const IMPLICIT: &str = "1.2.840.10008.1.2";

fn encoded_age(syntax: &str) -> Result<(Vec<u8>, usize)> {
    let mut image = phantom(2)?;
    image.update_meta(|meta| meta.transfer_syntax = syntax.into());
    image.put_value(AGE, VR::AS, "032Y");
    let bytes = encode(&image)?;
    let tag = if syntax == EXPLICIT {
        b"\x10\x00\x10\x10AS\x04\x00"
    } else {
        b"\x10\x00\x10\x10\x04\x00\x00\x00"
    };
    let start = bytes
        .windows(tag.len())
        .position(|w| w == tag)
        .expect("encoded AS field");
    assert_eq!(&bytes[start + 8..start + 12], b"032Y");
    Ok((bytes, start))
}

#[test]
fn malformed_age_preserves_both_instances_and_the_original_bytes() -> Result<()> {
    let _trace = trace();
    for syntax in [EXPLICIT, IMPLICIT] {
        let arrange = tracing::info_span!("arrange", syntax).entered();
        let profile = CodedStudyProfile::new("S2-99-017")?;
        let first = encode(&phantom(1)?)?;
        let (mut invalid, start) = encoded_age(syntax)?;
        invalid[start + 8] = 0xff;
        let source = tempfile::tempdir()?;
        let output = tempfile::tempdir()?;
        let a = source.path().join("a.dcm");
        let b = source.path().join("b.dcm");
        std::fs::write(&a, &first)?;
        std::fs::write(&b, &invalid)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let strict = scan_dicom_part10_bytes(&[("b.dcm", &invalid)]);
        let general = anonymize_dicom_buffers(vec![(&b, &invalid)], &AnonymizeOptions::default());
        let disk = profile
            .export_selection(source.path(), &[&a, &b], output.path())?
            .output;
        let output_images = profile
            .export_buffers(vec![(&a, &first), (&b, &invalid)])?
            .output;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        for error in [
            strict.expect_err("strict parser must reject the invalid age"),
            general.expect_err("general export must reject the invalid age"),
        ] {
            assert_eq!(
                error.root_cause().to_string(),
                "non-ASCII byte in a DICOM default-repertoire value"
            );
        }
        assert_eq!(disk.instances_written, 2);
        assert_eq!(output_images.len(), 2);
        assert_eq!(std::fs::read(&a)?, first);
        assert_eq!(std::fs::read(&b)?, invalid);
        for (i, (name, bytes)) in output_images.into_iter().enumerate() {
            let original = phantom(i + 1)?;
            let web = DicomFile::parse(bytes.into(), &ParseBudget::DEFAULT)?;
            let native = DicomFile::open(output.path().join(name))?;
            for image in [web, native] {
                assert!(image.get(AGE).is_none());
                assert_eq!(image.element(PIXELS)?, original.element(PIXELS)?);
                assert_eq!(
                    image.element(Tag::new(0x0008, 0x0030))?,
                    original.element(Tag::new(0x0008, 0x0030))?
                );
                assert_eq!(
                    image.element(Tag::new(0x0010, 0x0020))?.to_str()?,
                    "S2-99-017"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn compatible_viewer_reads_the_selection_without_altering_its_source() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (good, start) = encoded_age(EXPLICIT)?;
    let mut malformed = good.clone();
    malformed[start + 11] = 0x80;
    let source = tempfile::tempdir()?;
    let path = source.path().join("test.dcm");
    std::fs::write(&path, &malformed)?;
    let expected = scan_dicom_part10_bytes(&[("test.dcm", &good)])?;
    let original = decode_dicom_series_borrowed(&expected, &DicomReadBudget::DEFAULT)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let frames = ritk_io::read_multiframe_info_from_bytes(&path, &malformed)?;
    let disk = scan_dicom_files(std::slice::from_ref(&path))?;
    let browser = scan_dicom_import_catalog_owned([(
        "test.dcm".to_owned(),
        malformed.clone().into_boxed_slice(),
    )])?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(frames.n_frames, 1);
    assert_eq!(browser.len(), 1);
    for scan in [&disk, &browser[0]] {
        let volume = decode_dicom_series_borrowed(scan, &DicomReadBudget::DEFAULT)?;
        assert_eq!(volume.shape, original.shape);
        assert_eq!(volume.volume, original.volume);
        assert_eq!(
            scan.metadata.slices[0].part10_bytes.as_deref(),
            Some(malformed.as_slice())
        );
    }
    assert_eq!(std::fs::read(path)?, malformed);
    Ok(())
}

#[test]
fn malformed_age_never_excuses_another_error() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (mut unreadable, start) = encoded_age(EXPLICIT)?;
    unreadable[start + 9] = 0xff;
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let first = encode(&phantom(1)?)?;
    let source = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let a = source.path().join("a.dcm");
    let b = source.path().join("b.dcm");
    std::fs::write(&a, &first)?;
    let mut truncated = unreadable.clone();
    truncated.truncate(start + 11);
    let mut bad_date = unreadable.clone();
    let date = bad_date
        .windows(6)
        .position(|w| w == b"\x08\x00\x20\x00DA")
        .expect("Study Date");
    bad_date[date + 8] = 0xff;
    let mut duplicate = unreadable.clone();
    duplicate.splice(
        start..start,
        encoded_age(EXPLICIT)?.0[start..start + 12].iter().copied(),
    );
    let mut wrong_vr = unreadable.clone();
    wrong_vr[start + 4..start + 6].copy_from_slice(b"DA");
    drop(arrange);
    for bad in [truncated, bad_date, duplicate, wrong_vr] {
        std::fs::write(&b, &bad)?;
        let act = tracing::info_span!("act").entered();
        let disk = profile.export_selection(source.path(), &[&a, &b], output.path());
        let memory = profile.export_buffers(vec![(&a, &first), (&b, &bad)]);
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert!(disk.is_err() && memory.is_err());
        assert!(std::fs::read_dir(output.path())?.next().is_none());
        assert_eq!(std::fs::read(&b)?, bad);
    }
    Ok(())
}

#[test]
fn only_explicitly_empty_separate_overlays_can_be_omitted_at_import() -> Result<()> {
    use ritk_dicom::dataset::PrimitiveValue;
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut file = phantom(1)?;
    let overlay = |element| Tag::new(0x6000, element);
    for (element, value) in [(0x10, 512u16), (0x11, 512), (0x100, 1), (0x102, 0)] {
        file.put_value(overlay(element), VR::US, PrimitiveValue::from(value));
    }
    file.put_value(overlay(0x15), VR::IS, "0");
    file.put_value(overlay(0x22), VR::LO, "LOCAL-ONLY");
    let bytes = encode(&file)?;
    let source = tempfile::tempdir()?;
    let path = source.path().join("overlay.dcm");
    std::fs::write(&path, &bytes)?;
    let mut errors = Vec::new();
    for (element, vr, value) in [
        (0x15, VR::IS, PrimitiveValue::from("1")),
        (0x100, VR::US, PrimitiveValue::from(16u16)),
        (0x102, VR::US, PrimitiveValue::from(12u16)),
        (0x3000, VR::OW, PrimitiveValue::from(vec![1u8, 2])),
    ] {
        let mut invalid = file.clone();
        invalid.put_value(overlay(element), vr, value);
        errors.push(encode(&invalid)?);
    }
    file.remove_element(overlay(0x15));
    errors.push(encode(&file)?);
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let catalog = |data: Vec<u8>| {
        scan_dicom_import_catalog_owned([("overlay.dcm".to_owned(), data.into_boxed_slice())])
    };
    let disk = scan_dicom_files(std::slice::from_ref(&path))?;
    let browser = catalog(bytes.clone())?;
    let output = CodedStudyProfile::new("S2-99-017")?
        .export_buffers(vec![(&path, &bytes)])?
        .output;
    let copy = DicomFile::parse(output[0].1.clone().into(), &ParseBudget::DEFAULT)?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    for scan in [&disk, &browser[0]] {
        assert!(scan.metadata.slices[0].overlay_planes.is_empty());
        assert_eq!(
            scan.metadata.slices[0].part10_bytes.as_deref(),
            Some(bytes.as_slice())
        );
    }
    assert!(copy.get(overlay(0x22)).is_none());
    assert_eq!(copy.element(PIXELS)?, file.element(PIXELS)?);
    assert!(scan_dicom_part10_bytes(&[("overlay.dcm", &bytes)]).is_err());
    for invalid in errors {
        assert!(catalog(invalid).is_err());
    }
    Ok(())
}
