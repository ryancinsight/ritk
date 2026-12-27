//! Sender policy and local review are deliberately different public contracts.
use super::*;
use ritk_dicom::{DecodeFrameRequest, NativeBackend, PixelDecodeBackend, PixelLayout};
use ritk_io::format::dicom::anonymize::{verify::VerifyIssue, SunriseIiProfile};

const LOSS: Tag = Tag::new(0x28, 0x2110);
const NOTE: Tag = Tag::new(8, 0x2111);

#[test]
fn mixed_and_lossy_review_preserves_each_decoded_word_and_history() -> Result<()> {
    let _trace = trace();
    for syntax in [
        Syntax::Jpeg2000Lossy,
        Syntax::JpegLsLossy,
        Syntax::HtJ2k,
        Syntax::Jpeg2000Lossless,
    ] {
        let arrange = tracing::info_span!("arrange", ?syntax).entered();
        let mut file = source(&Syntax::Jpeg2000Lossless, 1)?;
        let values = raster();
        match syntax {
            Syntax::JpegLsLossy => {
                let data =
                    ritk_codecs::jpeg_ls::encoder::encode_grayscale_jpeg_ls(&values, 8, 8, 16, 2)?;
                set_frame(&mut file, &syntax, data);
            }
            Syntax::HtJ2k => {
                let ht = syntax.htj2k_profile().expect("HT profile");
                let data = encode_grayscale_htj2k(&values, 8, 8, ht)?;
                set_frame(&mut file, &syntax, data);
            }
            _ => file.update_meta(|m| m.transfer_syntax = syntax.uid().into()),
        }
        if syntax == Syntax::Jpeg2000Lossless {
            file.put_value(LOSS, VR::CS, "01");
            file.put_value(Tag::new(0x28, 0x2112), VR::DS, "4.5");
            file.put_value(Tag::new(0x28, 0x2114), VR::CS, "ISO_15444_1");
        }
        file.put_value(NOTE, VR::ST, "Filtered source note");
        let expected = NativeBackend::decode_frame(
            &file,
            DecodeFrameRequest {
                frame_index: 0,
                transfer_syntax: syntax.clone(),
                stored_padding: None,
                layout: PixelLayout {
                    rows: 8,
                    cols: 8,
                    samples_per_pixel: 1,
                    bits_allocated: 16,
                    bits_stored: 16,
                    pixel_representation: PixelSignedness::Unsigned,
                    rescale_slope: 1.,
                    rescale_intercept: 0.,
                },
            },
        )?
        .pixels;
        let src = encode(&file)?;
        let dir = tempfile::tempdir()?;
        let dest = tempfile::tempdir()?;
        let path = dir.path().join("image");
        std::fs::write(&path, &src)?;
        let strict = CodedStudyProfile::new(CODE)?;
        let profile = strict.for_local_review();
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let memory = profile.export_buffers_report(vec![(&path, &src)])?;
        let disk = profile.export_selection_report(dir.path(), &[&path], dest.path())?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert_eq!((memory.converted, memory.review_only), (1, 1));
        assert_eq!((disk.converted, disk.review_only), (1, 1));
        let bytes = &memory.export.output[0].1;
        let session = SunriseIiProfile::default();
        let gate = session.session(session.subject_id(CODE)?)?;
        for copy in [
            DicomFile::parse(bytes.clone().into(), &ritk_dicom::ParseBudget::DEFAULT)?,
            DicomFile::open(dest.path().join("000001.dcm"))?,
        ] {
            assert_eq!(
                copy.meta().transfer_syntax(),
                Syntax::ExplicitVrLittleEndian.uid()
            );
            let pixels = copy.element(PIXELS)?.to_bytes()?;
            assert_eq!(pixels.len(), expected.len() * 2);
            for (pair, &sample) in pixels.chunks_exact(2).zip(&expected) {
                assert_eq!(f32::from(u16::from_le_bytes([pair[0], pair[1]])), sample);
            }
            if syntax == Syntax::Jpeg2000Lossy {
                assert!(copy.get(LOSS).is_none());
            } else {
                assert_eq!(copy.element(LOSS)?.to_str()?, "01");
            }
            let note = copy.element(NOTE)?.to_str()?;
            assert!(note.contains("review only") && !note.contains("Filtered"));
            assert!(gate
                .verify(&file, &copy)
                .contains(&VerifyIssue::UnverifiedCompression));
        }
        assert_eq!(
            strict.export_buffers(vec![(&path, bytes)]).err(),
            Some(CodedExportError::Syntax)
        );
        let repeated = profile.export_buffers_report(vec![(&path, bytes)])?;
        assert_eq!(repeated.review_only, 1);
        assert_eq!(std::fs::read(path)?, src);
    }
    Ok(())
}

#[test]
fn baseline_review_pads_the_value_without_adding_a_pixel() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut file = phantom(1)?;
    set_layout(&mut file, 8, false);
    for (element, value) in [(0x10, 7u16), (0x11, 9), (0x100, 8)] {
        file.put_value(Tag::new(0x28, element), VR::US, PrimitiveValue::from(value));
    }
    let layout = PixelLayout {
        rows: 7,
        cols: 9,
        samples_per_pixel: 1,
        bits_allocated: 8,
        bits_stored: 8,
        pixel_representation: PixelSignedness::Unsigned,
        rescale_slope: 1.,
        rescale_intercept: 0.,
    };
    let values: Vec<_> = (0..63u16).map(|i| f32::from(i * 17 % 256)).collect();
    let frame = ritk_codecs::encode_jpeg_fragment(&values, layout, 85)?;
    let decoded = ritk_codecs::decode_jpeg_fragment(&frame, layout)?;
    set_frame(&mut file, &Syntax::JpegBaseline, frame);
    let bytes = encode(&file)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let report = CodedStudyProfile::new(CODE)?
        .for_local_review()
        .export_buffers_report(vec![(Path::new("image"), &bytes)])?;
    let copy = DicomFile::parse(
        report.export.output[0].1.clone().into(),
        &ritk_dicom::ParseBudget::DEFAULT,
    )?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    let raw = copy.element(PIXELS)?.to_bytes()?;
    assert_eq!(copy.element(PIXELS)?.vr(), VR::OB);
    assert_eq!(copy.element(LOSS)?.to_str()?, "01");
    assert_eq!((raw.len(), raw.last()), (64, Some(&0)));
    assert_ne!(values, decoded);
    assert_eq!(
        raw[..63].iter().copied().map(f32::from).collect::<Vec<_>>(),
        decoded
    );
    Ok(())
}

#[test]
fn invalid_history_after_a_review_image_withholds_every_file() -> Result<()> {
    let _trace = trace();
    let ratio = Tag::new(0x28, 0x2112);
    let method = Tag::new(0x28, 0x2114);
    for (tag, vr, raw) in [
        (LOSS, VR::CS, "02"),
        (ratio, VR::DS, "0"),
        (ratio, VR::DS, "2.5\\1e999"),
        (ratio, VR::DS, "-0.5"),
        (method, VR::CS, "ISO_15444_1\\UNKNOWN"),
        (method, VR::LO, "ISO_15444_1"),
    ] {
        let arrange = tracing::info_span!("arrange", ?tag, ?vr, raw).entered();
        let mut first = source(&Syntax::Jpeg2000Lossless, 1)?;
        first.update_meta(|m| m.transfer_syntax = Syntax::Jpeg2000Lossy.uid().into());
        let mut second = source(&Syntax::ExplicitVrLittleEndian, 2)?;
        second.put_value(tag, vr, raw);
        let src = tempfile::tempdir()?;
        let dest = tempfile::tempdir()?;
        let a = src.path().join("a");
        let b = src.path().join("b");
        let images = [encode(&first)?, encode(&second)?];
        std::fs::write(&a, &images[0])?;
        std::fs::write(&b, &images[1])?;
        let profile = CodedStudyProfile::new(CODE)?.for_local_review();
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let memory = profile.export_buffers_report(vec![(&a, &images[0]), (&b, &images[1])]);
        let disk = profile.export_selection_report(src.path(), &[&a, &b], dest.path());
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        for failure in [memory.err(), disk.err()] {
            assert_eq!(failure, Some(CodedExportError::Attribute(tag)));
        }
        assert!(std::fs::read_dir(dest.path())?.next().is_none());
        assert_eq!([std::fs::read(a)?, std::fs::read(b)?], images);
    }
    Ok(())
}

#[test]
fn prior_loss_alone_restricts_a_mixed_study_without_inflating_conversions() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let first = encode(&source(&Syntax::Jpeg2000Lossless, 1)?)?;
    let mut native = source(&Syntax::ExplicitVrLittleEndian, 2)?;
    let method = Tag::new(0x28, 0x2114);
    let ratio = Tag::new(0x28, 0x2112);
    native.put_value(method, VR::CS, "ISO_10918_1\\ISO_15444_1");
    native.put_value(ratio, VR::DS, "3.1\\2.5");
    let second = encode(&native)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let result = CodedStudyProfile::new(CODE)?
        .for_local_review()
        .export_buffers_report(vec![
            (Path::new("one"), &first),
            (Path::new("two"), &second),
        ])?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(
        (
            result.converted,
            result.review_only,
            result.export.output.len()
        ),
        (1, 1, 2)
    );
    for (i, (_, bytes)) in result.export.output.into_iter().enumerate() {
        let copy = DicomFile::parse(bytes.into(), &ritk_dicom::ParseBudget::DEFAULT)?;
        assert_eq!(copy.get(NOTE).is_some(), i == 1);
        assert_eq!(copy.get(LOSS).is_some(), i == 1);
        if i == 1 {
            assert_eq!(copy.element(LOSS)?.to_str()?, "01");
            for tag in [method, ratio, PIXELS] {
                assert_eq!(
                    copy.element(tag)?.to_bytes()?,
                    native.element(tag)?.to_bytes()?
                );
            }
        }
    }
    Ok(())
}
