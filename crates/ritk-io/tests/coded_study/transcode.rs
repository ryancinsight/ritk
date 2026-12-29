//! Known stored samples across the two public coded export destinations.
use super::*;
use ritk_codecs::{
    jpeg::{encode_grayscale_jpeg_lossless, JpegLosslessPrediction},
    jpeg_2000::{
        encode_grayscale_htj2k,
        encoder::{encode_grayscale_j2k, Jpeg2000Encoding, QuantizationStep},
    },
};
use ritk_dicom::{
    dataset::{DataElement, PixelFragments, PrimitiveValue},
    EncapsulatedFrameSource, PixelSignedness, TransferSyntaxKind as Syntax,
};
use std::io::Write;

const PIXELS: Tag = Tag::new(0x7fe0, 0x10);
const CODE: &str = "S2-99-017";

fn raster() -> Vec<u16> {
    (0..64u16)
        .map(|i| match i {
            0 => 0,
            1 => 1,
            2 => 32767,
            3 => 32768,
            4 => u16::MAX,
            _ => i.wrapping_mul(3973),
        })
        .collect()
}

fn set_layout(file: &mut DicomFile, bits: u16, signed: bool) {
    for (element, value) in [
        (0x10, 8),
        (0x11, 8),
        (0x101, bits),
        (0x102, bits - 1),
        (0x103, u16::from(signed)),
    ] {
        file.put_value(Tag::new(0x28, element), VR::US, PrimitiveValue::from(value));
    }
}

fn set_frame(file: &mut DicomFile, syntax: &Syntax, bytes: Vec<u8>) {
    file.update_meta(|meta| meta.transfer_syntax = syntax.uid().into());
    if syntax.is_encapsulated() {
        file.put(DataElement::new(
            PIXELS,
            VR::OB,
            PixelFragments::from_fragments([bytes]),
        ));
    } else {
        file.put_value(PIXELS, VR::OW, bytes);
    }
}

fn source(syntax: &Syntax, index: usize) -> Result<DicomFile> {
    let samples = raster();
    let raw: Vec<_> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let bytes = match syntax {
        Syntax::Jpeg2000Lossless => encode_grayscale_j2k(
            &samples.iter().copied().map(i32::from).collect::<Vec<_>>(),
            8,
            8,
            16,
            PixelSignedness::Unsigned,
            Jpeg2000Encoding::Lossless {
                decomposition_levels: 2,
            },
        )?,
        Syntax::HtJ2kLossless | Syntax::HtJ2kLosslessRpcl => {
            encode_grayscale_htj2k(&samples, 8, 8, syntax.htj2k_profile().expect("HT profile"))?
        }
        Syntax::JpegLosslessNonHierarchical => {
            encode_grayscale_jpeg_lossless(&samples, 8, 8, 16, JpegLosslessPrediction::AboveOnly)?
        }
        // Independent libjxl fixture. imagecodecs.jpegxl_encode on the 8 x 8
        // unsigned raster() above, lossless=True. Its decode matches every word.
        Syntax::JpegXlLossless => include_bytes!("gray16.jxl").to_vec(),
        Syntax::DeflatedImageFrame => {
            let mut deflater =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            deflater.write_all(&raw)?;
            deflater.finish()?
        }
        Syntax::EncapsulatedUncompressed
        | Syntax::ExplicitVrBigEndian
        | Syntax::DeflatedExplicitVrLittleEndian
        | Syntax::ExplicitVrLittleEndian => raw,
        _ => anyhow::bail!("unexpected test syntax"),
    };
    let mut file = phantom(index)?;
    set_layout(&mut file, 16, false);
    file.put_value(Tag::new(0x28, 0x1052), VR::DS, "-1024");
    file.put_value(Tag::new(0x28, 0x1053), VR::DS, "0.625");
    set_frame(&mut file, syntax, bytes);
    Ok(file)
}

fn verify(copy: &DicomFile, src: &DicomFile, words: &[u16]) -> Result<()> {
    assert_eq!(
        copy.meta().transfer_syntax(),
        Syntax::ExplicitVrLittleEndian.uid()
    );
    let element = copy.element(PIXELS)?;
    assert_eq!(element.vr(), VR::OW);
    let bytes = element.to_bytes()?;
    assert_eq!(bytes.len(), words.len() * 2);
    // Independent reference, without invoking a decoder shared with the writer.
    for (i, (&expected, cell)) in words.iter().zip(bytes.chunks_exact(2)).enumerate() {
        assert_eq!(
            u16::from_le_bytes([cell[0], cell[1]]),
            expected,
            "pixel {i}"
        );
    }
    for tag in [0x0001, 0x0002, 0x0003] {
        assert!(copy.get(Tag::new(0x7fe0, tag)).is_none());
    }
    for tag in [0x100, 0x101, 0x102, 0x103, 0x1052, 0x1053, 0x30] {
        let key = Tag::new(0x28, tag);
        assert_eq!(copy.get(key), src.get(key));
    }
    for tag in [0x10, 0x20] {
        assert_eq!(copy.element(Tag::new(0x10, tag))?.to_str()?, CODE);
    }
    assert_ne!(src.get(Tag::new(8, 0x18)), copy.get(Tag::new(8, 0x18)));
    Ok(())
}

#[test]
fn other_lossless_encodings_reopen_as_exact_native_words_on_disk_and_in_memory() -> Result<()> {
    let _trace = trace();
    for syntax in [
        Syntax::Jpeg2000Lossless,
        Syntax::HtJ2kLossless,
        Syntax::HtJ2kLosslessRpcl,
        Syntax::JpegLosslessNonHierarchical,
        Syntax::JpegXlLossless,
        Syntax::DeflatedImageFrame,
        Syntax::EncapsulatedUncompressed,
        Syntax::DeflatedExplicitVrLittleEndian,
        Syntax::ExplicitVrBigEndian,
    ] {
        let arrange = tracing::info_span!("arrange", ?syntax).entered();
        let file = source(&syntax, 1)?;
        let data = encode(&file)?;
        let profile = CodedStudyProfile::new(CODE)?;
        let dir = tempfile::tempdir()?;
        let out = tempfile::tempdir()?;
        let path = dir.path().join("image");
        std::fs::write(&path, &data)?;
        drop(arrange);
        let act = tracing::info_span!("act", ?syntax).entered();
        let result = profile.export_buffers_report(vec![(&path, &data)])?;
        let saved = profile.export_selection_report(dir.path(), &[&path], out.path())?;
        drop(act);
        let _check = tracing::info_span!("assert", ?syntax).entered();
        assert_eq!(saved.export.output.instances_written, 1);
        assert_eq!((saved.converted, result.converted), (1, 1));
        assert_eq!(result.export.output.len(), 1);
        let memory = DicomFile::parse(
            result.export.output[0].1.clone().into(),
            &ritk_dicom::ParseBudget::DEFAULT,
        )?;
        let disk = DicomFile::open(
            std::fs::read_dir(out.path())?
                .next()
                .expect("exported file")?
                .path(),
        )?;
        for copy in [&memory, &disk] {
            verify(copy, &file, &raster())?;
        }
        assert_eq!(std::fs::read(&path)?, data);
    }
    Ok(())
}

#[test]
fn signed_mr_jpeg2000_preserves_extremes_and_absent_rescale() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let samples: Vec<_> = [-2048, -2047, -17, -1, 0, 1, 1024, 2047]
        .into_iter()
        .cycle()
        .take(64)
        .collect();
    let bytes = encode_grayscale_j2k(
        &samples,
        8,
        8,
        12,
        PixelSignedness::Signed,
        Jpeg2000Encoding::Lossless {
            decomposition_levels: 1,
        },
    )?;
    let mut file = DicomFile::open(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/2_head_mri_t2/DICOM/00000001.dcm"),
    )?;
    set_layout(&mut file, 12, true);
    set_frame(&mut file, &Syntax::Jpeg2000Lossless, bytes);
    let data = encode(&file)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let output = CodedStudyProfile::new(CODE)?
        .export_buffers(vec![(Path::new("mr"), &data)])?
        .output;
    let copy = DicomFile::parse(
        output[0].1.clone().into(),
        &ritk_dicom::ParseBudget::DEFAULT,
    )?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    let expected: Vec<_> = samples
        .iter()
        .map(|&v| u16::from_le_bytes(i16::try_from(v).expect("12-bit").to_le_bytes()))
        .collect();
    verify(&copy, &file, &expected)
}

#[test]
fn invalid_second_source_blocks_the_copy_and_rolls_back_converted_files() -> Result<()> {
    let _trace = trace();
    for cause in [
        "prior-loss",
        "sign",
        "precision",
        "bad-fragment",
        "mixed-mode",
        "irreversible-under-lossless-uid",
        "wrong-predictor",
    ] {
        let arrange = tracing::info_span!("arrange", cause).entered();
        let first = encode(&source(&Syntax::Jpeg2000Lossless, 1)?)?;
        let mut file = source(&Syntax::Jpeg2000Lossless, 2)?;
        match cause {
            "prior-loss" => {
                file.put_value(Tag::new(0x28, 0x2110), VR::CS, "01");
            }
            "sign" => set_layout(&mut file, 16, true),
            "precision" => set_layout(&mut file, 12, false),
            "bad-fragment" => {
                set_frame(&mut file, &Syntax::Jpeg2000Lossless, vec![0xff, 0x4f, 0, 1])
            }
            "mixed-mode" => {
                file.update_meta(|m| m.transfer_syntax = Syntax::Jpeg2000Lossy.uid().into())
            }
            "irreversible-under-lossless-uid" => {
                // The UID claims lossless and all pixel attributes match. Only
                // the stream exposes the irreversible 9/7 wavelet and quantization.
                let samples = raster().into_iter().map(i32::from).collect::<Vec<_>>();
                let frame = encode_grayscale_j2k(
                    &samples,
                    8,
                    8,
                    16,
                    PixelSignedness::Unsigned,
                    Jpeg2000Encoding::Lossy {
                        decomposition_levels: 2,
                        quantization_step: QuantizationStep::new(4.0)?,
                    },
                )?;
                set_frame(&mut file, &Syntax::Jpeg2000Lossless, frame);
            }
            "wrong-predictor" => {
                // Above-only prediction is valid in .57 but cannot pass
                // through under the receiver's selection-1 syntax (.70).
                file = source(&Syntax::JpegLosslessNonHierarchical, 2)?;
                file.update_meta(|m| {
                    m.transfer_syntax = Syntax::JpegLosslessFirstOrderPrediction.uid().into()
                });
            }
            _ => unreachable!(),
        }
        let second = encode(&file)?;
        let dir = tempfile::tempdir()?;
        let dest = tempfile::tempdir()?;
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        std::fs::write(&a, &first)?;
        std::fs::write(&b, &second)?;
        let profile = CodedStudyProfile::new(CODE)?;
        drop(arrange);
        let act = tracing::info_span!("act", cause).entered();
        let buffer = profile.export_buffers(vec![(&a, &first), (&b, &second)]);
        let disk = profile.export_selection(dir.path(), &[&a, &b], dest.path());
        drop(act);
        let _check = tracing::info_span!("assert", cause).entered();
        assert_eq!(buffer.err(), Some(CodedExportError::Syntax));
        assert_eq!(disk.err(), Some(CodedExportError::Syntax));
        assert!(std::fs::read_dir(dest.path())?.next().is_none());
        assert_eq!(std::fs::read(&a)?, first);
        assert_eq!(std::fs::read(&b)?, second);
    }
    Ok(())
}

#[test]
fn an_out_of_range_modular_source_must_never_be_silently_clamped() -> Result<()> {
    use zune_core::{bit_depth::BitDepth, colorspace::ColorSpace, options::EncoderOptions};
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    // zune-jpegxl 0.4.0 takes grayscale values as native i16. The high
    // unsigned half of this raster becomes negative modular samples.
    let raw: Vec<_> = raster().iter().flat_map(|s| s.to_ne_bytes()).collect();
    let options = EncoderOptions::new(8, 8, ColorSpace::Luma, BitDepth::Sixteen);
    let frame = zune_jpegxl::JxlSimpleEncoder::new(&raw, options)
        .encode()
        .expect("modular JPEG XL");
    let mut file = phantom(1)?;
    set_layout(&mut file, 16, false);
    set_frame(&mut file, &Syntax::JpegXlLossless, frame);
    let data = encode(&file)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let result = CodedStudyProfile::new(CODE)?.export_buffers(vec![(Path::new("image"), &data)]);
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(result.err(), Some(CodedExportError::Syntax));
    Ok(())
}

#[test]
fn mixed_encodings_in_one_study_keep_an_independent_conversion_count() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut converted = source(&Syntax::Jpeg2000Lossless, 1)?;
    let size = converted.encapsulated_frame(0)?.len();
    for (key, n) in [
        (1, 0u64),
        (2, u64::try_from(size)?),
        (3, u64::try_from(size)?),
    ] {
        converted.put_value(
            Tag::new(0x7fe0, key),
            if key == 3 { VR::UV } else { VR::OV },
            if key == 3 {
                PrimitiveValue::from(n)
            } else {
                PrimitiveValue::from(n.to_le_bytes().to_vec())
            },
        );
    }
    let first = encode(&converted)?;
    let native = source(&Syntax::ExplicitVrLittleEndian, 2)?;
    let second = encode(&native)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let result = CodedStudyProfile::new(CODE)?.export_buffers_report(vec![
        (Path::new("one"), &first),
        (Path::new("two"), &second),
    ])?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(result.converted, 1);
    assert_eq!(result.export.output.len(), 2);
    for ((_, bytes), src) in result.export.output.iter().zip([&converted, &native]) {
        let copy = DicomFile::parse(bytes.clone().into(), &ritk_dicom::ParseBudget::DEFAULT)?;
        verify(&copy, src, &raster())?;
    }
    Ok(())
}

#[test]
fn every_stored_code_survives_native_conversion_for_both_signs() -> Result<()> {
    let _trace = trace();
    let profile = CodedStudyProfile::new(CODE)?;
    for bits in 12..=16 {
        for signed in [false, true] {
            let arrange = tracing::info_span!("arrange", bits, signed).entered();
            let mut file = phantom(1)?;
            set_layout(&mut file, bits, signed);
            let rows = 1u16 << (bits - 8);
            file.put_value(Tag::new(0x28, 0x10), VR::US, PrimitiveValue::from(rows));
            file.put_value(Tag::new(0x28, 0x11), VR::US, PrimitiveValue::from(256u16));
            let modulus = 1u32 << bits;
            let raw = (0..modulus)
                .flat_map(|v| u16::try_from(v).expect("stored code").to_le_bytes())
                .collect();
            set_frame(&mut file, &Syntax::DeflatedExplicitVrLittleEndian, raw);
            let data = encode(&file)?;
            drop(arrange);
            let act = tracing::info_span!("act", bits, signed).entered();
            let output = profile.export_buffers(vec![(Path::new("image"), &data)])?;
            let copy = DicomFile::parse(
                output.output[0].1.clone().into(),
                &ritk_dicom::ParseBudget::DEFAULT,
            )?;
            drop(act);
            let _check = tracing::info_span!("assert").entered();
            let expected: Vec<_> = (0..modulus)
                .map(|n| {
                    let code = if signed && n >= modulus / 2 {
                        n + (65536 - modulus)
                    } else {
                        n
                    };
                    u16::try_from(code).expect("canonical 16-bit word")
                })
                .collect();
            verify(&copy, &file, &expected)?;
        }
    }
    Ok(())
}

#[test]
fn optional_edit_changes_only_the_selected_region_after_conversion() -> Result<()> {
    use ritk_io::format::dicom::anonymize::{MaskFrame, MaskRect, TextMaskEditor};
    use std::ops::ControlFlow;
    struct Review;
    impl TextMaskEditor for Review {
        fn select(
            &mut self,
            frame: MaskFrame<'_>,
            _proposals: Vec<MaskRect>,
        ) -> Result<ControlFlow<(), Vec<MaskRect>>> {
            assert_eq!(frame.samples, raster());
            Ok(ControlFlow::Continue(vec![MaskRect {
                left: 3,
                right: 5,
                top: 1,
                bottom: 2,
            }]))
        }
    }
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let file = source(&Syntax::Jpeg2000Lossless, 1)?;
    let data = encode(&file)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let (result, counts) = CodedStudyProfile::new(CODE)?
        .export_buffers_report_with_editor(vec![(Path::new("image"), &data)], &mut Review)?;
    let copy = DicomFile::parse(
        result.export.output[0].1.clone().into(),
        &ritk_dicom::ParseBudget::DEFAULT,
    )?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!((result.converted, counts.regions, counts.frames), (1, 1, 1));
    let mut expected = raster();
    expected[11..13].fill(0);
    verify(&copy, &file, &expected)
}

#[test]
fn two_field_export_contract_survives_conversion() -> Result<()> {
    use ritk_io::format::dicom::anonymize::{CodedStudyExport, CodedStudyFiles};
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let file = source(&Syntax::Jpeg2000Lossless, 1)?;
    let bytes = encode(&file)?;
    let profile = CodedStudyProfile::new(CODE)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let CodedStudyExport { output, clock } =
        profile.export_buffers(vec![(Path::new("image"), &bytes)])?;
    let copy: CodedStudyExport<CodedStudyFiles> = CodedStudyExport { output, clock };
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(copy.output.len(), 1);
    let parsed = DicomFile::parse(
        copy.output[0].1.clone().into(),
        &ritk_dicom::ParseBudget::DEFAULT,
    )?;
    verify(&parsed, &file, &raster())
}

#[path = "transcode/review.rs"]
mod review;
