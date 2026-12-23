//! Known stored samples across the two public coded export destinations.
use super::*;
use ritk_codecs::{
    jpeg::{encode_grayscale_jpeg_lossless, JpegLosslessPrediction},
    jpeg_2000::{
        encode_grayscale_htj2k,
        encoder::{encode_grayscale_j2k, Jpeg2000Encoding},
    },
};
use ritk_dicom::{
    dataset::{DataElement, PixelFragments, PrimitiveValue},
    PixelSignedness, TransferSyntaxKind as Syntax,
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
        let result = profile.export_buffers(vec![(&path, &data)])?;
        let saved = profile.export_selection(dir.path(), &[&path], out.path())?;
        drop(act);
        let _check = tracing::info_span!("assert", ?syntax).entered();
        assert_eq!(saved.output.instances_written, 1);
        assert_eq!((saved.converted, result.converted), (1, 1));
        assert_eq!(result.output.len(), 1);
        let memory = DicomFile::parse(
            result.output[0].1.clone().into(),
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
