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
