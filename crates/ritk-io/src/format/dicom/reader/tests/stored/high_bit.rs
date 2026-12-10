//! High-bit declaration parity across display and stored-reader ingress.

use super::{write_ct_slice, DicomReadBudget, DicomStoredImportError, DicomTag, VR};
use crate::format::dicom::reader::{
    decode_dicom_series, load_dicom_series_stored, scan_dicom_files, scan_dicom_part10_bytes,
};
use ritk_dicom::dataset::DicomFile;

#[test]
fn readers_require_low_aligned_high_bit_on_every_slice() -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let budget = DicomReadBudget::DEFAULT;
    let dir = tracing::info_span!("arrange", fixture = "temporary directory")
        .in_scope(tempfile::tempdir)?;
    let paths = [dir.path().join("s0.dcm"), dir.path().join("s1.dcm")];
    let high_bit = DicomTag::new(0x0028, 0x0102);
    for (signedness, expected) in [(0_u16, 2748.0), (1, -1348.0)] {
        let _case = tracing::info_span!("pixel_representation", signedness).entered();
        tracing::info_span!("arrange", high_bit = 11).in_scope(|| -> anyhow::Result<()> {
            for (index, path) in paths.iter().enumerate() {
                write_ct_slice(
                    path,
                    "2.25.73010",
                    u32::try_from(index)? + 1,
                    if index == 0 { 0.0 } else { 1.0 },
                    "1.2.840.10008.1.2.1",
                    "MONOCHROME2",
                    1.0,
                    0.0,
                    &[0x0abc; 4],
                );
                let mut file = DicomFile::open(path)?;
                file.put_value(DicomTag::new(0x0028, 0x0101), VR::US, 12_u16);
                file.put_value(high_bit, VR::US, 11_u16);
                file.put_value(DicomTag::new(0x0028, 0x0103), VR::US, signedness);
                file.write_to_file(path)?;
            }
            Ok(())
        })?;
        let scan = || -> anyhow::Result<_> {
            let first = std::fs::read(&paths[0])?;
            let second = std::fs::read(&paths[1])?;
            Ok([
                scan_dicom_files(&paths)?,
                scan_dicom_part10_bytes(&[("first", &first), ("second", &second)])?,
            ])
        };
        for series in tracing::info_span!("act", operation = "scan low aligned").in_scope(scan)? {
            let (volume, bytes) = tracing::info_span!("act", operation = "decode low aligned")
                .in_scope(|| -> anyhow::Result<_> {
                    let volume = decode_dicom_series(series.clone(), &budget)?.volume;
                    let stored = load_dicom_series_stored(series, &budget)?;
                    let bytes = stored.series().volumes()[0]
                        .samples()
                        .encode(ritk_codecs::ByteOrder::LeastSignificantByteFirst)?;
                    Ok((volume, bytes))
                })?;
            tracing::info_span!("assert", high_bit = 11).in_scope(|| {
                assert_eq!(volume, [expected; 8]);
                let word = if signedness == 0 {
                    [0xbc, 0x0a]
                } else {
                    [0xbc, 0xfa]
                };
                assert_eq!(bytes, word.repeat(8));
            });
        }

        tracing::info_span!("arrange", high_bit = 15).in_scope(|| -> anyhow::Result<()> {
            let mut second = DicomFile::open(&paths[1])?;
            second.put_value(high_bit, VR::US, 15_u16);
            second.put_value(
                DicomTag::new(0x7fe0, 0x0010),
                VR::OW,
                [0xc0, 0xab].repeat(4),
            );
            second.write_to_file(&paths[1])?;
            Ok(())
        })?;
        for series in tracing::info_span!("act", operation = "scan shifted").in_scope(scan)? {
            let first_high_bit = series.metadata.high_bit;
            let (display, stored) = tracing::info_span!("act", operation = "decode shifted")
                .in_scope(|| {
                    (
                        decode_dicom_series(series.clone(), &budget),
                        load_dicom_series_stored(series, &budget),
                    )
                });
            tracing::info_span!("assert", high_bit = 15).in_scope(|| {
                assert_eq!(first_high_bit, Some(11), "the first slice is valid");
                let error = display.expect_err("display reader must reject shifted placement");
                assert!(format!("{error:#}").contains("HighBit=15"));
                match stored {
                    Err(DicomStoredImportError::UnexpectedHighBit {
                        bits_stored: 12,
                        high_bit: 15,
                    }) => {}
                    Err(error) => panic!("expected HighBit rejection, got {error:#}"),
                    Ok(imported) => panic!(
                        "stored reader emitted shifted words: {:?}",
                        imported.series().volumes()[0].samples()
                    ),
                }
            });
        }
    }
    Ok(())
}
