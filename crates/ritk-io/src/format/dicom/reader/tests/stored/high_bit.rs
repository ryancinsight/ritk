//! File and retained-byte ingress must both honor each instance's pixel alignment.

use super::{write_ct_slice, DicomReadBudget, DicomStoredImportError, DicomTag, VR};
use crate::format::dicom::reader::{
    decode_dicom_series, load_dicom_series_stored, scan_dicom_files, scan_dicom_part10_bytes,
};
use ritk_dicom::dataset::DicomFile;

#[test]
fn readers_extract_each_slices_stored_field_before_classifying_padding() -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let directory = tracing::info_span!("arrange").in_scope(tempfile::tempdir)?;
    let paths = [
        directory.path().join("s0.dcm"),
        directory.path().join("s1.dcm"),
    ];
    let high_bit = DicomTag::new(0x0028, 0x0102);
    let padding = DicomTag::new(0x0028, 0x0120);
    let limit = DicomTag::new(0x0028, 0x0121);
    let budget = DicomReadBudget::DEFAULT;
    for signed in [false, true] {
        for (i, path) in paths.iter().enumerate() {
            // Two encodings of [0xabc, 0x800, 0x7ff, 0xfff]. All unused bits are one.
            let words = if i == 0 {
                [0xfabc, 0xf800, 0xf7ff, 0xffff]
            } else {
                [0xabcf, 0x800f, 0x7fff, 0xffff]
            };
            write_ct_slice(
                path,
                "2.25.73010",
                u32::try_from(i)? + 1,
                f64::from(u32::try_from(i)?),
                "1.2.840.10008.1.2.1",
                "MONOCHROME2",
                1.0,
                0.0,
                &words,
            );
            let mut file = DicomFile::open(path)?;
            file.put_value(DicomTag::new(0x28, 0x0101), VR::US, 12_u16);
            file.put_value(high_bit, VR::US, if i == 0 { 11_u16 } else { 15 });
            file.put_value(DicomTag::new(0x28, 0x0103), VR::US, u16::from(signed));
            if i == 1 {
                if signed {
                    file.put_value(padding, VR::SS, -2048_i16);
                    file.put_value(limit, VR::SS, -1348_i16);
                } else {
                    file.put_value(padding, VR::US, 2048_u16);
                    file.put_value(limit, VR::US, 2748_u16);
                }
            }
            file.write_to_file(path)?;
        }
        let scan = || -> anyhow::Result<_> {
            let first = std::fs::read(&paths[0])?;
            let second = std::fs::read(&paths[1])?;
            Ok([
                scan_dicom_files(&paths)?,
                scan_dicom_part10_bytes(&[("first", &first), ("second", &second)])?,
            ])
        };
        let expected: [i16; 4] = if signed {
            [-1348, -2048, 2047, -1]
        } else {
            [2748, 2048, 2047, 4095]
        };
        for series in scan()? {
            let volume = tracing::info_span!("act", signed)
                .in_scope(|| decode_dicom_series(series.clone(), &budget))?
                .volume;
            let stored = load_dicom_series_stored(series, &budget)?;
            let _assert = tracing::info_span!("assert", signed).entered();
            for (i, &sample) in volume.iter().enumerate() {
                // The padded samples 4 and 5 hold CT air (#1570).
                let air = matches!(i, 4 | 5).then_some(-1000.0);
                assert_eq!(sample, air.unwrap_or(f32::from(expected[i % 4])));
                assert_eq!(
                    stored.series().volumes()[0].samples().integer_at(i),
                    Some(i128::from(expected[i % 4]))
                );
                assert_eq!(stored.is_padding(i), Some(matches!(i, 4 | 5)));
            }
            assert_eq!(volume.len(), 8);
            assert_eq!(stored.is_padding(8), None);
        }
        for invalid in [10_u16, 16, u16::MAX] {
            let mut file = DicomFile::open(&paths[1])?;
            file.put_value(high_bit, VR::US, invalid);
            file.write_to_file(&paths[1])?;
            for series in scan()? {
                let display =
                    decode_dicom_series(series.clone(), &budget).expect_err("invalid field");
                assert!(format!("{display:#}").contains(&format!("HighBit={invalid}")));
                assert!(matches!(load_dicom_series_stored(series, &budget),
                    Err(DicomStoredImportError::UnexpectedHighBit {bits_stored: 12, high_bit}) if high_bit == invalid));
            }
        }
    }
    Ok(())
}
