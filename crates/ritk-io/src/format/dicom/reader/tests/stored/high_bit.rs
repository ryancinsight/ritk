//! High-bit declaration parity across display and stored-reader ingress.

use super::{write_ct_slice, DicomReadBudget, DicomStoredImportError, DicomTag, VR};
use crate::format::dicom::reader::{
    decode_dicom_series, load_dicom_series_stored, scan_dicom_files, scan_dicom_part10_bytes,
};
use ritk_dicom::dataset::DicomFile;

#[test]
fn readers_require_low_aligned_high_bit_on_every_slice() -> anyhow::Result<()> {
    let budget = DicomReadBudget::DEFAULT;
    let dir = tempfile::tempdir()?;
    let paths = [dir.path().join("s0.dcm"), dir.path().join("s1.dcm")];
    let high_bit = DicomTag::new(0x0028, 0x0102);
    for (signedness, expected) in [(0_u16, 2748.0), (1, -1348.0)] {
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
        let scan = || -> anyhow::Result<_> {
            let first = std::fs::read(&paths[0])?;
            let second = std::fs::read(&paths[1])?;
            Ok([
                scan_dicom_files(&paths)?,
                scan_dicom_part10_bytes(&[("first", &first), ("second", &second)])?,
            ])
        };
        for series in scan()? {
            assert_eq!(
                decode_dicom_series(series.clone(), &budget)?.volume,
                [expected; 8]
            );
            let stored = load_dicom_series_stored(series, &budget)?;
            let bytes = stored.series().volumes()[0]
                .samples()
                .encode(ritk_codecs::ByteOrder::LeastSignificantByteFirst)?;
            let word = if signedness == 0 {
                [0xbc, 0x0a]
            } else {
                [0xbc, 0xfa]
            };
            assert_eq!(bytes, word.repeat(8));
        }

        let mut second = DicomFile::open(&paths[1])?;
        second.put_value(high_bit, VR::US, 15_u16);
        second.put_value(
            DicomTag::new(0x7fe0, 0x0010),
            VR::OW,
            [0xc0, 0xab].repeat(4),
        );
        second.write_to_file(&paths[1])?;
        for series in scan()? {
            assert_eq!(
                series.metadata.high_bit,
                Some(11),
                "the first slice is valid"
            );
            let error = decode_dicom_series(series.clone(), &budget)
                .expect_err("display reader must reject shifted placement");
            assert!(format!("{error:#}").contains("HighBit=15"));
            match load_dicom_series_stored(series, &budget) {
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
        }
    }
    Ok(())
}
