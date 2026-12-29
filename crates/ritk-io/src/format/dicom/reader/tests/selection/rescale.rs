//! Part 10 regressions for scalar Modality LUT coefficients (#1938).
use super::fixtures::{instance, SERIES};
use crate::{decode_dicom_series, scan_dicom_part10_bytes, DicomReadBudget};
use anyhow::Result;
use ritk_dicom::dataset::{DicomTag, VR};
use ritk_dicom::{tags, NativeBackend};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

fn plane(coefficients: Option<(&str, &str)>) -> Result<Vec<u8>> {
    let mut file = ritk_dicom::parse_bytes_with_budget::<NativeBackend>(
        &instance(Some(SERIES), 1, 0),
        &DicomReadBudget::DEFAULT.parser(),
    )?;
    file.put_value(tags::PIXEL_REPRESENTATION, VR::US, 1_u16);
    file.put_value(DicomTag::new(0x0028, 0x0120), VR::SS, -2000_i16);
    if let Some((slope, intercept)) = coefficients {
        file.put_value(tags::RESCALE_SLOPE, VR::DS, slope);
        file.put_value(tags::RESCALE_INTERCEPT, VR::DS, intercept);
    }
    let pixels: Vec<u8> = [-2000_i16, -100, 0, 1024]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    file.put_value(DicomTag::new(0x7FE0, 0x0010), VR::OW, pixels);
    let mut bytes = Vec::new();
    file.write_all(&mut bytes)?;
    Ok(bytes)
}

/// The RIDER Lung PET-CT source uses exactly six bytes for the intercept
/// and defines padding in stored coordinates. The independent HU table
/// includes the padded sample, a negative sample, air and water.
#[test]
fn scalar_rescale_preserves_stored_padding_and_calibrates_signed_ct() -> Result<()> {
    let _trace = trace();
    let rider = [-3024., -1124., -1024., 0.];
    for (coefficients, expected) in [
        (Some((" 1", " -1024")), rider),
        (Some(("1.0 ", "-1024.0 ")), rider),
        (Some((" -2.5E-1", " +4 ")), [504., 29., 4., -252.]),
        (Some(("", "")), [-2000., -100., 0., 1024.]),
        (None, [-2000., -100., 0., 1024.]),
    ] {
        let bytes = info_span!("arrange").in_scope(|| plane(coefficients))?;
        let decoded = info_span!("act").in_scope(|| {
            let scan = scan_dicom_part10_bytes(&[("ct", &bytes)])?;
            decode_dicom_series(scan, &DicomReadBudget::DEFAULT)
        })?;
        info_span!("assert").in_scope(|| {
            if coefficients == Some((" 1", " -1024")) {
                assert!(bytes
                    .windows(14)
                    .any(|w| w == b"\x28\0\x52\x10DS\x06\0 -1024"));
            }
            assert_eq!(&decoded.volume[..], &expected);
            for index in 0..4 {
                assert_eq!(decoded.padding.is_padding(index), Some(index == 0));
            }
        });
    }
    Ok(())
}

#[test]
fn malformed_present_rescale_is_not_an_identity_transform() -> Result<()> {
    let _trace = trace();
    for bad in [
        "1 2",
        "1\\2",
        "NaN",
        "inf",
        "1e39",
        "1e-99",
        "\t1",
        "12345678901234567",
        "  ",
    ] {
        for (coefficients, name) in [
            ((bad, "0"), "RescaleSlope"),
            (("1", bad), "RescaleIntercept"),
        ] {
            let bytes = info_span!("arrange").in_scope(|| plane(Some(coefficients)))?;
            let result = info_span!("act").in_scope(|| scan_dicom_part10_bytes(&[("ct", &bytes)]));
            info_span!("assert").in_scope(|| {
                let Some(error) = result.err() else {
                    panic!("accepted invalid {name} {bad:?}");
                };
                assert!(format!("{error:#}").contains(name), "{error:#}");
            });
        }
    }
    Ok(())
}

/// A nonzero significand can round to zero at the binary32 boundary. A small
/// representable coefficient must survive. Exponent digits alone cannot make
/// a zero significand nonzero.
#[test]
fn representable_subnormal_and_signed_zero_survive_scanning() -> Result<()> {
    let _trace = trace();
    let bytes = info_span!("arrange").in_scope(|| plane(Some((" 1e-45", "-0e-99"))))?;
    let scan = info_span!("act").in_scope(|| scan_dicom_part10_bytes(&[("ct", &bytes)]))?;
    info_span!("assert").in_scope(|| {
        let slice = &scan.metadata.slices[0];
        assert_eq!(slice.rescale_slope.to_bits(), 1);
        assert_eq!(slice.rescale_intercept.to_bits(), (-0.0_f32).to_bits());
    });
    Ok(())
}

/// The directory API builds its own pixel layout and must agree with the
/// metadata-driven scalar API even when the first component is numeric.
#[test]
fn native_series_uses_the_same_scalar_coefficients() -> Result<()> {
    let _trace = trace();
    let dir = tempfile::tempdir()?;
    for slope in [" -2.5E-1", "2\\3"] {
        info_span!("arrange").in_scope(|| -> Result<()> {
            std::fs::write(dir.path().join("ct.dcm"), plane(Some((slope, " -1024")))?)?;
            Ok(())
        })?;
        let image = info_span!("act").in_scope(|| {
            crate::read_native_dicom_series(dir.path(), &coeus_core::SequentialBackend)
        });
        let _assert = info_span!("assert").entered();
        if slope.contains('\\') {
            let Some(error) = image.err() else {
                panic!("accepted multiple RescaleSlope values");
            };
            assert!(format!("{error:#}").contains("RescaleSlope"), "{error:#}");
        } else {
            assert_eq!(
                image?.data_slice().expect("contiguous pixels"),
                &[-524., -999., -1024., -1280.]
            );
        }
    }
    Ok(())
}
