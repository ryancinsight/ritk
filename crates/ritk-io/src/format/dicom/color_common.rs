use anyhow::{Context, Result};

use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::DicomTag;

/// Integer objects declare the stored bits; OF/OD objects encode precision in the VR.
pub(super) fn sample_precision(obj: &Dataset) -> Result<u16> {
    let encoding = ritk_dicom::ScalarEncoding::from_dataset(obj)?;
    if encoding == ritk_dicom::ScalarEncoding::Integer {
        return read_required_unsigned(obj, DicomTag::new(0x0028, 0x0101), "BitsStored");
    }
    encoding.precision(obj)
}

pub(super) const RGB_CHANNELS: usize = 3;

/// Whether PlanarConfiguration (0028,0006) describes the decoded sample
/// layout for `transfer_syntax`.
///
/// It does for native (non-encapsulated) pixel data and for encapsulated
/// native frames. It does not for codecs that reorganise sample components in
/// the bit stream (RLE, JPEG, JPEG-LS, JPEG 2000, JPEG XL): their decoders
/// always return interleaved samples, and PS3.3 C.7.6.3.1.3 says the value
/// is not meaningful there (RLE explicitly permits 1, PS3.5 Table 8.2.2-1).
pub(super) fn planar_configuration_describes_layout(
    transfer_syntax: &ritk_dicom::TransferSyntaxKind,
) -> bool {
    !transfer_syntax.is_encapsulated() || transfer_syntax.has_native_frame_layout()
}

pub(super) fn read_required_unsigned(obj: &Dataset, tag: DicomTag, name: &str) -> Result<u16> {
    let attribute = obj.element(tag).with_context(|| {
        format!(
            "DICOM missing required {name} ({:04X},{:04X})",
            tag.group, tag.element
        )
    })?;
    let cardinality = attribute.value().cardinality();
    if cardinality != 1 {
        anyhow::bail!(
            "DICOM required {name} ({:04X},{:04X}) has cardinality={cardinality}; expected exactly 1",
            tag.group,
            tag.element
        );
    }
    attribute.to_num::<u16>().with_context(|| {
        format!(
            "DICOM required {name} ({:04X},{:04X}) is not an unsigned scalar",
            tag.group, tag.element
        )
    })
}

pub(super) fn read_required<T>(
    obj: &ritk_dicom::dataset::DicomFile,
    tag: DicomTag,
    name: &str,
) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    obj.element(tag)
        .with_context(|| format!("{name} absent"))?
        .to_str()
        .with_context(|| format!("{name} unreadable"))?
        .trim()
        .parse::<T>()
        .with_context(|| format!("{name} invalid"))
}

pub(super) fn read_optional<T: std::str::FromStr>(
    obj: &ritk_dicom::dataset::DicomFile,
    tag: DicomTag,
) -> Option<T> {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_str().ok())
        .and_then(|s| s.trim().parse().ok())
}

pub(super) fn required_string(
    obj: &ritk_dicom::dataset::DicomFile,
    tag: DicomTag,
    name: &str,
) -> Result<String> {
    Ok(obj
        .element(tag)
        .with_context(|| format!("{name} absent"))?
        .to_str()
        .with_context(|| format!("{name} unreadable"))?
        .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ritk_dicom::dataset::Dataset;
    use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};

    const BITS_STORED: DicomTag = DicomTag::new(0x0028, 0x0101);

    #[test]
    fn required_unsigned_rejects_missing_and_malformed_values() {
        let mut object = Dataset::new();
        let missing = read_required_unsigned(&object, BITS_STORED, "BitsStored")
            .expect_err("missing BitsStored must be rejected");
        assert!(
            missing.to_string().contains("missing required BitsStored"),
            "expected missing attribute error, got {missing:#}"
        );

        object.put(DataElement::new(
            BITS_STORED,
            VR::LO,
            PrimitiveValue::from("twelve"),
        ));
        let malformed = read_required_unsigned(&object, BITS_STORED, "BitsStored")
            .expect_err("malformed BitsStored must be rejected");
        assert!(
            malformed.to_string().contains("is not an unsigned scalar"),
            "expected malformed attribute error, got {malformed:#}"
        );

        object.put(DataElement::new(
            BITS_STORED,
            VR::US,
            PrimitiveValue::U16([12_u16, 16][..].into()),
        ));
        let multi_value = read_required_unsigned(&object, BITS_STORED, "BitsStored")
            .expect_err("multi-valued BitsStored must be rejected");
        assert!(
            multi_value.to_string().contains("cardinality=2"),
            "expected exact cardinality error, got {multi_value:#}"
        );

        object.put(DataElement::new(
            BITS_STORED,
            VR::US,
            PrimitiveValue::from(12_u16),
        ));
        assert_eq!(
            read_required_unsigned(&object, BITS_STORED, "BitsStored")
                .expect("valid BitsStored must decode"),
            12
        );
    }

    /// #1310: PlanarConfiguration constrains only native layouts; codec
    /// streams (RLE, JPEG, JPEG-LS, J2K) decode to interleaved samples.
    #[test]
    fn planar_configuration_is_meaningful_only_for_native_layouts() {
        use ritk_dicom::TransferSyntaxKind as Ts;
        for native in [
            Ts::ExplicitVrLittleEndian,
            Ts::ImplicitVrLittleEndian,
            Ts::DeflatedExplicitVrLittleEndian,
            Ts::EncapsulatedUncompressed,
            Ts::DeflatedImageFrame,
        ] {
            assert!(planar_configuration_describes_layout(&native), "{native:?}");
        }
        for codec in [
            Ts::RleLossless,
            Ts::JpegBaseline,
            Ts::JpegLosslessFirstOrderPrediction,
            Ts::JpegLsLossless,
            Ts::Jpeg2000Lossless,
        ] {
            assert!(!planar_configuration_describes_layout(&codec), "{codec:?}");
        }
    }
}
