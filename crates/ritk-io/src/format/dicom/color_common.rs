use anyhow::{Context, Result};

use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::{DicomTag, VR};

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
fn planar_configuration_describes_layout(transfer_syntax: &ritk_dicom::TransferSyntaxKind) -> bool {
    !transfer_syntax.is_encapsulated() || transfer_syntax.has_native_frame_layout()
}

/// Decoded RGB sample order of one frame, resolved from PlanarConfiguration
/// (0028,0006) and the transfer syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RgbSampleOrder {
    /// `R1 G1 B1 R2 G2 B2 …`: the loaders' output order.
    Interleaved,
    /// Native color-by-plane data (PlanarConfiguration=1, PS3.3
    /// C.7.6.3.1.3): every R sample of the frame, then every G, then every B.
    ColorByPlane,
}

/// PlanarConfiguration (0028,0006) as declared: `None` when absent.
///
/// A present element must hold exactly one US value. An empty, multivalued
/// or non-US element is an error, never the absent default, because guessing
/// the layout of present but unreadable metadata can silently scramble the
/// color planes.
pub(super) fn planar_configuration(obj: &Dataset) -> Result<Option<u16>> {
    let Some(attribute) = obj.get(PLANAR_CONFIGURATION) else {
        return Ok(None);
    };
    let vr = attribute.vr();
    let cardinality = attribute.value().cardinality();
    if vr != VR::US || cardinality != 1 {
        anyhow::bail!(
            "DICOM PlanarConfiguration (0028,0006) must hold one US value; found VR {vr} with {cardinality} values"
        );
    }
    attribute
        .to_num::<u16>()
        .map(Some)
        .context("DICOM PlanarConfiguration (0028,0006) is not an unsigned scalar")
}

const PLANAR_CONFIGURATION: DicomTag = DicomTag::new(0x0028, 0x0006);

/// Resolve the decoded sample order for a declared PlanarConfiguration.
///
/// Absent means 0. Only the enumerated values 0 and 1 are accepted. Codec
/// streams decode to interleaved samples whatever the header declares (#1310).
pub(super) fn rgb_sample_order(
    planar_configuration: Option<u16>,
    transfer_syntax: &ritk_dicom::TransferSyntaxKind,
) -> Result<RgbSampleOrder> {
    match planar_configuration.unwrap_or(0) {
        0 => Ok(RgbSampleOrder::Interleaved),
        1 if planar_configuration_describes_layout(transfer_syntax) => {
            Ok(RgbSampleOrder::ColorByPlane)
        }
        1 => Ok(RgbSampleOrder::Interleaved),
        other => anyhow::bail!(
            "DICOM RGB PlanarConfiguration must be 0 (interleaved) or 1 (color-by-plane); declares {other}"
        ),
    }
}

/// Rewrite one decoded frame into interleaved RGB order.
///
/// A color-by-plane frame of `pixels` pixels becomes
/// `out[p * 3 + c] = frame[c * pixels + p]`. `scratch` receives the
/// interleaved samples and is swapped into `frame`, so callers decoding many
/// frames reuse one frame of scratch storage.
///
/// # Errors
///
/// Returns an error when `frame` does not hold exactly `pixels * 3` samples.
pub(super) fn interleave_rgb_frame(
    order: RgbSampleOrder,
    frame: &mut Vec<f32>,
    pixels: usize,
    scratch: &mut Vec<f32>,
) -> Result<()> {
    if order == RgbSampleOrder::Interleaved {
        return Ok(());
    }
    let expected = pixels
        .checked_mul(RGB_CHANNELS)
        .context("DICOM RGB frame sample count overflow")?;
    if frame.len() != expected {
        anyhow::bail!(
            "DICOM color-by-plane RGB frame holds {} samples; expected {expected}",
            frame.len()
        );
    }
    let (red, rest) = frame.split_at(pixels);
    let (green, blue) = rest.split_at(pixels);
    scratch.clear();
    scratch.extend(
        red.iter()
            .zip(green)
            .zip(blue)
            .flat_map(|((&r, &g), &b)| [r, g, b]),
    );
    std::mem::swap(frame, scratch);
    Ok(())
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

    /// #1310: a 2x3 color-by-plane frame interleaves as
    /// `out[p * 3 + c] = in[c * 6 + p]`; interleaved input is untouched.
    #[test]
    fn color_by_plane_frames_interleave_and_reject_bad_lengths() {
        let planes: Vec<f32> = (0..18).map(|v| v as f32).collect();
        let mut frame = planes.clone();
        let mut scratch = Vec::new();
        interleave_rgb_frame(RgbSampleOrder::ColorByPlane, &mut frame, 6, &mut scratch)
            .expect("color-by-plane frame must interleave");
        let source = &planes;
        let expected: Vec<f32> = (0..6)
            .flat_map(|p| (0..3).map(move |c| source[c * 6 + p]))
            .collect();
        assert_eq!(frame, expected);
        assert_eq!(&frame[..6], &[0.0, 6.0, 12.0, 1.0, 7.0, 13.0]);

        let mut untouched = planes.clone();
        interleave_rgb_frame(RgbSampleOrder::Interleaved, &mut untouched, 6, &mut scratch)
            .expect("interleaved frame passes through");
        assert_eq!(untouched, planes);

        let mut short = vec![0.0; 17];
        let error = interleave_rgb_frame(RgbSampleOrder::ColorByPlane, &mut short, 6, &mut scratch)
            .expect_err("short frame must be rejected");
        assert!(error.to_string().contains("holds 17 samples; expected 18"));
    }

    /// A present PlanarConfiguration is one US value; only absence means 0.
    #[test]
    fn planar_configuration_requires_one_us_value() {
        let mut object = Dataset::new();
        assert_eq!(planar_configuration(&object).ok(), Some(None));
        for value in [0_u16, 1] {
            object.put(DataElement::new(
                PLANAR_CONFIGURATION,
                VR::US,
                PrimitiveValue::from(value),
            ));
            assert_eq!(planar_configuration(&object).ok(), Some(Some(value)));
        }
        let malformed = [
            (VR::US, PrimitiveValue::Empty, "VR US with 0 values"),
            (
                VR::US,
                PrimitiveValue::U16([0_u16, 1][..].into()),
                "VR US with 2 values",
            ),
            (VR::LO, PrimitiveValue::from("1"), "VR LO with 1 values"),
            (VR::SS, PrimitiveValue::from(1_i16), "VR SS with 1 values"),
        ];
        for (vr, value, found) in malformed {
            object.put(DataElement::new(PLANAR_CONFIGURATION, vr, value));
            let error = planar_configuration(&object).expect_err("malformed value rejected");
            assert!(error.to_string().contains(found), "{error}");
        }
    }

    /// #1310: only 0 and 1 are valid; 1 means color-by-plane for native data.
    #[test]
    fn planar_configuration_resolves_sample_order() {
        use ritk_dicom::TransferSyntaxKind as Ts;
        let native = Ts::ExplicitVrLittleEndian;
        assert_eq!(
            rgb_sample_order(None, &native).ok(),
            Some(RgbSampleOrder::Interleaved)
        );
        assert_eq!(
            rgb_sample_order(Some(1), &native).ok(),
            Some(RgbSampleOrder::ColorByPlane)
        );
        assert_eq!(
            rgb_sample_order(Some(1), &Ts::RleLossless).ok(),
            Some(RgbSampleOrder::Interleaved)
        );
        for ts in [native, Ts::RleLossless] {
            let error = rgb_sample_order(Some(2), &ts).expect_err("2 is not enumerated");
            assert!(error.to_string().contains("declares 2"), "{error}");
        }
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
