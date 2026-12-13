//! Overlays: whole Overlay Plane Module removal (#1366) and overlay bits
//! embedded in Pixel Data (#1367).
//!
//! PS3.3 C.9.2 makes Overlay Rows, Columns, Type, Origin, Bits Allocated, Bit
//! Position and Data Type 1, and PS3.15 Annex E Table E.1-1 gives Overlay
//! Data and Overlay Comments action X, so every element of each even group
//! 6000–601E goes. Retired objects (PS3.5 8.1.2, retired PS3.3 C.9.2.1.1
//! usage) keep overlays in the bits of each Pixel Data cell above High Bit;
//! those are masked in native data and refused in encapsulated data.

use super::tests_verify::build_object;
use super::{anonymize_object, AnonymizationProfile, AnonymizeOptions, PixelCleaningError};
use crate::format::overlay::is_overlay_group;
use anyhow::Result;
use ritk_codecs::byte_decode::ByteOrder;
use ritk_codecs::pixel_layout::{decode_stored_pixel_frame_at, PixelLayout, PixelSignedness};
use ritk_dicom::dataset::{DicomFile, DicomTag, PixelFragments, VR};
use ritk_dicom::ParseBudget;

const PIXEL_DATA: DicomTag = DicomTag::new(0x7FE0, 0x0010);
const PROFILES: [AnonymizationProfile; 4] = [
    AnonymizationProfile::Basic,
    AnonymizationProfile::BasicReplaceUids,
    AnonymizationProfile::Aggressive,
    AnonymizationProfile::Enhanced,
];

fn options(profile: AnonymizationProfile) -> AnonymizeOptions {
    AnonymizeOptions {
        profile,
        ..AnonymizeOptions::default()
    }
}

/// A 2x2 image, 16 bits allocated, `stored` bits ending at bit `stored - 1`.
fn image(stored: u16, signedness: PixelSignedness, cells: [u16; 4]) -> DicomFile {
    let mut object = build_object("2.25.1366", "2.25.1367", "2.25.1368");
    object.put_value(DicomTag::new(0x0028, 0x0101), VR::US, stored);
    object.put_value(DicomTag::new(0x0028, 0x0102), VR::US, stored - 1);
    object.put_value(DicomTag::new(0x0028, 0x0103), VR::US, u16::from(signedness));
    let bytes: Vec<u8> = cells.iter().flat_map(|cell| cell.to_le_bytes()).collect();
    object.put_value(PIXEL_DATA, VR::OW, bytes);
    object
}

/// Every Overlay Plane Module attribute, as a separate 1-bit plane.
fn put_overlay_plane(object: &mut DicomFile, group: u16) {
    let tag = |element| DicomTag::new(group, element);
    object.put_value(tag(0x0010), VR::US, 2_u16); // Overlay Rows
    object.put_value(tag(0x0011), VR::US, 2_u16); // Overlay Columns
    object.put_value(tag(0x0015), VR::IS, "1"); // Number of Frames in Overlay
    object.put_value(tag(0x0022), VR::LO, "outline by Doe"); // Overlay Description
    object.put_value(tag(0x0040), VR::CS, "R"); // Overlay Type
    object.put_value(tag(0x0045), VR::LO, "USER"); // Overlay Subtype
    object.put_value(tag(0x0050), VR::SS, [1_i16, 1]); // Overlay Origin
    object.put_value(tag(0x0051), VR::US, 1_u16); // Image Frame Origin
    object.put_value(tag(0x0100), VR::US, 1_u16); // Overlay Bits Allocated
    object.put_value(tag(0x0102), VR::US, 0_u16); // Overlay Bit Position
    object.put_value(tag(0x1001), VR::CS, "1"); // Overlay Activation Layer
    object.put_value(tag(0x1301), VR::IS, "4"); // ROI Area
    object.put_value(tag(0x1302), VR::DS, "17.5"); // ROI Mean
    object.put_value(tag(0x1303), VR::DS, "2.25"); // ROI Standard Deviation
    object.put_value(tag(0x1500), VR::LO, "Doe lesion"); // Overlay Label
    object.put_value(tag(0x3000), VR::OW, vec![0b1001_u8, 0]); // Overlay Data
    object.put_value(tag(0x4000), VR::LT, "seen by Dr Roe"); // Overlay Comments
}

/// A retired overlay kept in Pixel Data bit `bit`.
fn put_embedded_overlay(object: &mut DicomFile, bit: u16) {
    object.put_value(DicomTag::new(0x6000, 0x0010), VR::US, 2_u16);
    object.put_value(DicomTag::new(0x6000, 0x0011), VR::US, 2_u16);
    object.put_value(DicomTag::new(0x6000, 0x0040), VR::CS, "G");
    object.put_value(DicomTag::new(0x6000, 0x0050), VR::SS, [1_i16, 1]);
    object.put_value(DicomTag::new(0x6000, 0x0100), VR::US, 16_u16);
    object.put_value(DicomTag::new(0x6000, 0x0102), VR::US, bit);
}

fn cells(object: &DicomFile) -> Result<Vec<u16>> {
    let bytes = object.element(PIXEL_DATA)?.to_bytes()?;
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect())
}

/// Stored values as an independent decoder that honours High Bit reads them.
fn stored_values(cells: &[u16], signedness: PixelSignedness) -> Result<Vec<i32>> {
    let layout = PixelLayout {
        rows: 2,
        cols: 2,
        samples_per_pixel: 1,
        bits_allocated: 16,
        bits_stored: 12,
        pixel_representation: signedness,
        rescale_slope: 1.0,
        rescale_intercept: 0.0,
    };
    let bytes: Vec<u8> = cells.iter().flat_map(|cell| cell.to_le_bytes()).collect();
    let samples = decode_stored_pixel_frame_at(
        &bytes,
        layout,
        ByteOrder::LeastSignificantByteFirst,
        Some(11),
    )?;
    Ok(match signedness {
        PixelSignedness::Unsigned => samples
            .try_into_samples::<u16>()
            .map_err(|_| anyhow::anyhow!("u16 samples"))?
            .into_iter()
            .map(i32::from)
            .collect(),
        PixelSignedness::Signed => samples
            .try_into_samples::<i16>()
            .map_err(|_| anyhow::anyhow!("i16 samples"))?
            .into_iter()
            .map(i32::from)
            .collect(),
    })
}

fn reparse(object: &DicomFile) -> Result<DicomFile> {
    let mut bytes = Vec::new();
    object.write_all(&mut bytes)?;
    DicomFile::parse(bytes.into(), &ParseBudget::DEFAULT)
}

#[test]
fn every_profile_removes_the_whole_overlay_plane_module_in_both_groups() -> Result<()> {
    for profile in PROFILES {
        let mut input = image(16, PixelSignedness::Unsigned, [0, 1, 2, 3]);
        put_overlay_plane(&mut input, 0x6000);
        put_overlay_plane(&mut input, 0x6002);
        // An even group just past the overlay range is not an overlay group.
        input.put_value(DicomTag::new(0x6020, 0x0010), VR::US, 7_u16);

        let (anonymized, _) = anonymize_object(input, &options(profile.clone()))?;
        let output = reparse(&anonymized)?;
        let survivors: Vec<DicomTag> = output
            .iter()
            .map(|element| element.tag())
            .filter(|tag| (0x6000..=0x601F).contains(&tag.group))
            .collect();
        assert!(survivors.is_empty(), "{profile:?} kept {survivors:?}");
        assert!(output.get(DicomTag::new(0x6020, 0x0010)).is_some());
        assert_eq!(cells(&output)?, [0, 1, 2, 3], "{profile:?}");
    }
    assert!(is_overlay_group(0x601E) && !is_overlay_group(0x6001) && !is_overlay_group(0x6020));
    Ok(())
}

#[test]
fn embedded_overlay_bits_above_high_bit_are_cleared_with_stored_values_kept() -> Result<()> {
    // BitsAllocated 16, BitsStored 12, HighBit 11; the overlay is at bit 12
    // and bits 13-15 carry other stray data.
    let source = [0x1ABC, 0xF001, 0x0FFF, 0x1000];
    let expected_stored = stored_values(&source, PixelSignedness::Unsigned)?;
    // Big-endian OW is byte-swapped on read and write; mask the same cells.
    for syntax in ["1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"] {
        let mut input = image(12, PixelSignedness::Unsigned, source);
        put_embedded_overlay(&mut input, 12);
        input.update_meta(|meta| meta.transfer_syntax = syntax.to_owned());
        let input = reparse(&input)?;
        assert_eq!(cells(&input)?, source, "{syntax} fixture");

        for profile in PROFILES {
            let (anonymized, _) = anonymize_object(input.clone(), &options(profile.clone()))?;
            let output = reparse(&anonymized)?;
            let masked = cells(&output)?;
            assert_eq!(
                masked,
                [0x0ABC, 0x0001, 0x0FFF, 0x0000],
                "{syntax} {profile:?}"
            );
            assert!(masked.iter().all(|cell| cell & 0xF000 == 0));
            assert_eq!(
                stored_values(&masked, PixelSignedness::Unsigned)?,
                expected_stored
            );
            assert!(output.get(DicomTag::new(0x6000, 0x0102)).is_none());
        }
    }
    Ok(())
}

#[test]
fn signed_samples_keep_their_sign_extension_when_overlay_bits_are_cleared() -> Result<()> {
    // -5 sign-extended; -5 and +5 with overlay bit 12 set; -2048 with the
    // bits above High Bit left at zero instead of the sign.
    let source = [0xFFFB, 0x1FFB, 0x1005, 0x0800];
    let mut input = image(12, PixelSignedness::Signed, source);
    put_embedded_overlay(&mut input, 12);
    let (anonymized, _) = anonymize_object(input, &AnonymizeOptions::default())?;
    let masked = cells(&anonymized)?;
    assert_eq!(masked, [0xFFFB, 0xFFFB, 0x0005, 0xF800]);
    assert_eq!(
        stored_values(&masked, PixelSignedness::Signed)?,
        [-5, -5, 5, -2048]
    );
    // A reader that takes the whole 16-bit cell as signed reads the same.
    let whole: Vec<i16> = masked.iter().map(|&cell| cell as i16).collect();
    assert_eq!(whole, [-5, -5, 5, -2048]);
    Ok(())
}

#[test]
fn encapsulated_pixel_data_with_embedded_overlay_bits_is_refused() -> Result<()> {
    let encapsulate = |object: &mut DicomFile| {
        object.update_meta(|meta| meta.transfer_syntax = "1.2.840.10008.1.2.5".to_owned());
        object.put(ritk_dicom::dataset::DataElement::new(
            PIXEL_DATA,
            VR::OB,
            PixelFragments::from_fragments([vec![1, 2]]),
        ));
    };
    for profile in PROFILES {
        let mut embedded = image(12, PixelSignedness::Unsigned, [0; 4]);
        put_embedded_overlay(&mut embedded, 12);
        encapsulate(&mut embedded);
        let failure = anonymize_object(embedded, &options(profile.clone()))
            .expect_err("overlay bits inside encapsulated Pixel Data cannot be masked");
        assert_eq!(
            failure.downcast_ref::<PixelCleaningError>(),
            Some(&PixelCleaningError::EncapsulatedOverlayBits {
                group: 0x6000,
                bit_position: 12,
            }),
            "{profile:?}"
        );

        // A separate 1-bit plane is not in Pixel Data: export proceeds and
        // the encapsulated frames are kept.
        let mut separate = image(12, PixelSignedness::Unsigned, [0; 4]);
        put_overlay_plane(&mut separate, 0x6000);
        encapsulate(&mut separate);
        let source_pixels = separate.get(PIXEL_DATA).cloned();
        let (output, _) = anonymize_object(separate, &options(profile))?;
        assert_eq!(output.get(PIXEL_DATA).cloned(), source_pixels);
        assert!(output.get(DicomTag::new(0x6000, 0x3000)).is_none());
    }
    Ok(())
}
