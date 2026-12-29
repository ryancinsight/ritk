//! Top-level DICOM Pixel Data: unused-bit masking on every export and
//! destructive clearing on request.

use ritk_codecs::pixel_layout::{PixelSignedness, StoredBitField};
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, Value, VR};
use ritk_dicom::TransferSyntaxKind;

use crate::format::overlay::embedded_overlays;

/// Pixel Data (7FE0,0010).
pub(super) const PIXEL_DATA: DicomTag = DicomTag::new(0x7FE0, 0x0010);
const FLOAT_PIXEL_DATA: DicomTag = DicomTag::new(0x7FE0, 0x0008);
const DOUBLE_FLOAT_PIXEL_DATA: DicomTag = DicomTag::new(0x7FE0, 0x0009);
const BITS_ALLOCATED: DicomTag = DicomTag::new(0x0028, 0x0100);
const BITS_STORED: DicomTag = DicomTag::new(0x0028, 0x0101);
const PIXEL_REPRESENTATION: DicomTag = DicomTag::new(0x0028, 0x0103);

/// Present Pixel Data could not be cleared or masked as required.
///
/// This is a distinct typed cause in the existing [`anyhow::Error`] channel.
/// It does not add variants to the existing exhaustive header error enum.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PixelCleaningError {
    /// An overlay group places its bits inside encapsulated Pixel Data, where
    /// they cannot be masked without decoding and re-encoding every frame.
    #[error(
        "overlay group {group:#06x} stores bit {bit_position} inside encapsulated \
         Pixel Data (7FE0,0010), which cannot be masked"
    )]
    EncapsulatedOverlayBits {
        /// Even overlay group, 0x6000 through 0x601E.
        group: u16,
        /// Overlay Bit Position (60xx,0102).
        bit_position: u16,
    },
    /// Bits Allocated, Bits Stored or High Bit of native Pixel Data are
    /// missing or inconsistent, so its unused bits cannot be located.
    #[error("cannot locate the stored bits of native Pixel Data (7FE0,0010) to mask unused bits")]
    UnmaskableLayout,
    /// Encapsulated frames cannot be replaced with a flat native byte buffer.
    #[error("cannot clear encapsulated Pixel Data (7FE0,0010)")]
    Encapsulated,
    /// Pixel Data was represented as an ordinary sequence, not native bytes.
    #[error("cannot clear sequence-valued Pixel Data (7FE0,0010)")]
    Sequence,
    /// An existing element has no readable bytes to clear.
    #[error("cannot clear empty Pixel Data (7FE0,0010)")]
    Empty,
    /// Clearing floating-point image samples is not supported.
    #[error("cannot clear floating-point Pixel Data {tag}")]
    FloatingPoint {
        /// Float Pixel Data or Double Float Pixel Data that would be retained.
        tag: DicomTag,
    },
}

/// Rewrite native top-level Pixel Data so only the stored field carries data.
///
/// Retired objects can keep an overlay inside each Pixel Data cell, in a bit
/// outside Bits Stored and High Bit (PS3.5 8.1.2 and the retired PS3.3
/// C.9.2.1.1 usage). Removing the 60xx groups does not remove those bits, and
/// decoders that honour High Bit never show them. Every bit outside the
/// [`StoredBitField`] is rewritten: zero below the field, and above it zero
/// for unsigned samples or the sign bit for signed ones. Stored values are
/// unchanged, and the buffer is only replaced when some cell changes.
///
/// Encapsulated Pixel Data cannot be masked, so it is refused when an overlay
/// group says its bits live there.
pub(super) fn mask_unused_pixel_bits(obj: &mut DicomFile) -> Result<(), PixelCleaningError> {
    let Some(pixel) = obj.get(PIXEL_DATA) else {
        return Ok(());
    };
    let vr = pixel.vr();
    let embedded = embedded_overlays(obj);
    let value = match pixel.value() {
        Value::PixelSequence(_) => {
            return match embedded.first() {
                Some(overlay) => Err(PixelCleaningError::EncapsulatedOverlayBits {
                    group: overlay.group,
                    bit_position: overlay.bit_position,
                }),
                None => Ok(()),
            };
        }
        // A sequence's items are data sets, which the profile walk visits.
        Value::Sequence(_) => return Ok(()),
        Value::Primitive(value) => value,
    };
    let bytes = value.to_bytes();
    if bytes.is_empty() {
        return Ok(());
    }
    let Some((field, signedness, width)) = stored_cell(obj, !embedded.is_empty())? else {
        return Ok(());
    };
    // Big-endian OW is held little-endian in memory; OB words are not.
    let big_endian = TransferSyntaxKind::from_uid(obj.meta().transfer_syntax()).is_big_endian();
    if big_endian && width > 1 && vr != VR::OW {
        return Err(PixelCleaningError::UnmaskableLayout);
    }
    let canonical = |cell: &[u8]| {
        let mut word = [0_u8; 8];
        word[..cell.len()].copy_from_slice(cell);
        field
            .canonical(i64::from_le_bytes(word), signedness)
            .to_le_bytes()
    };
    if bytes
        .chunks_exact(width)
        .all(|cell| canonical(cell)[..width] == *cell)
    {
        return Ok(());
    }
    let mut masked = bytes.into_owned();
    for cell in masked.chunks_exact_mut(width) {
        let rewritten = canonical(cell);
        cell.copy_from_slice(&rewritten[..width]);
    }
    obj.put_value(PIXEL_DATA, vr, masked);
    Ok(())
}

/// Stored field, signedness and cell width in bytes, or `None` when every
/// allocated bit is stored and nothing can hide in the cell.
///
/// Without Bits Allocated and Bits Stored no decoder can place a sample
/// (PS3.3 C.7.6.3 makes both Type 1), so there is nothing to locate; that is
/// refused only when an overlay group says bits are embedded.
fn stored_cell(
    dataset: &Dataset,
    embedded: bool,
) -> Result<Option<(StoredBitField, PixelSignedness, usize)>, PixelCleaningError> {
    let number = |tag| dataset.get(tag).map(|element| element.to_num::<u16>().ok());
    let (allocated, stored) = match (number(BITS_ALLOCATED), number(BITS_STORED)) {
        (Some(Some(allocated)), Some(Some(stored))) => (allocated, stored),
        (Some(None), _) | (_, Some(None)) => return Err(PixelCleaningError::UnmaskableLayout),
        _ if embedded => return Err(PixelCleaningError::UnmaskableLayout),
        _ => return Ok(None),
    };
    let high_bit = ritk_dicom::pixel::declared_high_bit(dataset)
        .map_err(|_| PixelCleaningError::UnmaskableLayout)?;
    let field = StoredBitField::new(allocated, stored, high_bit)
        .map_err(|_| PixelCleaningError::UnmaskableLayout)?;
    if field.low() == 0 && field.width() == allocated {
        return Ok(None);
    }
    if !allocated.is_multiple_of(8) || allocated > 32 {
        return Err(PixelCleaningError::UnmaskableLayout);
    }
    let signedness = match number(PIXEL_REPRESENTATION) {
        None => PixelSignedness::Unsigned,
        Some(value) => value
            .and_then(|value| PixelSignedness::try_from(value).ok())
            .ok_or(PixelCleaningError::UnmaskableLayout)?,
    };
    Ok(Some((field, signedness, usize::from(allocated / 8))))
}

pub(super) fn clear_top_level_pixel_data(dataset: &mut Dataset) -> Result<(), PixelCleaningError> {
    // Alternate image payloads are not a pixel-free data set. Check before
    // clearing ordinary Pixel Data in case malformed input contains both.
    for tag in [FLOAT_PIXEL_DATA, DOUBLE_FLOAT_PIXEL_DATA] {
        if dataset.get(tag).is_some() {
            return Err(PixelCleaningError::FloatingPoint { tag });
        }
    }
    let Some(pixel) = dataset.get(PIXEL_DATA) else {
        return Ok(());
    };
    let len = match pixel.value() {
        Value::PixelSequence(_) => return Err(PixelCleaningError::Encapsulated),
        Value::Sequence(_) => return Err(PixelCleaningError::Sequence),
        Value::Primitive(value) => value.to_bytes().len(),
    };
    if len == 0 {
        return Err(PixelCleaningError::Empty);
    }

    let vr = pixel.vr();
    dataset.put_value(PIXEL_DATA, vr, vec![0_u8; len]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        clear_top_level_pixel_data, PixelCleaningError, DOUBLE_FLOAT_PIXEL_DATA, FLOAT_PIXEL_DATA,
        PIXEL_DATA,
    };
    use crate::format::dicom::anonymize::tests_verify::build_object;
    use crate::format::dicom::anonymize::{anonymize_object, AnonymizeOptions, CleaningPolicy};
    use ritk_dicom::dataset::{DataElement, Dataset, PixelFragments, PrimitiveValue, Sequence, VR};

    #[test]
    fn typed_error_reaches_the_existing_object_error_channel() {
        let mut input = build_object("2.25.1", "2.25.2", "2.25.3");
        input.update_meta(|meta| meta.transfer_syntax = "1.2.840.10008.1.2.5".to_owned());
        input.put(DataElement::new(
            PIXEL_DATA,
            VR::OB,
            PixelFragments::from_fragments([vec![1, 2]]),
        ));

        let (preserved, _) = anonymize_object(input.clone(), &AnonymizeOptions::default())
            .expect("default header export preserves Pixel Data");
        assert_eq!(preserved.get(PIXEL_DATA), input.get(PIXEL_DATA));

        let options = AnonymizeOptions {
            clean_pixel_data: CleaningPolicy::Clean,
            ..AnonymizeOptions::default()
        };
        let failure = anonymize_object(input, &options)
            .expect_err("encapsulated Pixel Data cannot be cleared");
        assert_eq!(
            failure.downcast_ref::<PixelCleaningError>(),
            Some(&PixelCleaningError::Encapsulated),
        );
    }

    #[test]
    fn distinguishes_an_absent_element_from_empty_and_sequence_values() {
        let mut input = Dataset::new();
        assert!(clear_top_level_pixel_data(&mut input).is_ok());
        assert!(input.get(PIXEL_DATA).is_none());

        input.put_value(PIXEL_DATA, VR::OB, PrimitiveValue::Empty);
        assert_eq!(
            clear_top_level_pixel_data(&mut input),
            Err(PixelCleaningError::Empty)
        );

        input.put(DataElement::new(
            PIXEL_DATA,
            VR::SQ,
            Sequence::from(vec![Dataset::new()]),
        ));
        assert_eq!(
            clear_top_level_pixel_data(&mut input),
            Err(PixelCleaningError::Sequence)
        );
    }

    #[test]
    fn rejects_alternate_pixel_payload_before_clearing_any_samples() {
        for (tag, vr) in [
            (FLOAT_PIXEL_DATA, VR::OF),
            (DOUBLE_FLOAT_PIXEL_DATA, VR::OD),
        ] {
            let mut input = Dataset::new();
            input.put_value(tag, vr, vec![1_u8; 8]);
            assert_eq!(
                clear_top_level_pixel_data(&mut input),
                Err(PixelCleaningError::FloatingPoint { tag }),
            );

            input.put_value(PIXEL_DATA, VR::OB, vec![19_u8, 23]);
            let original = input.clone();
            assert_eq!(
                clear_top_level_pixel_data(&mut input),
                Err(PixelCleaningError::FloatingPoint { tag }),
            );
            assert_eq!(input, original);
        }
    }
}
