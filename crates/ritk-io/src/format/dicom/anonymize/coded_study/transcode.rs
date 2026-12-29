//! Exact decoded-sample conversion of a validated classic monochrome image.
//! PS3.5 A.2 requires OW for 16-bit native Pixel Data. Encapsulation offsets
//! describe fragments, so they cannot accompany native words (PS3.3 C.7.6.3).
use super::super::pixel::PIXEL_DATA as PIXELS;
use super::{CodedExportError as Error, DicomFile, Tag};
use crate::format::dicom::classic::{convertible, review_encoding};
use ritk_codecs::jpeg_2000::grayscale_component_format;
use ritk_codecs::pixel_layout::StoredBitField;
use ritk_dicom::{
    dataset::{Value, VR},
    DecodeFrameRequest, EncapsulatedFrameSource, NativeBackend, ParseBudget, PixelDecodeBackend,
    PixelLayout, TransferSyntaxKind as Syntax,
};

/// Source layout and loss history have already been checked. Decode compressed
/// passthrough images once as well, so invalid streams never reach a receiver.
pub(super) fn prepare(
    obj: &mut DicomFile,
    request: DecodeFrameRequest,
    restricted: bool,
) -> Result<bool, Error> {
    let syntax = &request.transfer_syntax;
    let converting = convertible(syntax) || restricted && *syntax != Syntax::ExplicitVrLittleEndian;
    if restricted {
        let irreversible = if review_encoding(syntax) {
            let data = obj.encapsulated_frame(0).map_err(|_| Error::Syntax)?;
            super::review::irreversible(syntax, &data, request.layout)?
        } else {
            false
        };
        super::review::record(obj, irreversible)?;
    }
    if !converting && !syntax.is_encapsulated() {
        return Ok(false);
    }
    if matches!(
        syntax,
        Syntax::JpegXlLossless | Syntax::JpegXl | Syntax::JpegXlJpegRecompression
    ) && !matches!(
        obj.get(PIXELS).map(|e| e.value()),
        Some(Value::PixelSequence(sequence)) if sequence.fragments().len() == 1
    ) {
        return Err(Error::Syntax);
    }
    if syntax.is_jpeg2000_family()
        || matches!(
            syntax,
            Syntax::JpegLosslessNonHierarchical
                | Syntax::JpegLosslessFirstOrderPrediction
                | Syntax::JpegXlLossless
        )
    {
        let frame = obj.encapsulated_frame(0).map_err(|_| Error::Syntax)?;
        check_stream(syntax, &frame, request.layout)?;
    }
    let layout = request.layout;
    let decoded = NativeBackend::decode_frame(obj, request).map_err(|_| {
        if converting {
            Error::Syntax
        } else {
            Error::Attribute(PIXELS)
        }
    })?;
    if !converting {
        return Ok(false);
    }

    let bytes = native_words(&decoded.pixels, layout)?;
    obj.put_value(
        PIXELS,
        if layout.bits_allocated == 8 {
            VR::OB
        } else {
            VR::OW
        },
        bytes,
    );
    for element in [0x0001, 0x0002, 0x0003] {
        obj.remove_element(Tag::new(0x7fe0, element));
    }
    obj.update_meta(|meta| meta.transfer_syntax = Syntax::ExplicitVrLittleEndian.uid().into());
    // Decode the new representation through the native reader. The transaction
    // checks these exact words and the layout again on serialized readback.
    let native = NativeBackend::decode_frame(
        obj,
        DecodeFrameRequest {
            frame_index: 0,
            transfer_syntax: Syntax::ExplicitVrLittleEndian,
            layout,
            stored_padding: None,
        },
    )
    .map_err(|_| Error::Verification)?;
    if native.pixels != decoded.pixels {
        return Err(Error::Verification);
    }
    Ok(true)
}

/// Identity rescale and no padding substitution make all legal samples exact
/// binary32 integers (at most 16 significant bits). Check the exact inverse of
/// each narrowing before writing its two's-complement little-endian word.
fn native_words(values: &[f32], layout: PixelLayout) -> Result<Vec<u8>, Error> {
    let length = layout.bytes_per_frame().map_err(|_| Error::Syntax)?;
    let width = layout.bytes_per_sample().map_err(|_| Error::Syntax)?;
    if values.len().checked_mul(width) != Some(length) {
        return Err(Error::Verification);
    }
    let field = StoredBitField::new(layout.bits_allocated, layout.bits_stored, None)
        .map_err(|_| Error::Syntax)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length.next_multiple_of(2))
        .map_err(|_| Error::Verification)?;
    for &value in values {
        let (word, stored) = if layout.pixel_representation.is_signed() {
            let integer = value as i16;
            if f32::from(integer) != value {
                return Err(Error::Syntax);
            }
            (integer.to_le_bytes(), i64::from(integer))
        } else {
            let integer = value as u16;
            if f32::from(integer) != value {
                return Err(Error::Syntax);
            }
            (integer.to_le_bytes(), i64::from(integer))
        };
        let raw = i64::from(u16::from_le_bytes(word));
        if field.canonical(raw, layout.pixel_representation) != stored {
            return Err(Error::Syntax);
        }
        bytes.extend_from_slice(&word[..width]);
    }
    bytes.resize(length.next_multiple_of(2), 0);
    Ok(bytes)
}

fn check_stream(syntax: &Syntax, frame: &[u8], layout: PixelLayout) -> Result<(), Error> {
    let valid = if syntax.is_jpeg2000_family() {
        // Viewer warnings are insufficient when changing the representation:
        // a disagreement would give the same bits two different meanings.
        grayscale_component_format(frame).is_ok_and(|(precision, sign)| {
            precision == u32::from(layout.bits_stored) && sign == layout.pixel_representation
        })
    } else if *syntax == Syntax::JpegXlLossless {
        jpeg_xl(frame, layout, syntax) == Some(false)
    } else {
        jpeg_process(frame, syntax, layout.bits_stored)
    };
    valid.then_some(()).ok_or(Error::Syntax)
}

/// The general JPEG decoder also accepts DCT frames. Require a single
/// matching SOF process, and for lossless a zero point transform. Walk
/// length-delimited markers, never search inside comments or entropy data.
pub(super) fn jpeg_process(frame: &[u8], syntax: &Syntax, bits: u16) -> bool {
    let Some(mut rest) = frame.strip_prefix(&[0xff, 0xd8]) else {
        return false;
    };
    let expected = match syntax {
        Syntax::JpegBaseline if bits == 8 => 0xc0,
        Syntax::JpegExtended if matches!(bits, 8 | 12) => 0xc1,
        Syntax::JpegLosslessNonHierarchical | Syntax::JpegLosslessFirstOrderPrediction => 0xc3,
        _ => return false,
    };
    let mut sof = false;
    while let Some(after) = rest.strip_prefix(&[0xff]) {
        rest = after;
        while let Some(next) = rest.strip_prefix(&[0xff]) {
            rest = next;
        }
        let [marker, hi, lo, ..] = rest else {
            return false;
        };
        let end = 1 + usize::from(u16::from_be_bytes([*hi, *lo]));
        let Some(segment) = rest.get(3..end) else {
            return false;
        };
        match marker {
            m if !sof && *m == expected && segment.get(5) == Some(&1) => {
                if u16::from(segment[0]) != bits {
                    return false;
                }
                sof = true;
            }
            0xda if sof && expected != 0xc3 => return matches!(segment, [1, _, _, 0, 63, 0]),
            0xda if sof => {
                let first_order = *syntax == Syntax::JpegLosslessFirstOrderPrediction;
                return matches!(
                    segment, [1, _, _, predictor, 0, 0]
                    if (1..=7).contains(predictor) && (!first_order || *predictor == 1)
                );
            }
            0xc4 | 0xdb | 0xdd | 0xe0..=0xef | 0xfe => {}
            _ => return false,
        }
        rest = &rest[end..];
    }
    false
}

/// Accept transform coding only for review. A lossless copy requires
/// integer modular grayscale with no rotation, XYB or animation.
pub(super) fn jpeg_xl(bytes: &[u8], layout: PixelLayout, syntax: &Syntax) -> Option<bool> {
    use jxl_oxide::{frame::Encoding, image::BitDepth, AllocTracker, JxlImage};
    let Ok(image) = JxlImage::builder()
        .alloc_tracker(AllocTracker::with_limit(
            ParseBudget::DEFAULT.max_alloc_bytes,
        ))
        .read(bytes)
    else {
        return None;
    };
    let meta = &image.image_header().metadata;
    let valid = meta.animation.is_none()
        && meta.orientation == 1
        && meta.ec_info.is_empty()
        && matches!(
            meta.bit_depth, BitDepth::IntegerSample { bits_per_sample }
            if bits_per_sample == u32::from(layout.bits_stored)
        )
        && image.is_loading_done()
        && image.num_loaded_keyframes() == 1;
    if !valid
        || usize::try_from(image.width()).ok() != Some(layout.cols)
        || usize::try_from(image.height()).ok() != Some(layout.rows)
    {
        return None;
    }
    let header = image.frame_header(0)?;
    let irreversible =
        meta.xyb_encoded || !matches!(header.encoding, Encoding::Modular) || header.do_ycbcr;
    if *syntax == Syntax::JpegXlJpegRecompression {
        return matches!(
            image.jpeg_reconstruction_status(),
            jxl_oxide::JpegReconstructionStatus::Available
        )
        .then_some(true);
    }
    if irreversible {
        return Some(true);
    }
    // The viewer may clamp out-of-range modular codes for display. Check
    // before that step, so clamped values cannot become the reference.
    let Ok(render) = image.render_frame(0) else {
        return None;
    };
    let mut stream = render.stream();
    if stream.channels() != 1 {
        return None;
    }
    let mut remaining = layout.rows * layout.cols;
    let mut chunk = [0.0f32; 4096];
    while remaining != 0 {
        let n = stream.write_to_buffer(&mut chunk);
        if n == 0 || n > remaining || chunk[..n].iter().any(|x| !(0.0..=1.0).contains(x)) {
            return None;
        }
        remaining -= n;
    }
    (stream.write_to_buffer(&mut chunk) == 0).then_some(false)
}
