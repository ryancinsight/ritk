//! RITK dataset and frame operations at the provider boundary.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{bail, Context, Result};
use bytes::Bytes;

use super::{
    BoundedDicomParseBackend, DecodeFrameRequest, DecodedFrame, DicomParseBackend,
    DicomWriteBackend, EncapsulatedFrameSource, NativeCodecBackend, PixelDecodeBackend,
};
use crate::dataset::{DicomFile, Value};
use crate::{tags, DicomTag, ParseBudget, PixelLayout, TransferSyntaxKind};

#[derive(Debug, Clone, Copy, Default)]
pub struct NativeBackend;

const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x0010);
const FRAMES: DicomTag = DicomTag::new(0x0028, 0x0008);
const EXTENDED_OFFSETS: DicomTag = DicomTag::new(0x7fe0, 0x0001);
const EXTENDED_LENGTHS: DicomTag = DicomTag::new(0x7fe0, 0x0002);

impl DicomParseBackend for NativeBackend {
    type Object = DicomFile;

    fn parse_file(path: &Path) -> Result<Self::Object> {
        DicomFile::open(path)
    }

    fn parse_bytes(data: &[u8]) -> Result<Self::Object> {
        Self::parse_bytes_with_budget(data, &ParseBudget::DEFAULT)
    }
}

impl BoundedDicomParseBackend for NativeBackend {
    fn parse_file_with_budget(path: &Path, budget: &ParseBudget) -> Result<Self::Object> {
        DicomFile::open_with_budget(path, budget)
    }

    fn parse_bytes_with_budget(data: &[u8], budget: &ParseBudget) -> Result<Self::Object> {
        super::parse_budget::check_input_bytes(data, budget)?;
        DicomFile::parse(Bytes::copy_from_slice(data), budget)
    }
}

impl DicomWriteBackend for NativeBackend {
    type Object = DicomFile;

    fn write_file(path: &Path, object: &Self::Object) -> Result<()> {
        object.write_to_file(path)
    }

    fn write_bytes(object: &Self::Object) -> Result<Vec<u8>> {
        let mut buffer = Vec::new();
        object.write_all(&mut buffer)?;
        Ok(buffer)
    }
}

impl EncapsulatedFrameSource for DicomFile {
    fn high_bit(&self) -> Result<Option<u16>> {
        crate::pixel::declared_high_bit(self)
    }

    fn encapsulated_frame(&self, frame_index: u32) -> Result<Cow<'_, [u8]>> {
        let Value::PixelSequence(pixel) = self.element(PIXELS)?.value() else {
            bail!("DICOM Pixel Data is not encapsulated");
        };
        let frames = self
            .get(FRAMES)
            .map_or(Ok(1), |field| field.to_num::<usize>())?;
        let syntax = TransferSyntaxKind::from_uid(self.meta().transfer_syntax());
        if syntax.has_native_frame_layout() || syntax.htj2k_profile().is_some() {
            anyhow::ensure!(
                frames == pixel.fragments().len(),
                "transfer syntax {} requires one fragment per frame",
                syntax.uid()
            );
        }
        let extended = |tag| -> Result<Option<Vec<u64>>> {
            let Some(element) = self.get(tag) else {
                return Ok(None);
            };
            let bytes = element.value().to_bytes()?;
            if !bytes.len().is_multiple_of(8) {
                bail!("DICOM extended offset table {tag} has a partial entry");
            }
            Ok(Some(
                bytes
                    .chunks_exact(8)
                    .map(|word| {
                        consus_core::read_integer(word, consus_core::ByteOrder::LittleEndian)
                            .expect("eight-byte extended offset table entry")
                    })
                    .collect(),
            ))
        };
        let offsets = extended(EXTENDED_OFFSETS)?;
        let lengths = extended(EXTENDED_LENGTHS)?;
        let extension = match (offsets.as_deref(), lengths.as_deref()) {
            (Some(offsets), Some(lengths)) => Some((offsets, lengths)),
            (None, None) => None,
            _ => bail!("DICOM Extended Offset Table and its Lengths must occur together"),
        };
        pixel.frame(usize::try_from(frame_index)?, frames, extension)
    }
}

impl PixelDecodeBackend<DicomFile> for NativeBackend {
    fn decode_frame(object: &DicomFile, request: DecodeFrameRequest) -> Result<DecodedFrame> {
        let found = TransferSyntaxKind::from_uid(object.meta().transfer_syntax());
        if found != request.transfer_syntax {
            bail!(
                "DICOM requested transfer syntax {} differs from the file syntax {}",
                request.transfer_syntax.uid(),
                found.uid()
            );
        }
        let layout = request.layout;
        let encoding = crate::ScalarEncoding::from_dataset(object)?;
        object.validate_pixel_description(layout)?;
        let frame_count = object
            .get(FRAMES)
            .map_or(Ok(1), |field| field.to_num::<usize>())?;
        let index = usize::try_from(request.frame_index)?;
        anyhow::ensure!(
            index < frame_count,
            "DICOM frame {index} exceeds NumberOfFrames"
        );
        if found.is_encapsulated() {
            anyhow::ensure!(
                encoding == crate::ScalarEncoding::Integer,
                "encapsulated floating Pixel Data is invalid in a standard transfer syntax"
            );
            return NativeCodecBackend::decode_frame(object, request);
        }
        if encoding != crate::ScalarEncoding::Integer
            || layout.bits_allocated == 1
            || layout.bits_allocated > 32
        {
            let values = crate::NativeScalarPixels::from_object(
                object,
                encoding,
                layout.bits_allocated,
                layout.bits_stored,
                layout.pixel_representation,
            )?;
            let pixels = values.decode(index, frame_count, layout)?;
            return Ok(DecodedFrame {
                padding: ritk_codecs::pixel_layout::StoredPaddingMask::new(pixels.len()),
                pixels,
            });
        }
        if matches!(found, TransferSyntaxKind::Unknown(_)) {
            bail!("unsupported DICOM pixel transfer syntax {}", found.uid());
        }
        let bytes = object.element(PIXELS)?.value().to_bytes()?;
        let frame_bytes = request.layout.bytes_per_frame()?;
        let start = index
            .checked_mul(frame_bytes)
            .context("native DICOM frame offset overflow")?;
        let end = start
            .checked_add(frame_bytes)
            .context("native DICOM frame end overflow")?;
        let frame = bytes.get(start..end).with_context(|| format!(
            "frame {index} out of range for native Pixel Data byte length {} and frame byte length {frame_bytes}",
            bytes.len()
        ))?;
        let (pixels, padding) = ritk_codecs::pixel_layout::decode_native_pixel_bytes_with_padding(
            frame,
            layout,
            object.high_bit()?,
            request.stored_padding.map(|range| range.as_stored_i64()),
        )?;
        Ok(DecodedFrame { pixels, padding })
    }
}

impl DicomFile {
    /// Check the requested cell width, stored precision and signedness against this instance.
    /// Each decoder resolves HighBit when it interprets the payload.
    pub fn validate_pixel_description(&self, layout: PixelLayout) -> Result<()> {
        anyhow::ensure!(
            layout.bits_stored > 0
                && layout.bits_stored <= layout.bits_allocated
                && (layout.bits_allocated == 1 || layout.bits_allocated.is_multiple_of(8)),
            "invalid native DICOM bit allocation"
        );
        for (tag, name, declared) in [
            (tags::BITS_ALLOCATED, "BitsAllocated", layout.bits_allocated),
            (tags::BITS_STORED, "BitsStored", layout.bits_stored),
        ] {
            if let Some(element) = self.get(tag) {
                let stored = element.to_num::<u16>()?;
                if stored != declared {
                    bail!("DICOM {name}={stored} does not match frame layout {name}={declared}");
                }
            }
        }
        if let Some(element) = self.get(tags::PIXEL_REPRESENTATION) {
            let declared = crate::PixelSignedness::try_from(element.to_num::<u16>()?)?;
            anyhow::ensure!(
                declared == layout.pixel_representation,
                "DICOM PixelRepresentation disagrees with frame layout"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
