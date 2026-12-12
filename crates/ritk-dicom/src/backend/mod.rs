//! DICOM backend abstraction.
//!
//! Parsing and frame decode are generic so call sites monomorphize backend
//! dispatch. Concrete libraries remain replaceable implementation details.

mod dataset;
pub use dataset::NativeBackend;
use parse_budget::BoundedDicomParseBackend;
pub mod native;
pub mod parse_budget;

use anyhow::Result;
use std::path::Path;

use crate::pixel::{PixelLayout, StoredPaddingRange};
use crate::syntax::TransferSyntaxKind;
use ritk_codecs::pixel_layout::StoredPaddingMask;

#[derive(Debug, Clone)]
pub struct DecodeFrameRequest {
    pub frame_index: u32,
    pub transfer_syntax: TransferSyntaxKind,
    pub layout: PixelLayout,
    /// Stored SS/US padding range classified before modality rescale.
    /// `None` leaves every sample unmarked.
    pub stored_padding: Option<StoredPaddingRange>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedFrame {
    pub pixels: Vec<f32>,
    /// One bit per decoded sample. Empty storage means no sample is padding.
    pub padding: StoredPaddingMask,
}

pub trait DicomParseBackend {
    type Object;
    fn parse_file(path: &Path) -> Result<Self::Object>;
    fn parse_bytes(data: &[u8]) -> Result<Self::Object>;
}

pub trait DicomWriteBackend {
    type Object;
    fn write_file(path: &Path, object: &Self::Object) -> Result<()>;
    fn write_bytes(object: &Self::Object) -> Result<Vec<u8>>;
}

pub trait PixelDecodeBackend<O> {
    fn decode_frame(object: &O, request: DecodeFrameRequest) -> Result<DecodedFrame>;
}

pub trait DicomBackend:
    DicomParseBackend + PixelDecodeBackend<<Self as DicomParseBackend>::Object>
{
}

impl<T> DicomBackend for T where
    T: DicomParseBackend + PixelDecodeBackend<<T as DicomParseBackend>::Object>
{
}

pub fn parse_file_with<B, P>(path: P) -> Result<<B as DicomParseBackend>::Object>
where
    B: DicomParseBackend,
    P: AsRef<Path>,
{
    B::parse_file(path.as_ref())
}

pub fn parse_bytes_with<B>(data: &[u8]) -> Result<<B as DicomParseBackend>::Object>
where
    B: DicomParseBackend,
{
    B::parse_bytes(data)
}

pub fn write_file_with<B, P>(path: P, object: &<B as DicomWriteBackend>::Object) -> Result<()>
where
    B: DicomWriteBackend,
    P: AsRef<Path>,
{
    B::write_file(path.as_ref(), object)
}

pub fn write_bytes_with<B>(object: &<B as DicomWriteBackend>::Object) -> Result<Vec<u8>>
where
    B: DicomWriteBackend,
{
    B::write_bytes(object)
}

pub fn decode_frame_with<B>(
    object: &<B as DicomParseBackend>::Object,
    request: DecodeFrameRequest,
) -> Result<DecodedFrame>
where
    B: DicomBackend,
{
    <B as PixelDecodeBackend<<B as DicomParseBackend>::Object>>::decode_frame(object, request)
}

pub trait EncapsulatedFrameSource {
    /// HighBit from the enclosing dataset, when the source has a DICOM header.
    fn high_bit(&self) -> Result<Option<u16>> {
        Ok(None)
    }

    fn encapsulated_frame(&self, frame_index: u32) -> Result<std::borrow::Cow<'_, [u8]>>;
}

pub use native::NativeCodecBackend;
