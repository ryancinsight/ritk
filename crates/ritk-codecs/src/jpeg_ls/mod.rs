//! Native JPEG-LS (ISO 14495-1) codec for DICOM encapsulated frames (lossless and near-lossless).
//!
//! # Architecture
//! - `bitstream`: bit-level reader and writer with JPEG-LS 0xFF stuffing.
//! - `context`: ISO 14495-1 context model and threshold computation.
//! - `scan`: ISO 14495-1 regular-mode and run-mode scan decoder.
//! - [`encoder`]: ISO 14495-1 encoder, lossless and near-lossless.
//! - `decoder`: header-derived decoder state and scan-to-byte conversion.
//! - `image`: DICOM layout validation and modality-domain conversion.
//! - `parser`: marker parsing for SOI, SOF55, SOS, LSE, DRI, DNL, and EOI.

mod bitstream;
mod context;
mod decoder;
pub mod encoder;
mod image;
mod marker;
mod parser;
mod reconstruction;
mod rgb;
mod sample_limits;
mod scan;

pub(crate) use decoder::{ComponentInfo, InterleaveMode, JpegLsDecoder};
pub use image::{
    decode_jpeg_ls_fragment, decode_jpeg_ls_lossless_fragment, decode_jpeg_ls_with_padding,
};
pub(crate) use marker::{DNL, DRI, EOI, LSE, SOF55, SOI, SOS};

#[cfg(test)]
mod tests;

/// Maximum sample error (NEAR) declared in the first JPEG-LS scan.
/// # Errors
/// Rejects malformed headers. The caller must still decode the complete frame.
pub fn near_parameter(frame: &[u8]) -> anyhow::Result<u32> {
    let mut decoder = JpegLsDecoder::new();
    parser::parse_jpeg_ls_headers(&mut decoder, frame)?;
    Ok(decoder.near)
}
