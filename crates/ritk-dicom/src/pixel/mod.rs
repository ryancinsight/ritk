//! Pixel layout and native sample decoding.
//!
//! Re-exports from `ritk-codecs` — the single source of truth for codec
//! domain primitives. All internal `ritk-dicom` modules continue to use
//! `crate::pixel::PixelLayout` without modification.
mod air;
mod native;
mod padding;
mod voi_lut;
pub use air::{ct_air, modality_air};
pub use native::{declared_high_bit, NativeScalarPixels, ScalarEncoding, StoredScalar};
pub use padding::StoredPaddingRange;
pub use voi_lut::{VoiLut, VoiLutData, VoiLutError, LUT_DATA_TAG, LUT_DESCRIPTOR_TAG};

pub use ritk_codecs::pixel_layout::{
    decode_native_pixel_bytes_checked, decode_stored_pixel_frame, PixelLayout, PixelSignedness,
    StoredPixelError,
};
