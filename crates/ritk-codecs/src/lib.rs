//! RITK-native codec implementations.
//!
//! This crate is the single source of truth for all DICOM pixel codec
//! primitives: pixel layout arithmetic, native sample decoding, and all
//! encapsulated transfer syntax decoders.
//!
//! # C/C++ dependency migration status
//! | Codec       | C/C++ dep         | Pure Rust implementation             | Status |
//! |-------------|-------------------|--------------------------------------|--------|
//! | JPEG 2000   | (none)            | ISO 15444-1/15 codecs in [`jpeg_2000`]   | done (multi-level reversible 5/3 and irreversible 9/7) |
//! | JPEG        | (none)            | Shared `consus-raster` provider      | done   |
//! | JPEG-LS     | (none — RITK-native since Sprint 127) |                  | done   |
//! | PackBits    | (none — pure Rust) |                                     | done   |
//! | RLE         | (none — pure Rust) |                                     | done   |
//!
//! `openjpeg-sys` / `openjp2` / `jpeg2k` / `charls` are no longer workspace
//! dependencies — all DICOM codec paths (decode and the JPEG 2000 / JPEG-LS
//! encoders) are pure Rust with no C/C++ FFI.
//!
//! # Container codecs
//!
//! [`mat_file`] reads Level 4 and Level 5 MATLAB MAT-files and writes Level 4,
//! for format sidecars such as SPM's Analyze `.mat` affine.

pub mod analyze_nifti1_layout;
pub mod byte_decode;
pub(crate) mod dimensions;
pub mod jpeg;
pub mod jpeg_2000;
pub mod jpeg_ls;
pub mod mat_file;
pub mod packbits;
pub mod pixel_layout;
mod read_budget;
pub mod rle;
pub mod sample;

pub use byte_decode::{
    decode_bytes_to_f32, parse_f64_vec, parse_floats, parse_metaio_bool, parse_usize_vec,
    require_bytes, ByteOrder,
};
pub use jpeg::{decode_jpeg_fragment, decode_jpeg_fragment_with_padding, encode_jpeg_fragment};
pub use jpeg_2000::encoder::{encode_grayscale_j2k, Jpeg2000Encoding};
pub use jpeg_2000::{decode_jpeg2000_fragment, Jpeg2000DecodeError};
pub use jpeg_ls::encoder::encode_grayscale_jpeg_ls;
pub use jpeg_ls::{decode_jpeg_ls_fragment, decode_jpeg_ls_with_padding};
pub use mat_file::{read_mat, write_mat4, MatArray, MatFileError};
pub use packbits::packbits_decode;
pub use pixel_layout::{
    decode_native_pixel_bytes_checked, decode_stored_pixel_frame, PixelLayout, PixelSignedness,
    StoredPixelError,
};
pub use read_budget::{ImageReadBudget, ImageReadBudgetError, ImageReadResource};
pub use rle::{
    decode_rle_lossless_fragment, decode_rle_lossless_fragment_with_padding,
    encode_rle_lossless_frame,
};
pub use sample::{Sample, SampleBuffer, SampleError, SampleExtractionError, SampleType};
