//! Multi-frame DICOM image reader and writer.
//!
//! # Reader specification
//!
//! A multi-frame DICOM file stores N frames in one file:
//! - (0028,0008) NumberOfFrames: N (absent ⇒ 1)
//! - (0028,0010) Rows, (0028,0011) Columns
//! - (7FE0,0010) PixelData: `N × Rows × Cols × (BitsAllocated/8)` bytes
//!
//! ## Reader invariants
//! - `n_frames >= 1`
//! - Output tensor shape: `[n_frames, rows, cols]`
//! - RescaleSlope (absent ⇒ 1.0) and RescaleIntercept (absent ⇒ 0.0) applied.
//! - 8-bit and 16-bit BitsAllocated are both supported.
//! - ImagePositionPatient (0020,0032) sets the image origin when present.
//! - ImageOrientationPatient (0020,0037) sets the direction matrix when present;
//!   the normal vector is computed as the cross product of the row and column cosines.
//! - Temporal organizations are rejected before a temporal axis can be shown as
//!   spatial anatomy frames.
//! - `load_dicom_multiframe_flat_from_bytes` provides the same bounded decode
//!   for browser and dropped-file hosts without a temporary path.
//!
//! # Writer specification (`write_dicom_multiframe`)
//!
//! Writes a 3-D `Image<f32, B, 3>` with shape `[n_frames, rows, cols]` as a single
//! DICOM Part 10 file. The writer enforces the following constraints:
//!
//! ## Encoding constraints
//! - **SOP Class**: Multi-Frame Grayscale Word Secondary Capture Image Storage
//!   (`1.2.840.10008.5.1.4.1.1.7.3`). The output is not an Enhanced Multi-Frame
//!   CT, MR, or PET object. Viewers that enforce strict modality-to-SOP-class
//!   binding may reject the file.
//! - **Transfer Syntax**: configurable via [`MultiFrameWriterConfig::transfer_syntax`].
//!   Supported output syntaxes are Explicit VR Little Endian (uncompressed),
//!   JPEG-LS Lossless, JPEG 2000 Lossless, and RLE Lossless.
//! - **Pixel depth**: always 16-bit unsigned (BitsAllocated=16, BitsStored=16,
//!   HighBit=15, PixelRepresentation=0).
//!
//! ## Rescale constraints
//! - A **single global linear rescale** maps the entire f32 volume to the u16 range
//!   [0, 65535]: `rescale_slope = (max - min) / 65535; rescale_intercept = min`.
//! - When max == min (flat image), slope = 1.0 and intercept = min_val.
//! - **All frames share one slope/intercept pair.** Per-frame rescaling is not
//!   supported. Images whose frames have widely varying intensity ranges will
//!   lose intra-frame contrast fidelity relative to inter-frame range.
//!
//! ## Spatial metadata
//! - `write_dicom_multiframe` emits no spatial metadata (IPP/IOP/PixelSpacing/
//!   SliceThickness). Use [`write_dicom_multiframe_with_options`] with a
//!   [`MultiFrameSpatialMetadata`] value to include spatial tags.
//!
//! ## Interoperability limits
//! - The file is readable by `load_dicom_multiframe` (round-trip invariant:
//!   |recovered − original| ≤ rescale_slope + 1.0).
//! - DICOM conformance: the file satisfies the Multi-Frame Grayscale Word SC IOD
//!   but does NOT carry a conformance statement or General Series / Frame Of
//!   Reference modules required for Enhanced Multi-Frame objects.

mod bytes;
mod enhanced_pet;
pub use enhanced_pet::BodyWeightSuvVolume;
pub(super) mod geometry;
mod per_frame;
mod pet_dimensions;
pub use pet_dimensions::{EnhancedPetCoordinate, EnhancedPetDimension};
mod reader;
pub(super) mod temporal;
mod types;
mod writer;

pub use bytes::{
    load_dicom_multiframe_flat_from_bytes, load_dicom_multiframe_flat_from_bytes_with_budget,
    load_dicom_multiframe_flat_from_owned_with_budget, read_multiframe_info_from_bytes,
    read_multiframe_info_from_bytes_with_budget, InspectedDicomMember,
};
pub use reader::{
    load_dicom_multiframe, load_dicom_multiframe_flat, load_dicom_multiframe_flat_with_policy,
    load_dicom_multiframe_native, read_multiframe_info, MultiFrameVolume,
};
pub use reader::{
    load_initial_mr_stack, load_initial_mr_stack_with_budget, load_selected_mr_stack,
    load_selected_mr_stack_with_budget, mr_stacks, mr_stacks_with_budget, MrStack,
};
pub use types::{MultiFrameInfo, MultiFrameSpatialMetadata, MultiFrameWriterConfig};
pub use writer::{
    write_dicom_multiframe, write_dicom_multiframe_native,
    write_dicom_multiframe_native_with_config, write_dicom_multiframe_native_with_options,
    write_dicom_multiframe_with_config, write_dicom_multiframe_with_options,
};

#[cfg(test)]
mod tests;

pub use reader::{
    load_enhanced_pet_volumes, load_enhanced_pet_volumes_from_bytes,
    load_enhanced_pet_volumes_from_instances, EnhancedPetSelection, EnhancedPetVolume,
};

#[cfg(any(test, feature = "test-util"))]
pub(super) mod test_fixture;
