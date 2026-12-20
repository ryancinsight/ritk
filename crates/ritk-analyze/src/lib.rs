//! Analyze 7.5 reader and writer for 3-D medical images.
//!
//! # Format
//!
//! Analyze 7.5 (Mayo Clinic, 1989) stores a 3-D volume as two files:
//!
//! * `<name>.hdr` — 348-byte binary header (little-endian).
//! * `<name>.img` — raw voxel values (little-endian).
//!
//! # Axis Convention
//!
//! Analyze stores voxels with X varying fastest (column-major for [X, Y, Z]).
//! RITK stores tensors with shape `[nz, ny, nx]` (Z-major ZYX).
//! Both produce the same flat byte sequence, so no in-memory permutation
//! is required.
//!
//! # SPM `.mat` sidecar
//!
//! The header stores the origin only as whole voxels and has no direction, so
//! both writers also emit `<name>.mat`, the exact voxel-to-world affine in the
//! layout SPM99/SPM2 and nibabel use, and both readers prefer it to the header
//! when it exists. See the `spm_mat` module for the variables.
//!
//! # World frame
//!
//! Both the header and the sidecar are read in SPM's default frame, the one
//! nibabel, FSL and ITK use, converted from RAS to RITK's LPS with
//! `diag(-1, -1, 1)` as ritk-nifti does: file X advances `+x`, file Y `-y`
//! and file Z `+z` ([`analyze_direction`]).

//! # Stored samples
//!
//! [`reader`] and [`writer`] carry a volume as `f32` and apply the header's
//! intensity scale. [`stored_series`] is the exact counterpart: it keeps each
//! voxel in its declared representation and carries the scale as an
//! intensity-calibration value.

pub(crate) mod codec;
pub(crate) mod frame;
pub(crate) mod header;
pub mod reader;
pub(crate) mod spm_mat;
pub mod stored_series;
pub mod writer;

pub use frame::analyze_direction;
pub use reader::{read_analyze, AnalyzeReader};
pub use stored_series::{
    read_analyze_stored, write_analyze_stored, AnalyzeStoredReadError, AnalyzeStoredSeries,
    AnalyzeStoredSeriesError, AnalyzeStoredSeriesRejection, ANALYZE_STORED_SOURCE,
};
pub use writer::{write_analyze, AnalyzeWriter};

// Re-export datatype codes for documentation and test helpers.
pub use reader::{DT_DOUBLE, DT_FLOAT, DT_SIGNED_INT, DT_SIGNED_SHORT, DT_UNSIGNED_CHAR};

#[cfg(test)]
mod tests;
