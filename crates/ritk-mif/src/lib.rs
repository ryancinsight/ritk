//! MRtrix `.mif` image format I/O for RITK.
//!
//! This crate provides canonical single-source-of-truth implementations for
//! reading and writing the MRtrix3 `.mif` container format — a text header
//! followed by raw binary voxel data.  Both inline (single-file) and
//! detached (`file:` key → `.mif.dat`) layouts are supported.
//!
//! # Key APIs
//!
//! - [`read_mif`]: Read a `.mif` file as a native 3‑D image with spatial metadata
//! - [`write_mif`]: Write an Image to a `.mif` file with full transform encoding
//! - [`read_mif_series`]: Read an acquisition series as one image per volume
//! - [`write_mif_series`]: Write an acquisition series with interleaved frames
//!
//! # Acquisition axis
//!
//! Multi‑frame `.mif` files carry a fourth dimension in the `dim` key whose
//! extent is the frame count (e.g., `dim: 128,128,60,33`).  The payload order
//! is given by `layout`, whose entry for each axis is its stride rank (`+0`
//! fastest) and sign: `+0,+1,+2,+3` stores volumes one after another and
//! `+1,+2,+3,+0` interleaves them voxel by voxel. The reader honours any
//! layout; the writer emits `+0,+1,+2,+3`.  A single‑frame file is an
//! ordinary rank‑3 volume.
//!
//! The single‑volume and series entry points are asymmetric on purpose.  The
//! series reader accepts a rank‑3 file as a one‑volume series, because that
//! is what it is.  [`read_mif`] rejects a multi‑frame file rather than
//! returning volume 0, because a series has no correct single‑volume decoding
//! and quietly dropping the remaining frames would report success over lost
//! acquisition data.
//!
//! # Spatial convention
//!
//! - RITK tensors: `[Z, Y, X]` (depth, row, column)
//! - `.mif` storage: `[X, Y, Z]` with X as fastest‑varying raw axis
//! - The raw payload is already in RITK's flat order, so no permutation is needed
//! - The MRtrix3 `transform` maps image coordinates in mm to scanner RAS
//!   with unit-norm columns; spacing lives in `vox`. RITK converts RAS to its
//!   LPS world frame by negating the first two rows.
//! - `file: . N` measures the inline payload offset from byte 0 of the file.
//!
//! # Gradient scheme
//!
//! The `.mif` header may contain a `DW_scheme` key with the diffusion
//! gradient table. Extraction of this block is owned by
//! [`ritk_diffusion_scheme::read_mrtrix_scheme`]; callers use that crate
//! directly when reading a DWI series.

pub(crate) mod decode;
mod error;
pub mod header;
pub mod reader;
pub mod writer;

pub use error::MifError;
pub use reader::{read_mif, read_mif_series, MifReader};
pub use writer::{write_mif, write_mif_series, MifWriter};

#[cfg(test)]
mod tests;
