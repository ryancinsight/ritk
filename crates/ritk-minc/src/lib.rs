//! MINC2 (.mnc / .mnc2) reader and writer for 3-D medical images.
//!
//! # Format
//!
//! MINC2 is the HDF5-based successor to the NetCDF-based MINC1 format,
//! developed at the Montreal Neurological Institute (MNI). It is the
//! standard format for the MNI152 template and ANTs atlas workflows.
//!
//! # Typical HDF5 Layout
//!
//! ```text
//! / (root)
//!   └── minc-2.0/ (group)
//!       ├── dimensions/ (group)
//!       │   ├── xspace (dimension object)
//!       │   │   Attributes: start, step, length, direction_cosines, units
//!       │   ├── yspace (same attributes)
//!       │   └── zspace (same attributes)
//!       ├── info/ (group; optional scan and subject metadata)
//!       └── image/ (group)
//!           └── 0/ (group)
//!               ├── image (N-D dataset: volume data)
//!               │   Attributes: dimorder, valid_range, signtype, complete
//!               ├── image-max (optional scaling dataset)
//!               └── image-min (optional scaling dataset)
//! ```
//!
//! # Spatial Metadata
//!
//! Each spatial dimension group (`xspace`, `yspace`, `zspace`) carries:
//!
//! | Attribute           | Type      | Semantics                              |
//! |---------------------|-----------|----------------------------------------|
//! | `start`             | `f64`     | Physical origin coordinate (mm)        |
//! | `step`              | `f64`     | Voxel spacing (mm)                     |
//! | `length`            | `i32`     | Number of voxels along this axis       |
//! | `direction_cosines` | `[f64;3]` | Column of the 3×3 direction matrix     |
//!
//! The `dimorder` attribute on `/minc-2.0/image/0/image` (e.g.,
//! `"zspace,yspace,xspace"`) defines how dataset array dimensions map
//! to spatial axes.
//!
//! # Origin / Spacing / Direction Derivation
//!
//! Given dimension metadata for axes ordered by `dimorder`:
//!
//! ```text
//! flip      = diag(-1, -1, 1)                       (MINC world RAS -> RITK LPS)
//! spacing   = [|step_dim0|, |step_dim1|, |step_dim2|]
//! origin    = flip * sum_a(start_a * dir_cosines_a)
//! direction = flip * [sign(step_dim0)*dir_cosines_dim0 | ... | sign(step_dim2)*dir_cosines_dim2]
//! ```
//!
//! MINC's `start` is a coordinate along its axis's own direction cosine, so the
//! world origin is the cosine-weighted sum. The writer stores the inverse,
//! `start_a = dir_cosines_a . (flip * origin)` and `dir_cosines_a = flip *
//! direction[:, a]`, so the files agree with `mincinfo`, nibabel and ITK.
//!
//! The RITK tensor shape `[nz, ny, nx]` is derived from the dimorder
//! mapping: the first dimorder entry maps to tensor axis 0, etc.
//!
//! # Data Type Handling
//!
//! The reader converts contiguous and chunked (optionally deflate-compressed)
//! MINC2 voxel data types (u8, i8, u16, i16,
//! u32, i32, f32, f64) to `f32` for the RITK tensor. Integer images are mapped
//! from their `valid_range` to scalar or per-slice `image-min` / `image-max`
//! real ranges. Values outside `valid_range` are rejected because the public
//! image contract has no missing-value mask. Floating-point datasets bypass
//! real-value scaling. The writer emits one contiguous little-endian `f32`
//! volume.
//!
//! This follows the MINC
//! [pixel-conversion contract](https://www.bic.mni.mcgill.ca/software/minc/prog_guide/node19.html)
//! and [standard image variables](https://www.bic.mni.mcgill.ca/software/minc/minc1_format/node5.html).

pub mod attrs;
pub mod convert;
mod dimension;
pub(crate) mod hdf5_binary;
pub mod reader;
mod scaling;
pub mod spatial;
pub mod writer;

pub use dimension::{MincDimension, DIMENSIONS_PATH, IMAGE_PATH, SPATIAL_DIM_NAMES};
pub use reader::{read_minc, MincReader};
#[cfg(any(unix, windows))]
pub use writer::write_minc_synced;
pub use writer::{write_minc, MincWriter};
