//! DICOM series reader and metadata API.
//!
//! The reader is split by responsibility:
//! - `scan`: directory discovery, SOP filtering, and series geometry assembly.
//! - `parse`: per-file DICOM metadata extraction and preservation capture.
//! - `pixel`: per-slice scalar pixel decode through the `ritk-dicom` backend.
//! - `loader`: conversion from scanned series metadata to `Image<f32, B, 3>`.
//! - `stored`: exact stored-sample import into a shared `StoredSeries`.
//!
//! # Invariants
//!
//! - The input path must resolve to a directory containing at least one DICOM file.
//! - All returned slices are image-bearing SOP classes after scan filtering.
//! - Scalar volume loading accepts `SamplesPerPixel == 1`; color paths use the
//!   dedicated color loaders.
//! - Pixel transfer syntax handling is centralized in `ritk-dicom`.

mod budget;
pub(super) mod detection;
pub(super) mod dicomdir;
mod dicomdir_bytes;
pub(super) mod geometry;
mod image_sort;
pub(super) mod import;
pub(super) mod loader;
mod parse;
mod pet_calibration;
pub(super) mod pixel;
mod pixel_aspect;
mod preservation;
mod reconstruction;
pub(super) use reconstruction::tilt::{Plane, Rectification};
mod resampling;
mod retained;
pub(super) mod scan;
pub(super) mod spatial_reference;
mod standalone;
pub use standalone::StandaloneCt;
pub(super) mod stored;
pub(crate) mod types;

#[cfg(test)]
mod tests;

pub use detection::{is_likely_dicom_input_bytes, is_likely_dicom_input_file};
pub use loader::{
    load_dicom_from_series, load_dicom_from_series_with_budget, load_dicom_series_with_metadata,
    load_dicom_series_with_metadata_with_budget, read_dicom_series_with_metadata,
    read_dicom_series_with_metadata_with_budget,
};
pub use reconstruction::{
    decode_dicom_series, decode_dicom_series_borrowed, decode_dicom_series_borrowed_with_policy,
    decode_dicom_series_with_policy, CtStackGeometry, CtStackPolicy, CtTrajectoryPolicy,
    DecodedDicomSeries, HounsfieldFillError, OutOfFieldFill, PixelPaddingPolicy,
};
pub use scan::catalog::{
    scan_dicom_import_catalog_owned, scan_dicom_part10_catalog, scan_dicom_part10_catalog_owned,
};
pub use scan::{
    read_dicom_display_metadata_with_budget, scan_dicom_directory_with_budget, scan_dicom_files,
    scan_dicom_files_with_budget, scan_dicom_import_bytes, scan_dicom_import_bytes_with_budget,
    scan_dicom_instances, scan_dicom_instances_with_budget, scan_dicom_part10_bytes,
    scan_dicom_part10_bytes_with_budget, scan_dicom_part10_owned_with_budget, scan_dicom_path,
    scan_dicom_path_with_budget, scan_dicom_stack_from_files,
    scan_dicom_stack_from_files_with_budget,
};
pub use stored::{
    load_dicom_series_stored, read_dicom_series_stored, DicomStoredImportError, DicomStoredSeries,
    DICOM_STORED_SOURCE,
};
// scan::scan_dicom_directory is accessed directly via `reader::scan::scan_dicom_directory`
// by sibling modules (color.rs). No re-export needed.
pub use budget::DicomReadBudget;
pub use image_sort::{
    image_sort_permutation, parse_dicom_time_of_day, DicomClockTime, ImageSortMode, ImageSortRecord,
};
pub use pet_calibration::ClassicPetCalibration;
pub use pixel_aspect::{DicomPixelAspect, DicomPixelAspectError, DicomPixelAspectSource};
pub use types::literal_arraystring;
pub use types::{
    DicomReadMetadata, DicomSeriesInfo as ScannedDicomSeries, DicomSliceMetadata, PatientPosition,
    Radioactivity,
};

pub(super) use geometry::{
    analyze_slice_spacing, normalize, resample_frames_linear, resampled_frame_count,
    slice_normal_from_iop,
};
