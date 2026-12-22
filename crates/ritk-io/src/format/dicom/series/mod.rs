//! DICOM series cataloging, selection, loading, and the `DicomReader` facade.

mod catalog;
mod loader;
mod members;
mod scan;
mod stack;
mod types;

pub use catalog::{DicomDisplayEvent, DicomStudyCatalog};
pub use loader::{
    load_dicom_series, load_native_dicom_series, read_dicom_series, read_native_dicom_series,
    read_native_dicom_series_with_uid, DicomReader,
};
pub(super) use members::decode_planes;
pub(super) use scan::mr_groups;
pub use scan::scan_dicom_directory;
pub use types::DicomSeriesInfo;
