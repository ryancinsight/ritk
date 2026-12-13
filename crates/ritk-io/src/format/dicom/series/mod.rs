//! DICOM series cataloging, selection, loading, and the `DicomReader` facade.

mod catalog;
mod loader;
mod scan;
mod stack;
mod types;

pub use catalog::DicomStudyCatalog;
pub use loader::{
    load_dicom_series, load_native_dicom_series, read_dicom_series, read_native_dicom_series,
    read_native_dicom_series_with_uid, DicomReader,
};
pub use scan::scan_dicom_directory;
pub use types::DicomSeriesInfo;

// A single instance can require file I/O and a full frame decode.
type InstancePolicy = moirai::AdaptiveWithThreshold<2>;

#[test]
fn instance_dispatch_boundary() {
    use moirai::ExecutionPolicy;
    for n in [0, 1, 2, 64, 300, 700, 1023, 1024] {
        assert_eq!(InstancePolicy::parallelize(n), n >= 2);
    }
}
