//! `DicomSeriesInfo` type — metadata for a discovered DICOM series.

use arrayvec::ArrayString;
use std::path::PathBuf;

/// Echo, phase, and acquisition identity of one classic stack.
///
/// A missing component stays empty. It is not the same value as a declared zero.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct AcquisitionStackKey {
    pub(crate) echoes: Vec<i32>,
    pub(crate) temporal_position: Option<i32>,
    pub(crate) acquisition_number: Option<i32>,
}

/// Metadata for a discovered DICOM series.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DicomSeriesInfo {
    pub(crate) series_instance_uid: ArrayString<64>,
    pub series_description: String,
    pub(crate) modality: ArrayString<16>,
    pub patient_id: String,
    pub file_paths: Vec<PathBuf>,
    pub(crate) series_number: Option<i32>,
    pub(crate) stack_key: AcquisitionStackKey,
    pub(crate) stack_qualifier: Option<String>,
}

impl DicomSeriesInfo {
    /// Construct a `DicomSeriesInfo` from string slices.
    ///
    /// # Panics
    /// Panics if `series_instance_uid` exceeds 64 characters or `modality` exceeds 16.
    pub fn new(
        series_instance_uid: &str,
        series_description: String,
        modality: &str,
        patient_id: String,
        file_paths: Vec<PathBuf>,
    ) -> Self {
        Self {
            series_instance_uid: ArrayString::from(series_instance_uid)
                .expect("invariant: series_instance_uid must not exceed 64 characters"),
            series_description,
            modality: ArrayString::from(modality)
                .expect("invariant: modality must not exceed 16 characters"),
            patient_id,
            file_paths,
            series_number: None,
            stack_key: AcquisitionStackKey::default(),
            stack_qualifier: None,
        }
    }

    /// Series Number (0020,0011) from the first catalogued instance.
    #[must_use]
    pub const fn series_number(&self) -> Option<i32> {
        self.series_number
    }

    /// Suffix that distinguishes this echo, phase, or acquisition stack.
    ///
    /// `None` when the Series Instance UID was not split.
    #[must_use]
    pub fn stack_qualifier(&self) -> Option<&str> {
        self.stack_qualifier.as_deref()
    }

    /// Returns the SeriesInstanceUID as a string slice.
    pub fn series_instance_uid(&self) -> &str {
        self.series_instance_uid.as_str()
    }

    /// Returns the Modality as a string slice.
    pub fn modality(&self) -> &str {
        self.modality.as_str()
    }

    /// Return the number of instances discovered for this series.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.file_paths.len()
    }
}
