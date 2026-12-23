//! `DicomSeriesInfo` type — metadata for a discovered DICOM series.

use arrayvec::ArrayString;
use std::path::PathBuf;

/// Echo, phase, acquisition, and diffusion identity of one classic stack.
///
/// A missing component stays empty. It is not the same value as a declared zero.
/// Diffusion quantities are exact millionths of the DICOM decimal, so a b-value
/// in s/mm² cannot be confused with a direction cosine.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct AcquisitionStackKey {
    pub(crate) view: super::stack::views::View,
    pub(crate) isolated: Option<usize>,
    pub(crate) repeat: Option<usize>,
    pub(crate) contrast: super::stack::contrast::Contrast,
    pub(crate) echoes: Vec<i32>,
    pub(crate) temporal_position: Option<i32>,
    pub(crate) acquisition_number: Option<i32>,
    /// Diffusion b-value (0018,9087), in millionths of s/mm².
    pub(crate) diffusion_b_value: Option<i64>,
    /// Diffusion Gradient Orientation (0018,9089), three cosines in millionths.
    pub(crate) diffusion_direction: Option<[i64; 3]>,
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
    pub(crate) source_index: Option<usize>,
    pub(crate) mr_stack: Option<std::sync::Arc<super::super::MrStack>>,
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
            mr_stack: None,
            source_index: None,
        }
    }

    /// Retain the acquisition label when rebuilding an owned browser entry.
    #[must_use]
    pub fn with_classic_mr_group(mut self, meta: &crate::DicomReadMetadata) -> Self {
        self.stack_qualifier.clone_from(&meta.classic_mr_group);
        self
    }

    /// Bind an in-memory catalog entry to its source scan, even when UIDs
    /// and display filenames repeat across acquisitions.
    #[must_use]
    pub fn with_source_index(mut self, index: usize) -> Self {
        self.source_index = Some(index);
        self
    }

    /// Index into the owned source catalog used at discovery.
    #[must_use]
    pub const fn source_index(&self) -> Option<usize> {
        self.source_index
    }

    /// Attach one validated Enhanced MR frame group without altering file membership.
    #[must_use]
    pub fn with_mr_stack(mut self, stack: super::super::MrStack) -> Self {
        self.stack_qualifier = Some(stack.label.clone());
        self.mr_stack = Some(std::sync::Arc::new(stack));
        self
    }

    /// Selected frames within the single source SOP, in spatial order.
    #[must_use]
    pub fn mr_stack(&self) -> Option<&super::super::MrStack> {
        self.mr_stack.as_deref()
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

    /// Title for one catalog row.
    ///
    /// An unsplit series with no description uses its position (`Series 1`).
    /// A stack that shares its Series Instance UID with another stack uses the
    /// DICOM Series Number when present, then the stack suffix (`Series 5 · echo 2`).
    #[must_use]
    pub fn catalog_title(&self, fallback_index: usize) -> String {
        let description: String = self
            .series_description
            .trim()
            .chars()
            .filter(|character| !character.is_control())
            .collect();
        let base = if description.is_empty() {
            let number = self.stack_qualifier.as_ref().and(self.series_number);
            match number {
                Some(number) => format!("Series {number}"),
                None => format!("Series {}", fallback_index.saturating_add(1)),
            }
        } else {
            description
        };
        match self.stack_qualifier.as_deref() {
            Some(qualifier) if !qualifier.is_empty() => format!("{base} · {qualifier}"),
            _ => base,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DicomSeriesInfo;

    #[test]
    fn split_stack_title_uses_the_series_number_and_qualifier() {
        let mut info = DicomSeriesInfo::new("2.25.5", String::new(), "MR", "P".to_owned(), vec![]);
        info.series_number = Some(5);
        info.stack_qualifier = Some("echo 2".to_owned());
        assert_eq!(info.catalog_title(0), "Series 5 · echo 2");

        info.series_description = "T2".to_owned();
        info.series_number = None;
        info.stack_qualifier = Some("phase 3".to_owned());
        assert_eq!(info.catalog_title(4), "T2 · phase 3");

        info.series_description.clear();
        info.stack_qualifier = None;
        assert_eq!(info.catalog_title(0), "Series 1");
    }
}
