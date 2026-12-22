//! Hierarchical DICOM series browser model.
//!
//! # Data model
//!
//! DICOM studies are organised as a three-level hierarchy:
//!
//! ```text
//! SeriesTree
//! └── PatientNode (keyed by patient_id)
//!     └── StudyNode (keyed by study_uid or study_date)
//!         └── SeriesNode (one per discovered DICOM acquisition)
//! ```
//!
//! [`SeriesTree::from_entries`] builds this hierarchy from a flat
//! `Vec<SeriesEntry>`. Patients with the same `patient_id` are merged;
//! studies with the same `study_uid` within a patient are merged.
//!
//! To eliminate string and path duplicate overhead, parent attributes
//! (such as patient name/ID and study UIDs) are stored only in parent nodes
//! (SSOT), and the leaf nodes (`SeriesNode`) store only series-specific data.
//!
//! # Invariants
//! - [`SeriesTree::total_series`] equals the number of entries passed to
//!   [`SeriesTree::from_entries`].
//! - [`SeriesTree::find_by_uid`] returns `Some` for every Series Instance UID that
//!   appears in any series stored in the tree.

mod discovery;
pub(crate) use discovery::DiscoveredSeries;

use ritk_io::{DicomReadMetadata, DicomSeriesInfo};
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

// ── SeriesEntryView ──────────────────────────────────────────────────────────

/// A zero-copy view abstraction over a DICOM series entry.
///
/// Uses Generic Associated Types (GATs) for zero-copy string and path access,
/// allowing implementations to return either borrowed or owned types.
pub trait SeriesEntryView {
    type Str<'b>: AsRef<str> + 'b
    where
        Self: 'b;
    type Path<'b>: AsRef<Path> + 'b
    where
        Self: 'b;

    fn series_uid(&self) -> Self::Str<'_>;
    fn folder(&self) -> Self::Path<'_>;
    fn modality(&self) -> Self::Str<'_>;
    fn series_description(&self) -> Self::Str<'_>;
    fn num_slices(&self) -> usize;
}

// ── ModalityMapper ───────────────────────────────────────────────────────────

/// Helper to map modality strings to emoji or text icons using a const-generic mapping array.
#[derive(Debug, Clone, Copy)]
pub struct ModalityMapper<const N: usize> {
    mappings: [(&'static str, &'static str); N],
}

impl<const N: usize> ModalityMapper<N> {
    /// Create a new modality mapper.
    pub const fn new(mappings: [(&'static str, &'static str); N]) -> Self {
        Self { mappings }
    }

    /// Return the icon for the given modality.
    pub fn get_icon(&self, modality: &str) -> &'static str {
        let upper = modality.to_ascii_uppercase();
        for &(m, icon) in &self.mappings {
            if m == upper {
                return icon;
            }
        }
        "🗂"
    }
}

/// Default list of DICOM modalities and their corresponding icons.
pub const DEFAULT_MODALITY_ICONS: [(&str, &str); 11] = [
    ("CT", "🫁"),
    ("MR", "🧠"),
    ("PT", "☢"),
    ("NM", "☢"),
    ("US", "〰"),
    ("CR", "📷"),
    ("DR", "📷"),
    ("DX", "📷"),
    ("MG", "🎗"),
    ("XA", "💉"),
    ("RF", "📡"),
];

/// Global default instance of the modality mapper.
pub static DEFAULT_MODALITY_MAPPER: ModalityMapper<11> =
    ModalityMapper::new(DEFAULT_MODALITY_ICONS);

/// Formats a series display label in a generic, monomorphized way.
pub fn format_series_label<S: SeriesEntryView, const N: usize>(
    entry: &S,
    mapper: &ModalityMapper<N>,
) -> String {
    let modality = entry.modality();
    let icon = mapper.get_icon(modality.as_ref());
    let desc_ref = entry.series_description();
    let desc_str = desc_ref.as_ref();
    let folder = entry.folder();
    let desc = if desc_str.is_empty() {
        folder
            .as_ref()
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("(unknown)")
    } else {
        desc_str
    };
    let mod_tag = if modality.as_ref().is_empty() {
        String::new()
    } else {
        format!("[{}] ", modality.as_ref())
    };
    format!("{icon} {mod_tag}{desc} ({} slices)", entry.num_slices())
}

// ── SeriesEntry ──────────────────────────────────────────────────────────────

/// A single flat DICOM series representation as populated by directory scanning.
#[derive(Debug, Clone)]
pub struct SeriesEntry<'a> {
    /// Canonical discovery descriptor, retaining exact files and series identity.
    pub acquisition: Arc<DicomSeriesInfo>,
    /// Patient name extracted from series metadata.
    pub patient_name: Cow<'a, str>,
    /// Study date, when known.
    pub study_date: Option<Cow<'a, str>>,
    /// Study Instance UID, when known.
    pub study_uid: Option<Cow<'a, str>>,
    /// Series acquisition time, when known.
    pub series_time: Option<Cow<'a, str>>,
}

impl SeriesEntryView for SeriesEntry<'_> {
    type Str<'b>
        = &'b str
    where
        Self: 'b;
    type Path<'b>
        = &'b Path
    where
        Self: 'b;
    fn series_uid(&self) -> &str {
        self.acquisition.series_instance_uid()
    }
    fn folder(&self) -> &Path {
        self.acquisition
            .file_paths
            .first()
            .and_then(|path| path.parent())
            .unwrap_or_else(|| Path::new(""))
    }
    fn modality(&self) -> &str {
        self.acquisition.modality()
    }
    fn series_description(&self) -> &str {
        &self.acquisition.series_description
    }
    fn num_slices(&self) -> usize {
        self.acquisition.file_paths.len()
    }
}

impl SeriesEntry<'_> {
    /// Retain a discovered acquisition and its validated display metadata.
    pub fn from_dicom_series_info(info: DicomSeriesInfo, metadata: DicomReadMetadata) -> Self {
        Self::with_metadata(info, &metadata)
    }

    pub(crate) fn with_metadata(mut info: DicomSeriesInfo, metadata: &DicomReadMetadata) -> Self {
        info.file_paths.sort();
        let patient_name = Cow::Owned(metadata.patient_name.clone().unwrap_or_default());
        let study_date = metadata
            .study_date
            .map(|date| Cow::Owned(date.as_str().to_owned()));
        let study_uid = metadata
            .study_instance_uid
            .map(|uid| Cow::Owned(uid.as_str().to_owned()));
        let series_time = metadata
            .series_time
            .map(|time| Cow::Owned(time.as_str().to_owned()));
        Self {
            acquisition: Arc::new(info),
            patient_name,
            study_date,
            study_uid,
            series_time,
        }
    }
    /// Display the series description, modality and slice count.
    pub fn display_label(&self) -> String {
        format_series_label(self, &DEFAULT_MODALITY_MAPPER)
    }
    /// Display the modality's icon.
    pub fn modality_icon(&self) -> &'static str {
        DEFAULT_MODALITY_MAPPER.get_icon(self.modality())
    }
}

// ── SeriesNode ───────────────────────────────────────────────────────────────

/// A leaf node in the DICOM series tree, containing only series-specific data.
///
/// Patient and study details are stored strictly in parent nodes (`PatientNode`
/// and `StudyNode`), enforcing DRY and SSOT.
#[derive(Debug, Clone)]
pub struct SeriesNode {
    /// Canonical acquisition descriptor shared by browser, loading and selection.
    pub acquisition: Arc<DicomSeriesInfo>,
}

impl SeriesEntryView for SeriesNode {
    type Str<'b>
        = &'b str
    where
        Self: 'b;
    type Path<'b>
        = &'b Path
    where
        Self: 'b;
    fn series_uid(&self) -> &str {
        self.acquisition.series_instance_uid()
    }
    fn folder(&self) -> &Path {
        self.acquisition
            .file_paths
            .first()
            .and_then(|path| path.parent())
            .unwrap_or_else(|| Path::new(""))
    }
    fn modality(&self) -> &str {
        self.acquisition.modality()
    }
    fn series_description(&self) -> &str {
        &self.acquisition.series_description
    }
    fn num_slices(&self) -> usize {
        self.acquisition.file_paths.len()
    }
}

impl SeriesNode {
    /// Display the series description, modality and slice count.
    pub fn display_label(&self) -> String {
        format_series_label(self, &DEFAULT_MODALITY_MAPPER)
    }
    /// Display the modality's icon.
    pub fn modality_icon(&self) -> &'static str {
        DEFAULT_MODALITY_MAPPER.get_icon(self.modality())
    }
}

// ── StudyNode ────────────────────────────────────────────────────────────────

/// One study within a patient, containing one or more series.
#[derive(Debug, Clone)]
pub struct StudyNode<'a> {
    /// Study Instance UID — `None` when absent from metadata.
    pub study_uid: Option<Cow<'a, str>>,
    /// Study date in `YYYYMMDD` format — `None` when absent.
    pub study_date: Option<Cow<'a, str>>,
    /// Series acquisition time used for the study display, when known.
    pub series_time: Option<Cow<'a, str>>,
    /// Series belonging to this study, in insertion order.
    pub series: Vec<SeriesNode>,
}

impl<'a> StudyNode<'a> {
    /// Canonical grouping key for deduplication inside a patient.
    pub fn key(&self) -> &str {
        self.study_uid
            .as_deref()
            .or(self.study_date.as_deref())
            .unwrap_or("")
    }
}

// ── PatientNode ──────────────────────────────────────────────────────────────

/// One patient, containing one or more studies.
#[derive(Debug, Clone)]
pub struct PatientNode<'a> {
    /// Patient ID string from DICOM metadata.
    pub patient_id: Cow<'a, str>,
    /// Patient name string from DICOM metadata.
    pub patient_name: Cow<'a, str>,
    /// Studies belonging to this patient, in insertion order.
    pub studies: Vec<StudyNode<'a>>,
}

// ── SeriesTree ───────────────────────────────────────────────────────────────

/// Hierarchical patient → study → series tree for the series browser.
#[derive(Debug, Clone, Default)]
pub struct SeriesTree<'a> {
    /// Top-level patient nodes, in insertion order.
    pub patients: Vec<PatientNode<'a>>,
}

impl<'a> SeriesTree<'a> {
    /// Construct an empty tree.
    pub fn new() -> Self {
        Self {
            patients: Vec::new(),
        }
    }

    /// Build the hierarchy from a flat list of [`SeriesEntry`] records.
    pub fn from_entries(entries: Vec<SeriesEntry<'a>>) -> Self {
        let mut tree = Self::new();
        let mut patient_map = std::collections::HashMap::new();
        let mut study_maps = Vec::new(); // maps patient_idx -> HashMap<study_key, study_idx>

        for entry in entries {
            let SeriesEntry {
                acquisition,
                patient_name,
                study_date,
                study_uid,
                series_time,
            } = entry;
            let patient_id: Cow<'_, str> = Cow::Owned(acquisition.patient_id.clone());

            let patient_idx = if patient_id.is_empty() {
                // Anonymous patients each get their own node.
                tree.patients.push(PatientNode {
                    patient_id,
                    patient_name,
                    studies: Vec::new(),
                });
                study_maps.push(std::collections::HashMap::new());
                tree.patients.len() - 1
            } else {
                match patient_map.get(&patient_id) {
                    Some(&idx) => idx,
                    None => {
                        let id_clone = patient_id.clone();
                        tree.patients.push(PatientNode {
                            patient_id,
                            patient_name,
                            studies: Vec::new(),
                        });
                        let idx = tree.patients.len() - 1;
                        patient_map.insert(id_clone, idx);
                        study_maps.push(std::collections::HashMap::new());
                        idx
                    }
                }
            };

            let study_key = match (&study_uid, &study_date) {
                (Some(uid), _) => Some(uid),
                (None, Some(date)) => Some(date),
                (None, None) => None,
            };

            let patient = &mut tree.patients[patient_idx];
            let study_map = &mut study_maps[patient_idx];

            let study_idx = match study_key {
                None => {
                    patient.studies.push(StudyNode {
                        study_uid: None,
                        study_date: None,
                        series_time,
                        series: Vec::new(),
                    });
                    patient.studies.len() - 1
                }
                Some(key) => match study_map.get(key) {
                    Some(&idx) => idx,
                    None => {
                        let key_clone = key.clone();
                        patient.studies.push(StudyNode {
                            study_uid,
                            study_date,
                            series_time,
                            series: Vec::new(),
                        });
                        let idx = patient.studies.len() - 1;
                        study_map.insert(key_clone, idx);
                        idx
                    }
                },
            };

            patient.studies[study_idx]
                .series
                .push(SeriesNode { acquisition });
        }
        tree
    }

    /// Total number of series stored across all patients and studies.
    pub fn total_series(&self) -> usize {
        self.patients
            .iter()
            .flat_map(|p| p.studies.iter())
            .map(|s| s.series.len())
            .sum()
    }

    /// Find the first [`SeriesNode`] with the requested Series Instance UID.
    pub fn find_by_uid(&self, uid: &str) -> Option<&SeriesNode> {
        if uid.is_empty() {
            return None;
        }
        self.patients
            .iter()
            .flat_map(|p| p.studies.iter())
            .flat_map(|s| s.series.iter())
            .find(|entry| entry.series_uid() == uid)
    }

    /// Iterate over every [`SeriesNode`] in the tree in insertion order.
    pub fn iter_series(&self) -> impl Iterator<Item = &SeriesNode> {
        self.patients
            .iter()
            .flat_map(|p| p.studies.iter())
            .flat_map(|s| s.series.iter())
    }

    /// Append `added` after the series already in this tree.
    ///
    /// An acquisition whose Series Instance UID and file set are already
    /// present is left out. Existing series keep their positions, so a viewer
    /// that addresses them by index does not have to renumber open panes.
    pub fn append_study(&mut self, added: SeriesTree<'a>) {
        let known = self.file_set_keys();
        let patients = added
            .patients
            .into_iter()
            .filter_map(|mut patient| {
                patient.studies.retain_mut(|study| {
                    study
                        .series
                        .retain(|series| !known.contains(&file_set_key(series)));
                    !study.series.is_empty()
                });
                (!patient.studies.is_empty()).then_some(patient)
            })
            .collect::<Vec<_>>();
        self.patients.extend(patients);
    }

    fn file_set_keys(&self) -> std::collections::HashSet<String> {
        self.iter_series().map(file_set_key).collect()
    }
}

fn file_set_key(series: &SeriesNode) -> String {
    let mut paths: Vec<_> = series
        .acquisition
        .file_paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    paths.sort();
    format!("{}\n{}", series.series_uid(), paths.join("\n"))
}

#[cfg(test)]
mod tests;
