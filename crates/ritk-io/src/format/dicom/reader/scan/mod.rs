//! Single-series scanning with explicit input identity.

use aequitas::systems::si::units::Millimeter;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use arrayvec::ArrayString;
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::{
    parse_bytes_with_budget, read_file_with_budget, read_file_within_root_with_budget,
    NativeBackend,
};

use super::dicomdir::{discover_files_including_selected, discover_files_with_budget, is_dicomdir};
use super::import::import_instance;
use super::parse::extract_dicom_metadata;
use super::types::{DicomSeriesInfo, DicomSliceMetadata, SeriesFirstSeen};
use super::DicomReadBudget;
use crate::format::dicom::identity::{image_series_uid, optional_uid, CONCATENATION_UID};
use crate::format::dicom::networking::scp::StoredInstance;
use crate::format::dicom::object_model::{DicomObjectModel, DicomObjectNode, DicomSourceFraming};

mod byte_inputs;
pub(super) mod catalog;

pub use byte_inputs::{
    scan_dicom_import_bytes, scan_dicom_import_bytes_with_budget, scan_dicom_part10_bytes,
    scan_dicom_part10_bytes_with_budget, scan_dicom_part10_owned_with_budget,
};
mod finalize;
mod geometry;
mod metadata;
mod mr;
pub(in crate::format::dicom) mod mr_order;
mod thresholds;

pub(super) use finalize::finalize_scanned_series;

/// Scan a directory containing exactly one image series.
///
/// # Errors
/// Rejects malformed files, missing identity, and multiple series. An existing
/// DICOMDIR is authoritative; invalid references never trigger folder fallback.
pub fn scan_dicom_directory<P: AsRef<Path>>(path: P) -> Result<DicomSeriesInfo> {
    scan_dicom_directory_with_budget(path, &DicomReadBudget::DEFAULT)
}

/// Scan a directory using an explicit parser resource budget.
pub fn scan_dicom_directory_with_budget<P: AsRef<Path>>(
    path: P,
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    let path = path.as_ref();
    if !path.is_dir() && !is_dicomdir(path) {
        bail!("DICOM input path is not a directory");
    }
    let root = file_set_root(path)?;
    let discovery_path = if path.is_dir() { root.as_path() } else { path };
    let paths = discover_files_with_budget(discovery_path, budget)?;
    scan_files(&paths, None, budget, Some(&root))
}

/// Scan the exact members of one image series.
///
/// Paths may span directories. Duplicate paths are rejected rather than
/// duplicating slices. Non-image SOP classes do not contribute metadata.
/// Each retained slice owns the exact bytes validated during scanning, so
/// subsequent decoding does not reopen a potentially replaced file.
///
/// # Examples
/// ```no_run
/// # use std::path::PathBuf;
/// let series = ritk_io::scan_dicom_files(&[PathBuf::from("study/slice.dcm")])?;
/// assert_eq!(series.num_slices, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// # Errors
/// Rejects empty input, unreadable or malformed members, missing or invalid
/// SeriesInstanceUID, multiple series, and inconsistent image dimensions.
pub fn scan_dicom_files(paths: &[PathBuf]) -> Result<DicomSeriesInfo> {
    scan_dicom_files_with_budget(paths, &DicomReadBudget::DEFAULT)
}

/// Scan exact DICOM members using an explicit parser resource budget.
pub fn scan_dicom_files_with_budget(
    paths: &[PathBuf],
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    scan_files(paths, None, budget, None)
}

/// Inspect one non-MR display row without retaining a second copy of its pixels.
/// Use the full scan when selecting a volume or partitioning Enhanced MR.
/// # Errors
/// Rejects malformed objects, changed series identity and excessive input.
pub fn read_dicom_display_metadata_with_budget(
    path: &Path,
    expected_uid: &str,
    budget: &DicomReadBudget,
) -> Result<super::DicomReadMetadata> {
    budget.checked_instances(1)?;
    let parser = budget.parser();
    let bytes = read_file_with_budget(path, &budget.remaining_parser(0)?)?;
    let (object, framing) = if bytes.get(128..132) == Some(b"DICM") {
        // Transfer the vector to the parser. No later decode uses this snapshot.
        let mut object = crate::format::dicom::classic::parse_owned(bytes, &parser)?;
        crate::format::dicom::classic::omit_empty_overlays(&mut object);
        (object, DicomSourceFraming::OriginalPart10)
    } else {
        // Reconstruction can expand the source. Charge the final representation.
        let imported = import_instance(bytes, &parser)?;
        budget.checked_retained_bytes(imported.bytes.len())?;
        (imported.object, imported.framing)
    };
    let mut scan = SeriesScan::default();
    scan.push(&object, path.to_owned(), None, None, budget, framing)?;
    anyhow::ensure!(
        scan.uid.as_deref() == Some(expected_uid),
        "DICOM display series changed since discovery"
    );
    Ok(scan.finish(path.to_owned())?.metadata)
}

/// Scan a directory, a selected DICOM instance, or an explicit DICOMDIR.
///
/// A selected instance determines the SeriesInstanceUID before collecting
/// matching members from its containing file set. For classic MR the selected
/// echo numbers and temporal position also determine membership. A directory or DICOMDIR
/// containing multiple image series requires explicit member selection.
///
/// # Examples
/// ```no_run
/// let series = ritk_io::scan_dicom_path("study/selected.dcm")?;
/// let (image, metadata) = ritk_io::load_dicom_from_series(
///     series, &coeus_core::SequentialBackend,
/// )?;
/// assert_eq!(image.shape()[0], metadata.slices.len());
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// # Errors
/// Rejects malformed selected input, ambiguous series, or invalid DICOMDIR
/// references. A selected file cannot silently load a neighboring acquisition.
pub fn scan_dicom_path(path: impl AsRef<Path>) -> Result<DicomSeriesInfo> {
    scan_dicom_path_with_budget(path, &DicomReadBudget::DEFAULT)
}

/// Scan a selected DICOM path using an explicit parser resource budget.
pub fn scan_dicom_path_with_budget(
    path: impl AsRef<Path>,
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    let path = path.as_ref();
    if path.is_dir() || is_dicomdir(path) {
        return scan_dicom_directory_with_budget(path, budget);
    }
    let root = file_set_root(path)?;
    let resolved = path
        .canonicalize()
        .context("failed to resolve selected DICOM instance")?;
    let paths = discover_files_including_selected(&root, budget, Some(&resolved))?;
    scan_files(&paths, Some((path, &root)), budget, Some(&root))
}

/// Select one instance's stack from an already discovered list of members.
/// Paths can span directories, including a DICOMDIR's referenced subfolders.
/// The selected file must occur in the supplied list.
///
/// # Errors
/// Rejects missing or invalid members and ambiguous spatial geometry.
pub fn scan_dicom_stack_from_files(paths: &[PathBuf], selected: &Path) -> Result<DicomSeriesInfo> {
    scan_dicom_stack_from_files_with_budget(paths, selected, &DicomReadBudget::DEFAULT)
}

/// Select a member's stack under the same limits as its discovery.
/// # Errors
/// Rejects invalid membership, geometry or resource consumption.
pub fn scan_dicom_stack_from_files_with_budget(
    paths: &[PathBuf],
    selected: &Path,
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    let root = file_set_root(selected)?;
    scan_files(paths, Some((selected, &root)), budget, None)
}

fn read_selected_instance(
    path: &Path,
    root: &Path,
    budget: &DicomReadBudget,
) -> Result<SelectedInstance> {
    let parser_budget = budget.parser();
    let name = path
        .file_name()
        .context("selected DICOM path has no final component")?;
    let selected_path = root.join(name);
    let bytes = read_file_within_root_with_budget(&selected_path, root, &parser_budget)
        .context("failed to read selected DICOM instance")?;
    let imported = import_instance(bytes, &parser_budget)
        .context("failed to parse selected DICOM instance")?;
    let uid = image_series_uid(&imported.object)?
        .context("selected DICOM instance is not image-bearing")?;
    Ok(SelectedInstance { uid, imported })
}

fn file_set_root(path: &Path) -> Result<PathBuf> {
    let source = if path.is_dir() {
        path
    } else {
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    };
    source
        .canonicalize()
        .with_context(|| format!("failed to resolve DICOM file-set root {:?}", source))
}

struct SelectedInstance {
    uid: ArrayString<64>,
    imported: super::import::ImportedInstance,
}

fn scan_files(
    paths: &[PathBuf],
    selection: Option<(&Path, &Path)>,
    budget: &DicomReadBudget,
    confined_root: Option<&Path>,
) -> Result<DicomSeriesInfo> {
    // Count candidates before filtering by acquisition or allocating per-member storage.
    budget.checked_instances(paths.len())?;
    let selected_path = selection
        .map(|(path, _)| path.canonicalize())
        .transpose()
        .context("failed to resolve selected DICOM instance")?;
    let mut seen = std::collections::HashSet::with_capacity(paths.len());
    let mut ordered = Vec::with_capacity(paths.len());
    for path in paths {
        let resolved = path
            .canonicalize()
            .context("DICOM member is missing or inaccessible")?;
        ordered.push((path, selected_path.as_ref() == Some(&resolved)));
        if !seen.insert(resolved) {
            bail!("duplicate DICOM file in selected member set");
        }
    }
    if selected_path.is_some_and(|path| !seen.contains(&path)) {
        bail!("selected DICOM instance is not a member of the containing file set");
    }
    drop(seen);
    ordered.sort_unstable();
    let mut selected = selection
        .map(|(path, root)| read_selected_instance(path, root, budget))
        .transpose()?;
    let source = paths
        .first()
        .context("no DICOM files provided for scanning")?;
    let mut accumulator = SeriesScan::default();
    let selected_uid = selected.as_ref().map(|instance| instance.uid);
    let selected_mr = selected
        .as_ref()
        .map(|s| mr::MrStack::from_instance(&s.imported.object))
        .transpose()?
        .flatten();
    let selected_pet = selected
        .as_ref()
        .filter(|instance| {
            instance
                .imported
                .object
                .meta()
                .media_storage_sop_class_uid
                .trim_end_matches([' ', '\0'])
                == "1.2.840.10008.5.1.4.1.1.130"
        })
        .map(|instance| optional_uid(&instance.imported.object, CONCATENATION_UID))
        .transpose()?;
    let parser_budget = budget.parser();
    let mut selected_mr_index = None;
    for (path, is_selected) in ordered {
        if is_selected && selected_mr.is_some() {
            selected_mr_index = Some(accumulator.slices.len());
        }
        let imported = if is_selected {
            let instance = selected
                .take()
                .expect("invariant: selected instance matches this member");
            instance.imported
        } else {
            let bytes = match confined_root {
                Some(root) => read_file_within_root_with_budget(path, root, &parser_budget),
                None => read_file_with_budget(path, &parser_budget),
            }
            .context("failed to read DICOM member")?;
            import_instance(bytes, &parser_budget).context("failed to parse DICOM member")?
        };
        let object = &imported.object;
        if !is_selected {
            if let Some(stack) = &selected_mr
                && (image_series_uid(object)? != selected_uid
                    || mr::MrStack::from_instance(object)?.as_ref() != Some(stack))
            {
                continue;
            }
            match &selected_pet {
                Some(None) => continue,
                Some(Some(uid))
                    if optional_uid(object, CONCATENATION_UID)?.as_ref() != Some(uid) =>
                {
                    continue
                }
                _ => {}
            }
        }
        accumulator.push(
            object,
            path.clone(),
            imported.bytes,
            selected_uid.as_ref().map(ArrayString::as_str),
            budget,
            imported.framing,
        )?;
    }
    let mut label = None;
    if let Some(index) = selected_mr_index {
        let (groups, mut labels) = crate::format::dicom::series::mr_groups(
            accumulator
                .slices
                .iter()
                .map(|s| s.part10_bytes.as_deref().unwrap_or_default()),
            budget,
        )?;
        let wanted = *groups.get(index).context("missing selected MR instance")?;
        label = labels.remove(&wanted);
        let mut group = groups.into_iter();
        accumulator.slices.retain(|_| group.next() == Some(wanted));
    }
    let mut scan = accumulator.finish(
        source
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
    )?;
    scan.metadata.classic_mr_group = label;
    Ok(scan)
}

/// Scan SCP-received instances as one image series without writing files.
///
/// # Errors
/// Rejects empty, malformed, unidentified, or mixed-series inputs.
pub fn scan_dicom_instances(instances: &[StoredInstance]) -> Result<DicomSeriesInfo> {
    scan_dicom_instances_with_budget(instances, &DicomReadBudget::DEFAULT)
}

/// Scan SCP-received instances using an explicit parser resource budget.
pub fn scan_dicom_instances_with_budget(
    instances: &[StoredInstance],
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    budget.checked_instances(instances.len())?;
    let mut accumulator = SeriesScan::default();
    let parser_budget = budget.parser();
    for instance in instances {
        let bytes = instance
            .make_part10_bytes()
            .context("failed to wrap SCP DICOM instance")?;
        let object = parse_bytes_with_budget::<NativeBackend>(&bytes, &parser_budget)
            .context("failed to parse SCP DICOM instance")?;
        accumulator.push(
            &object,
            PathBuf::from(format!("scp://{}", instance.sop_instance_uid)),
            bytes,
            None,
            budget,
            // C-STORE carries the dataset. make_part10_bytes synthesized file meta.
            DicomSourceFraming::ReconstructedPart10,
        )?;
    }
    accumulator.finish(PathBuf::from("scp://series"))
}

#[derive(Default)]
struct SeriesScan {
    slices: Vec<DicomSliceMetadata>,
    first: SeriesFirstSeen,
    uid: Option<ArrayString<64>>,
    dimensions: Option<(u32, u32)>,
    rejected_sop_classes: Vec<String>,
    retained_bytes: usize,
}

impl SeriesScan {
    fn push(
        &mut self,
        object: &DicomFile,
        path: PathBuf,
        bytes: impl Into<Option<Vec<u8>>>,
        selected_uid: Option<&str>,
        budget: &DicomReadBudget,
        framing: DicomSourceFraming,
    ) -> Result<()> {
        let Some(uid) = image_series_uid(object)? else {
            let sop = if let Some(element) = object.get(ritk_dicom::tags::SOP_CLASS_UID) {
                element.to_str()?.into_owned()
            } else {
                object.meta().media_storage_sop_class_uid().to_owned()
            };
            self.rejected_sop_classes.push(sop);
            return Ok(());
        };
        if selected_uid.is_some_and(|selected| selected != uid.as_str()) {
            return Ok(());
        }
        if self.uid.as_ref().is_some_and(|previous| previous != &uid) {
            bail!("ambiguous DICOM input: multiple SeriesInstanceUID values require explicit selection");
        }
        self.uid = Some(uid);
        let (mut slice, dimensions) = extract_dicom_metadata(object, path, &mut self.first)?;
        if self
            .dimensions
            .is_some_and(|previous| previous != dimensions)
        {
            bail!("inconsistent image dimensions within selected DICOM series");
        }
        self.dimensions = Some(dimensions);
        let bytes = bytes.into();
        let retained_bytes = self
            .retained_bytes
            .checked_add(bytes.as_ref().map_or(0, Vec::len))
            .context("DICOM retained study byte total overflow")?;
        budget.checked_retained_bytes(retained_bytes)?;
        self.retained_bytes = retained_bytes;
        slice.part10_bytes = bytes;
        slice.preservation.source_framing = framing;
        self.slices.push(slice);
        Ok(())
    }

    fn finish(self, path: PathBuf) -> Result<DicomSeriesInfo> {
        if self.slices.is_empty() {
            bail!("no DICOM image instances: none are image-bearing SOP classes; rejected SOP class UIDs: [{}]", self.rejected_sop_classes.join(", "));
        }
        finalize_scanned_series(self.slices, self.first, path, |a, b| {
            a.sop_instance_uid
                .cmp(&b.sop_instance_uid)
                .then_with(|| a.path.cmp(&b.path))
        })
    }
}
/// Build a `DicomObjectModel` from the slice metadata for a series.
///
/// This constructs a lightweight object model populated with the key
/// per-instance tags (SOP Instance UID, Instance Number, Slice Location,
/// Image Position/Orientation, Pixel Spacing, Slice Thickness, SOP Class UID)
/// so downstream consumers can inspect series-level DICOM attributes without
/// re-parsing the original files.
fn build_series_object(path: &Path, slices: &[DicomSliceMetadata]) -> DicomObjectModel {
    let mut series_object = DicomObjectModel::with_source(path.to_path_buf());
    for slice in slices {
        if let Some(uid) = slice.sop_instance_uid.as_ref() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0008, 0x0018),
                "UI",
                uid.as_str().to_string(),
            ));
        }
        if let Some(instance_number) = slice.instance_number {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0020, 0x0013),
                "IS",
                instance_number,
            ));
        }
        if let Some(slice_location) = slice.slice_location {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0020, 0x1041),
                "DS",
                slice_location.in_unit::<Millimeter>(),
            ));
        }
        if let Some(position) = slice.image_position_mm() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0032),
                "DS",
                format!("{:.6}\\{:.6}\\{:.6}", position[0], position[1], position[2]),
            ));
        }
        if let Some(orientation) = slice.image_orientation_patient {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0037),
                "DS",
                format!(
                    "{:.6}\\{:.6}\\{:.6}\\{:.6}\\{:.6}\\{:.6}",
                    orientation[0],
                    orientation[1],
                    orientation[2],
                    orientation[3],
                    orientation[4],
                    orientation[5]
                ),
            ));
        }
        if let Some(pixel_spacing) = slice.pixel_spacing_mm() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0028, 0x0030),
                "DS",
                format!("{:.6}\\{:.6}", pixel_spacing[0], pixel_spacing[1]),
            ));
        }
        if let Some(slice_thickness) = slice.slice_thickness {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0018, 0x0050),
                "DS",
                slice_thickness.in_unit::<Millimeter>(),
            ));
        }
        if let Some(sop_class_uid) = slice.sop_class_uid.as_ref() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0008, 0x0016),
                "UI",
                sop_class_uid.as_str().to_string(),
            ));
        }
    }
    series_object
}
