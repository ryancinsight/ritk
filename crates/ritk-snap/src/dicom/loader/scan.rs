//! DICOM discovery preserves authoritative file-set indexes.
use super::disk_budget;
use crate::dicom::input_path::classify_dicom_input_path;
use crate::dicom::series_tree::{DiscoveredSeries, SeriesTree};
use anyhow::{Context, Result};
use ritk_io::{
    scan_dicom_files_with_budget, DicomReadMetadata, DicomSeriesInfo, DicomStudyCatalog,
};
use std::path::Path;
use walkdir::WalkDir;

/// Discover acquisitions beneath a directory, stopping at each DICOMDIR boundary.
///
/// Traversal is deterministic and bounded to five directory levels. An index
/// owns its file set: unreferenced descendants are never scanned independently.
///
/// # Errors
/// Propagates unreadable directories, invalid DICOM instances, and malformed or
/// missing DICOMDIR references; failed discovery never yields a partial tree.
pub fn scan_folder_for_series<P: AsRef<Path>>(folder: P) -> Result<SeriesTree<'static>> {
    let mut entries = Vec::new();
    visit_sets(folder.as_ref(), |path, direct_index| {
        let series = if direct_index {
            DicomStudyCatalog::scan_with_budget(path, disk_budget())?.into_series()
        } else {
            DicomStudyCatalog::display_entries_with_budget(path, disk_budget())?
        };
        entries.extend(entries_with_metadata(series)?);
        Ok(())
    })?;
    Ok(SeriesTree::from_discovery(entries))
}

/// Each visit owns exactly one directory or authoritative file set. Neither
/// the synchronous nor the interactive reader may descend through an index.
pub(crate) fn visit_sets(
    requested: &Path,
    mut visit: impl FnMut(&Path, bool) -> Result<()>,
) -> Result<()> {
    if is_index(requested) && !requested.is_dir() {
        visit(requested, true)?;
    } else {
        let root = classify_dicom_input_path(requested)
            .dicom_root()
            .unwrap_or(requested)
            .to_path_buf();
        let mut directories = WalkDir::new(root)
            .max_depth(5)
            .follow_links(false)
            .sort_by_file_name()
            .into_iter();
        while let Some(entry) = directories.next() {
            let entry = entry.context("failed to traverse DICOM discovery directory")?;
            if !entry.file_type().is_dir() {
                continue;
            }
            let mut indexed = false;
            for child in std::fs::read_dir(entry.path())
                .context("failed to inspect DICOM discovery directory")?
            {
                indexed |= is_index(Path::new(&child?.file_name()));
            }
            visit(entry.path(), false)?;
            if indexed {
                directories.skip_current_dir();
            }
        }
    }
    Ok(())
}

pub(crate) fn entries_with_metadata(series: Vec<DicomSeriesInfo>) -> Result<Vec<DiscoveredSeries>> {
    let mut entries = Vec::new();
    for mut info in series {
        let metadata = first_instance_metadata(&info)?;
        if super::enhanced_mr::enhanced(&metadata) && info.file_paths.len() > 1 {
            for (index, path) in std::mem::take(&mut info.file_paths).into_iter().enumerate() {
                let mut member = info.clone();
                member.file_paths.push(path);
                let other;
                let meta = if index == 0 {
                    &metadata
                } else {
                    other = first_instance_metadata(&member)?;
                    &other
                };
                anyhow::ensure!(
                    super::enhanced_mr::enhanced(meta),
                    "mixed classic and Enhanced MR series"
                );
                super::enhanced_mr::append(&mut entries, member, meta, disk_budget())?;
            }
        } else {
            super::enhanced_mr::append(&mut entries, info, &metadata, disk_budget())?;
        }
    }
    Ok(entries)
}

fn first_instance_metadata(info: &DicomSeriesInfo) -> Result<DicomReadMetadata> {
    let first = info
        .file_paths
        .first()
        .context("discovered DICOM series has no instances")?;
    if info.series_instance_uid().is_empty() {
        return Ok(
            ritk_io::format::dicom::StandaloneCt::open(first, *disk_budget())?.into_metadata(),
        );
    }
    if matches!(info.modality(), "CT" | "PT") {
        return ritk_io::read_dicom_display_metadata_with_budget(
            first,
            info.series_instance_uid(),
            disk_budget(),
        )
        .context("failed to read DICOM display metadata");
    }
    scan_dicom_files_with_budget(std::slice::from_ref(first), disk_budget())
        .context("failed to read DICOM display metadata")
        .map(|series| series.metadata)
}

pub(super) fn is_index(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("DICOMDIR"))
}
