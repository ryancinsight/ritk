//! Revalidate disk catalog selections before decoding.
use super::super::enhanced_mr;
use super::{disk_budget, load_disk_series, load_standalone, LoadedVolume, Result, StandaloneCt};
use anyhow::Context;

/// Load one acquisition from a previously discovered series descriptor.
///
/// The exact member list and SeriesInstanceUID are re-scanned before pixels
/// are decoded. This keeps a user selection tied to the files and identity
/// that discovery reported, even if the directory changes between the two
/// operations.
pub(crate) fn load_volume_from_series_info(
    info: &ritk_io::DicomSeriesInfo,
) -> Result<LoadedVolume> {
    if info.file_paths.is_empty() {
        anyhow::bail!("selected DICOM series has no files");
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _permit = super::super::pressure::selected(&info.file_paths)?;
    if info.series_instance_uid().is_empty() {
        let [path] = info.file_paths.as_slice() else {
            anyhow::bail!("standalone CT requires one file")
        };
        let mut volume = load_standalone(StandaloneCt::open(path, *disk_budget())?)?;
        volume.source = Some(path.clone());
        return Ok(volume);
    }
    let mut scanned = ritk_io::scan_dicom_files_with_budget(&info.file_paths, disk_budget())
        .with_context(|| "failed to re-scan selected DICOM series members")?;
    if scanned.metadata.series_instance_uid.as_deref() != Some(info.series_instance_uid()) {
        anyhow::bail!("selected DICOM SeriesInstanceUID changed since discovery");
    }
    let mut expected: Vec<_> = info.file_paths.iter().collect();
    let mut actual: Vec<_> = scanned
        .metadata
        .slices
        .iter()
        .map(|slice| &slice.path)
        .collect();
    expected.sort();
    actual.sort();
    if actual != expected {
        anyhow::bail!("selected DICOM acquisition membership changed since discovery");
    }
    let mut volume = if let Some(stack) = info.mr_stack() {
        enhanced_mr::load(&scanned, stack, disk_budget())?
    } else {
        if info.modality() == "MR" {
            scanned.metadata.classic_mr_group = info.stack_qualifier().map(str::to_owned);
        }
        load_disk_series(scanned)?
    };
    volume.source = info.file_paths.first().cloned();
    Ok(volume)
}

/// A file identifies a display stack by membership, not by series UID.
/// In particular, a scout may even share the reconstruction's dimensions.
/// A resolved directory keeps relative paths and the catalog in the same
/// namespace. Never follow a link in place of the selected instance.
pub(super) fn load_selected_file(path: &std::path::Path) -> Result<LoadedVolume> {
    anyhow::ensure!(
        !path.is_symlink(),
        "selected DICOM instance is a symbolic link"
    );
    let selected = path
        .canonicalize()
        .context("cannot resolve selected DICOM instance")?;
    let root = selected
        .parent()
        .context("missing DICOM parent directory")?;
    let entries = ritk_io::DicomStudyCatalog::display_entries_with_budget(root, disk_budget())?;
    let mut matches = entries
        .iter()
        .filter(|entry| entry.file_paths.contains(&selected));
    let entry = matches
        .next()
        .context("selected DICOM instance is not a member of the file set")?;
    if matches.next().is_some() {
        // A single Enhanced MR instance may contain several frame stacks.
        // Preserve its initial-volume selection inside the provider.
        anyhow::ensure!(
            entry.mr_stack().is_some(),
            "selected instance identifies multiple acquisitions"
        );
        #[cfg(not(target_arch = "wasm32"))]
        let _permit = super::super::pressure::unmeasured()?;
        return load_disk_series(ritk_io::scan_dicom_path_with_budget(path, disk_budget())?);
    }
    load_volume_from_series_info(entry)
}
