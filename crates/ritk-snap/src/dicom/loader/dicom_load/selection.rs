//! Revalidate disk catalog selections before decoding.
use super::super::enhanced_mr;
use super::{load_standalone, load_volume_from_scanned_series, LoadedVolume, Result, StandaloneCt};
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
    if info.series_instance_uid().is_empty() {
        let [path] = info.file_paths.as_slice() else {
            anyhow::bail!("standalone CT requires one file")
        };
        let mut volume =
            load_standalone(StandaloneCt::open(path, ritk_io::DicomReadBudget::DEFAULT)?)?;
        volume.source = Some(path.clone());
        return Ok(volume);
    }
    let mut scanned = ritk_io::scan_dicom_files(&info.file_paths)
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
        enhanced_mr::load(&scanned, stack)?
    } else {
        if info.modality() == "MR" {
            scanned.metadata.classic_mr_group = info.stack_qualifier().map(str::to_owned);
        }
        load_volume_from_scanned_series(scanned)?
    };
    volume.source = info.file_paths.first().cloned();
    Ok(volume)
}
