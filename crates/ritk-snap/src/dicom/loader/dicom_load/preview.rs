//! Single-instance previews under a separate decoded byte ceiling.
use super::{load_standalone, loaded_volume_from_decoded_series, LoadedVolume, StandaloneCt};
use anyhow::{Context, Result};
use ritk_io::decode_dicom_series;
#[cfg(not(target_arch = "wasm32"))]
use ritk_io::scan_dicom_files_with_budget;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

const SERIES_PREVIEW_DECODED_BYTE_BUDGET: usize = 64 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_volume_from_dicom_instance(path: &Path) -> Result<LoadedVolume> {
    let paths = [path.to_path_buf()];
    load_preview(
        |budget| scan_dicom_files_with_budget(&paths, budget),
        |budget| StandaloneCt::open(path, budget),
    )
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn load_volume_from_preview_bytes(name: &str, bytes: &[u8]) -> Result<LoadedVolume> {
    load_preview(
        |budget| ritk_io::scan_dicom_import_bytes_with_budget(&[(name, bytes)], budget),
        |budget| super::super::standalone_bytes(name, bytes, budget),
    )
}

fn load_preview(
    scan: impl FnOnce(&ritk_io::DicomReadBudget) -> Result<ritk_io::ScannedDicomSeries>,
    fallback: impl FnOnce(ritk_io::DicomReadBudget) -> Result<StandaloneCt>,
) -> Result<LoadedVolume> {
    let budget = preview_budget()?;
    let series = match scan(&budget) {
        Ok(series) => series,
        Err(e) => {
            return load_standalone(
                fallback(budget)
                    .map_err(|_| e)
                    .context("scan DICOM preview instance")?,
            )
        }
    };
    let mosaic = super::super::mosaic::inspect(&series);
    let decoded = decode_dicom_series(series, &budget).context("decode DICOM preview instance")?;
    mosaic.process(loaded_volume_from_decoded_series(decoded)?, &budget)
}

pub(crate) fn preview_budget() -> Result<ritk_io::DicomReadBudget> {
    ritk_io::DicomReadBudget::try_new(
        ritk_io::DicomReadBudget::DEFAULT.parser(),
        SERIES_PREVIEW_DECODED_BYTE_BUDGET,
        SERIES_PREVIEW_DECODED_BYTE_BUDGET,
    )
}
