//! Multi-series discovery over a browser-selected collection of Part 10 instances.

use super::{
    image_series_uid, is_dicomdir, parse_bytes_with_budget, DicomReadBudget, DicomSeriesInfo,
    NativeBackend, SeriesScan,
};
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Discover all image series in a bounded in-memory selection, ordered by UID.
/// Each returned scan retains exactly its own admitted Part 10 instances.
pub fn scan_dicom_part10_catalog(files: &[(&str, &[u8])]) -> Result<Vec<DicomSeriesInfo>> {
    scan_catalog(files.iter().copied())
}

/// Discover image series and take ownership of their encoded buffers.
///
/// Use this entry point when an input provider transfers selected files to the
/// caller. Each admitted buffer is moved into its series without copying. As
/// with [`scan_dicom_part10_catalog`], filenames are diagnostic labels, the
/// catalog is ordered by series UID and a DICOMDIR does not establish membership.
///
/// # Errors
///
/// Rejects oversized selections, malformed instances and selections without
/// image series.
pub fn scan_owned_dicom_part10_catalog(
    files: impl IntoIterator<Item = (String, Box<[u8]>), IntoIter: ExactSizeIterator>,
) -> Result<Vec<DicomSeriesInfo>> {
    scan_catalog(files.into_iter())
}

fn scan_catalog<N, B>(files: impl ExactSizeIterator<Item = (N, B)>) -> Result<Vec<DicomSeriesInfo>>
where
    N: AsRef<Path> + Into<PathBuf>,
    B: AsRef<[u8]> + Into<Vec<u8>>,
{
    let budget = DicomReadBudget::DEFAULT;
    let parser_budget = budget.parser();
    budget.checked_instances(files.len())?;
    let mut series = BTreeMap::<_, SeriesScan>::new();
    let mut retained = 0usize;
    for (name, bytes) in files {
        if is_dicomdir(name.as_ref()) {
            continue; // The selected files themselves establish membership.
        }
        let payload = bytes.as_ref();
        retained = retained
            .checked_add(payload.len())
            .context("study size overflow")?;
        budget.checked_retained_bytes(retained)?;
        let object = parse_bytes_with_budget::<NativeBackend>(payload, &parser_budget)
            .context("failed to parse DICOM byte payload")?;
        if let Some(uid) = image_series_uid(&object)? {
            series
                .entry(uid)
                .or_default()
                .push_image(uid, &object, name.into(), bytes, &budget)?;
        }
    }
    if series.is_empty() {
        bail!("select the DICOM image instances for this study");
    }
    series
        .into_values()
        .map(|scan| scan.finish(PathBuf::from("dropped://series")))
        .collect()
}
