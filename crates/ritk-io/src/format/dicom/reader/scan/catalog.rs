//! Multi-series discovery over a browser-selected collection of Part 10 instances.

use super::{
    image_series_uid, import_instance, is_dicomdir, parse_bytes_with_budget, DicomReadBudget,
    DicomSeriesInfo, DicomSourceFraming, NativeBackend, SeriesScan,
};
use crate::format::dicom::reader::detection::is_likely_dicom_input_bytes;
use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Discover all image series in a bounded in-memory selection, ordered by UID.
/// Each returned scan retains exactly its own admitted Part 10 instances.
pub fn scan_dicom_part10_catalog(files: &[(&str, &[u8])]) -> Result<Vec<DicomSeriesInfo>> {
    scan_catalog(
        files
            .iter()
            .map(|&(name, bytes)| (name, Cow::Borrowed(bytes))),
        &DicomReadBudget::DEFAULT,
        false,
    )
}

/// Discover a catalog by moving each admitted file's validated Part 10 allocation
/// into its series. Uses the same admission rules and budgets as the borrowed scanner.
/// Boxed inputs prevent retained storage from exceeding the checked payload lengths
/// through spare vector capacity.
///
/// # Errors
///
/// Rejects invalid instances, oversized selections, and selections without images.
pub fn scan_dicom_part10_catalog_owned(
    files: impl IntoIterator<Item = (String, Box<[u8]>), IntoIter: ExactSizeIterator>,
) -> Result<Vec<DicomSeriesInfo>> {
    scan_catalog(
        files
            .into_iter()
            .map(|(name, bytes)| (name, Cow::Owned(bytes.into_vec()))),
        &DicomReadBudget::DEFAULT,
        false,
    )
}

/// Discover an owned viewer-import catalog with native recovery enabled.
///
/// Existing framed bytes are admitted without another retained allocation.
/// Bare native data retains the original encoded dataset in a reconstructed
/// in-memory envelope; source framing is recorded on each slice.
///
/// # Errors
/// Returns invalid payload, ambiguous native encoding, geometry, identity,
/// or resource-budget failures. Unrelated sidecars are skipped after accounting
/// for their selected byte lengths and file counts; likely DICOM candidates
/// still require successful validation.
pub fn scan_dicom_import_catalog_owned(
    files: impl IntoIterator<Item = (String, Box<[u8]>), IntoIter: ExactSizeIterator>,
) -> Result<Vec<DicomSeriesInfo>> {
    scan_catalog(
        files
            .into_iter()
            .map(|(name, bytes)| (name, Cow::Owned(bytes.into_vec()))),
        &DicomReadBudget::DEFAULT,
        true,
    )
}

fn scan_catalog<'a, N: AsRef<str>>(
    files: impl ExactSizeIterator<Item = (N, Cow<'a, [u8]>)>,
    budget: &DicomReadBudget,
    compatible: bool,
) -> Result<Vec<DicomSeriesInfo>> {
    budget.checked_instances(files.len())?;
    let mut series = std::collections::BTreeMap::<_, SeriesScan>::new();
    let mut retained = 0usize;
    let mut admitted = Vec::new();
    for (index, (name, bytes)) in files.enumerate() {
        budget.checked_instances(index.saturating_add(1))?;
        let name = name.as_ref();
        if is_dicomdir(Path::new(name)) {
            continue; // The selected files themselves establish membership.
        }
        let raw_len = bytes.len();
        retained = retained
            .checked_add(raw_len)
            .context("study size overflow")?;
        budget.checked_retained_bytes(retained)?;
        if compatible && !is_likely_dicom_input_bytes(name, &bytes) {
            continue; // Unrelated sidecar in a browser folder selection.
        }
        admitted.push((PathBuf::from(name), bytes));
    }
    let (groups, mut labels) =
        crate::format::dicom::series::mr_groups(admitted.iter().map(|(_, b)| b.as_ref()), budget)?;
    for ((name, bytes), group) in admitted.into_iter().zip(groups) {
        let raw_len = bytes.len();
        let (object, encoded, framing) = if compatible {
            let imported = import_instance(bytes.into_owned(), &budget.parser())
                .context("failed to admit DICOM byte payload")?;
            (imported.object, imported.bytes, imported.framing)
        } else {
            let object = parse_bytes_with_budget::<NativeBackend>(&bytes, &budget.parser())
                .context("failed to parse DICOM byte payload")?;
            (
                object,
                bytes.into_owned().into(),
                DicomSourceFraming::OriginalPart10,
            )
        };
        retained = retained
            .checked_add(encoded.len().saturating_sub(raw_len))
            .context("reconstructed study size overflow")?;
        budget.checked_retained_bytes(retained)?;
        if let Some(uid) = image_series_uid(&object)? {
            series
                .entry((uid, group))
                .or_default()
                .push(object, name, encoded, None, budget, framing)?;
        }
    }
    if series.is_empty() {
        bail!("select the DICOM image instances for this study");
    }
    series
        .into_iter()
        .map(|((_, group), scan)| {
            let mut selected = scan.finish(PathBuf::from("dropped://series"))?;
            selected.metadata.classic_mr_group = labels.remove(&group);
            Ok(selected)
        })
        .collect()
}

#[test]
fn candidate_count_is_checked_even_when_iterator_underreports_and_indices_are_skipped() -> Result<()>
{
    struct Underreported<I>(I);
    impl<I: Iterator> Iterator for Underreported<I> {
        type Item = I::Item;
        fn next(&mut self) -> Option<Self::Item> {
            self.0.next()
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            (0, Some(0))
        }
    }
    impl<I: Iterator> ExactSizeIterator for Underreported<I> {}

    let one =
        DicomReadBudget::try_new_with_max_instances(DicomReadBudget::DEFAULT.parser(), 1, 1, 1)?;
    // Only index filenames are offered: their contents are never parsed.
    let index = || ("DICOMDIR", Cow::Borrowed(&[][..]));
    let error = scan_catalog(Underreported([index(), index()].into_iter()), &one, false)
        .expect_err("reject the second candidate before skipping its filename");
    assert!(error
        .to_string()
        .contains("candidate instance count 2 exceeds budget 1"));
    Ok(())
}
