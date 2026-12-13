//! Multi-series discovery over a browser-selected collection of Part 10 instances.

use super::{
    image_series_uid, is_dicomdir, parse_bytes_with_budget, DicomReadBudget, DicomSeriesInfo,
    DicomSourceFraming, NativeBackend, SeriesScan,
};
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
    )
}

fn scan_catalog<'a, N: AsRef<str>>(
    files: impl ExactSizeIterator<Item = (N, Cow<'a, [u8]>)>,
    budget: &DicomReadBudget,
) -> Result<Vec<DicomSeriesInfo>> {
    budget.checked_instances(files.len())?;
    let mut series = std::collections::BTreeMap::<_, SeriesScan>::new();
    let mut retained = 0usize;
    for (index, (name, bytes)) in files.enumerate() {
        budget.checked_instances(index.saturating_add(1))?;
        let name = name.as_ref();
        if is_dicomdir(Path::new(name)) {
            continue; // The selected files themselves establish membership.
        }
        retained = retained
            .checked_add(bytes.len())
            .context("study size overflow")?;
        budget.checked_retained_bytes(retained)?;
        let object = parse_bytes_with_budget::<NativeBackend>(&bytes, &budget.parser())
            .context("failed to parse DICOM byte payload")?;
        if let Some(uid) = image_series_uid(&object)? {
            series.entry(uid).or_default().push(
                &object,
                PathBuf::from(name),
                bytes.into_owned(),
                None,
                budget,
                DicomSourceFraming::OriginalPart10,
            )?;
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
    let error = scan_catalog(Underreported([index(), index()].into_iter()), &one)
        .expect_err("reject the second candidate before skipping its filename");
    assert!(error
        .to_string()
        .contains("candidate instance count 2 exceeds budget 1"));
    Ok(())
}
