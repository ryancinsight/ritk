//! Strict and compatible named in-memory series admission.

use super::{
    import_instance, is_dicomdir, parse_bytes_with_budget, DicomReadBudget, DicomSeriesInfo,
    DicomSourceFraming, NativeBackend, SeriesScan,
};
use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Scan named Part 10 payloads as one image series without writing files.
///
/// Names are diagnostic identities, never filesystem paths to open.
///
/// # Errors
/// Rejects empty, malformed, unidentified, or mixed-series inputs. A pathless
/// DICOMDIR cannot resolve filesystem references and is rejected.
pub fn scan_dicom_part10_bytes(files: &[(&str, &[u8])]) -> Result<DicomSeriesInfo> {
    scan_dicom_part10_bytes_with_budget(files, &DicomReadBudget::DEFAULT)
}

/// Scan named Part 10 payloads using an explicit parser resource budget.
pub fn scan_dicom_part10_bytes_with_budget(
    files: &[(&str, &[u8])],
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    scan_named(
        files
            .iter()
            .map(|&(name, bytes)| (name, Cow::Borrowed(bytes))),
        budget,
        false,
    )
}

/// Transfer verified, named Part 10 payloads into the strict scanner without
/// copying a second batch of retained inputs. Names never resolve to disk.
/// # Errors
/// Rejects invalid, excessive, mixed or unidentified inputs.
pub fn scan_dicom_part10_owned_with_budget(
    files: Vec<(String, Vec<u8>)>,
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    scan_named(
        files
            .into_iter()
            .map(|(name, bytes)| (name, Cow::Owned(bytes))),
        budget,
        false,
    )
}

/// Scan a named byte batch for viewer import, including native datasets.
/// The original strict Part 10 APIs remain separate.
///
/// # Errors
/// Returns the same series/geometry errors as the strict scan, or native
/// encoding and identity recovery errors.
pub fn scan_dicom_import_bytes(files: &[(&str, &[u8])]) -> Result<DicomSeriesInfo> {
    scan_dicom_import_bytes_with_budget(files, &DicomReadBudget::DEFAULT)
}

/// Scan compatible byte payloads under explicit resource ceilings.
///
/// # Errors
/// Returns admission, series identity or resource-budget failures.
pub fn scan_dicom_import_bytes_with_budget(
    files: &[(&str, &[u8])],
    budget: &DicomReadBudget,
) -> Result<DicomSeriesInfo> {
    scan_named(
        files
            .iter()
            .map(|&(name, bytes)| (name, Cow::Borrowed(bytes))),
        budget,
        true,
    )
}

fn scan_named<'a, N: AsRef<str>>(
    files: impl ExactSizeIterator<Item = (N, Cow<'a, [u8]>)>,
    budget: &DicomReadBudget,
    compatible: bool,
) -> Result<DicomSeriesInfo> {
    budget.checked_instances(files.len())?;
    let mut accumulator = SeriesScan::default();
    let parser_budget = budget.parser();
    for (name, bytes) in files {
        let name = name.as_ref();
        if is_dicomdir(Path::new(name)) {
            bail!("pathless DICOMDIR references cannot be resolved");
        }
        // Preserve the backend rejection chain before either path copies the input.
        parser_budget
            .checked_bytes(
                u64::try_from(bytes.len()).context("DICOM payload length overflow")?,
                "DICOM encoded input",
            )
            .context("DICOM input exceeds parse budget")?;
        budget.checked_retained_bytes(bytes.len())?;
        let (object, retained, framing) = if compatible {
            let imported = import_instance(bytes.into_owned(), &parser_budget)
                .context("failed to admit DICOM byte payload")?;
            (imported.object, imported.bytes, imported.framing)
        } else {
            let object = parse_bytes_with_budget::<NativeBackend>(&bytes, &parser_budget)
                .context("failed to parse DICOM byte payload")?;
            (
                object,
                bytes.into_owned(),
                DicomSourceFraming::OriginalPart10,
            )
        };
        accumulator.push(
            &object,
            PathBuf::from(format!("dropped://{name}")),
            retained,
            None,
            budget,
            framing,
        )?;
    }
    accumulator.finish(PathBuf::from("dropped://series"))
}
