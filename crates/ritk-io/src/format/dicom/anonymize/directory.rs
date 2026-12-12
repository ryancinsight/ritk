//! Flat, per-file DICOM anonymization and export.

use std::fs;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use ritk_dicom::dataset::DicomFile;

use super::{anonymize_object, verify, AnonymizeOptions};
use crate::format::dicom::export_source::{
    numbered_instance_path, read_source, remove_written, Source,
};

/// Cumulative statistics for a `anonymize_dicom_directory` run.
#[derive(Debug, Clone)]
pub struct AnonymizeStats {
    /// Number of files that opened as DICOM (a DICOMDIR among them), that
    /// carry the `DICM` prefix and did not open, or that could not be read
    /// at all.
    pub file_count: usize,
    /// Number of DICOM files successfully anonymized and written.
    pub success_count: usize,
    /// Number of counted files that could not be read, anonymized or
    /// written, or are a DICOMDIR.
    pub error_count: usize,
    /// Per-file error messages for failed files.
    pub errors: Vec<(PathBuf, String)>,
}

/// Anonymize the DICOM files directly in `input_dir`, writing to `output_dir`.
///
/// The destination and any missing parents are created as needed. Files are
/// processed in source-path order and exported as `000001.dcm`, `000002.dcm`,
/// and so on, skipping occupied names. New names contain only an ordinal and
/// the DICOM extension. Each export is encoded before its numbered name is
/// published, and publishing never replaces an existing destination entry.
///
/// Files read and found without the `DICM` prefix (at byte 0 or 128) are
/// skipped silently and not counted. A file that carries the prefix and does
/// not open, or that cannot be read at all, is counted as a per-file error.
/// A DICOMDIR is counted as a per-file error because this API does not export
/// the media file set. A parsed file that fails anonymization or writing is recorded in
/// [`AnonymizeStats::errors`] and logged at `WARN` level. Those diagnostics
/// include the source path and can contain patient identifiers.
///
/// # Errors
/// Returns an error if a directory cannot be prepared for export or both
/// paths refer to the same directory. Per-file errors are reported in the stats.
pub fn anonymize_dicom_directory(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<AnonymizeStats> {
    anonymize_directory_run(input_dir, output_dir, options, None)
}

/// Only the verified path retains a list of claimed numbers for rollback.
fn anonymize_directory_run(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
    gate: Option<&verify::VerifyOptions>,
) -> Result<AnonymizeStats> {
    let input_dir = input_dir.as_ref();
    let output_dir = output_dir.as_ref();
    let mut entries: Vec<PathBuf> = fs::read_dir(input_dir)
        .with_context(|| format!("Failed to read input directory {input_dir:?}"))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect();
    entries.sort_unstable();

    fs::create_dir_all(output_dir)
        .with_context(|| format!("Failed to create output directory {output_dir:?}"))?;
    let same_directory = same_file::is_same_file(input_dir, output_dir)
        .context("Failed to compare input and output directories")?;
    ensure!(
        !same_directory,
        "Input and output refer to the same directory"
    );

    let mut stats = AnonymizeStats {
        file_count: 0,
        success_count: 0,
        error_count: 0,
        errors: Vec::new(),
    };
    let mut ordinal = 0;
    let mut written: Vec<PathBuf> = Vec::new();

    for input_path in entries {
        let result = match read_source(&input_path) {
            Source::NotDicom => continue,
            Source::Unreadable(error) => Err(error.context("DICOM file could not be read")),
            Source::Index => Err(anyhow!(
                "DICOMDIR is unsupported in flat export; pass the directory containing the image instances"
            )),
            Source::Instance(object) => anonymize_object(*object, options).and_then(|(object, _)| {
                write_numbered_instance(&object, output_dir, &mut ordinal)
            }),
        };
        stats.file_count += 1;

        match result {
            Ok(target) => {
                stats.success_count += 1;
                if gate.is_some() {
                    written.push(target);
                }
            }
            Err(error) => {
                tracing::warn!(path = ?input_path, error = %error, "anonymization failed");
                stats.error_count += 1;
                stats.errors.push((input_path, format!("{error:#}")));
            }
        }
    }

    if let Some(gate) = gate
        && let Err(error) = verify::ensure_dicom_directory_clean(output_dir, gate)
    {
        let remaining = remove_written(&written);
        if !remaining.is_empty() {
            // Only generated output ordinals may appear in the cleanup context.
            let ordinals: Vec<_> = remaining.iter().filter_map(|p| p.file_stem()).collect();
            return Err(error.context(format!("Could not remove rejected outputs {ordinals:?}")));
        }
        return Err(error);
    }
    Ok(stats)
}

pub(super) fn stage_instance(
    object: &DicomFile,
    output_dir: &Path,
) -> Result<tempfile::NamedTempFile> {
    let mut temporary = tempfile::NamedTempFile::new_in(output_dir)
        .context("Failed to create temporary anonymized DICOM file")?;
    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        object
            .write_all(&mut writer)
            .context("Failed to encode anonymized DICOM")?;
        writer.flush().context("Failed to write anonymized DICOM")?;
    }

    Ok(temporary)
}

/// Encode once, then claim the next available number without a check/write
/// race. Returns the published path.
fn write_numbered_instance(
    object: &DicomFile,
    output_dir: &Path,
    ordinal: &mut usize,
) -> Result<PathBuf> {
    let mut temporary = stage_instance(object, output_dir)?;

    loop {
        *ordinal = ordinal
            .checked_add(1)
            .context("DICOM export numbering exhausted")?;
        let target = numbered_instance_path(output_dir, *ordinal);
        match temporary.persist_noclobber(&target) {
            Ok(_) => return Ok(target),
            Err(error)
                if error.error.kind() == ErrorKind::AlreadyExists
                    || fs::symlink_metadata(&target).is_ok() =>
            {
                temporary = error.file;
            }
            Err(error) => {
                return Err(error.error).with_context(|| format!("Failed to publish {target:?}"))
            }
        }
    }
}

/// Anonymize the files directly in a directory and verify every exported file.
///
/// Runs `anonymize_dicom_directory` and then a cross-file export gate
/// (`verify::ensure_dicom_directory_clean`) that asserts one Study/Series UID
/// set, unique SOPInstanceUIDs, and clean per-file metadata across the output
/// directory. A failed gate rolls back only the numbered paths claimed by
/// this call. Removal failures identify the affected output numbers.
///
/// # Errors
/// Returns an error when the directory pass fails or verification finds any
/// issue in any exported file.
pub fn anonymize_dicom_directory_verified(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
    verify_options: &verify::VerifyOptions,
) -> Result<AnonymizeStats> {
    anonymize_directory_run(input_dir, output_dir, options, Some(verify_options))
}
