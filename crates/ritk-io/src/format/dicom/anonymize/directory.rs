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

/// One failed file of a directory run, identified without naming it.
///
/// Source file names routinely carry patient identifiers, so a record
/// names the file only by its one-based ordinal among the run's counted
/// files and its size in bytes — enough to locate the file in the source
/// folder's sorted listing without repeating the name. The message is
/// scrubbed of the source path and file name for the same reason.
#[derive(Debug, Clone)]
pub struct AnonymizeErrorRecord {
    /// One-based position of the file among the run's counted files, in
    /// source-path order.
    pub ordinal: usize,
    /// Size of the source file in bytes, or 0 when it could not be read.
    pub source_size: u64,
    /// What went wrong, with the source path and file name removed.
    pub message: String,
}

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
    /// Per-file error records for failed files, identifying each file by
    /// ordinal and size only — never by its source path or name.
    pub errors: Vec<AnonymizeErrorRecord>,
}

/// Remove the source path and file name from an error message.
///
/// Error chains quote the paths they worked on; a source path can carry
/// patient identifiers in its file name, so neither the full path nor the
/// bare file name may reach the run's diagnostics.
fn scrub_source_path(message: String, path: &Path) -> String {
    let mut message = message.replace(&path.to_string_lossy().into_owned(), "<source file>");
    if let Some(name) = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
    {
        message = message.replace(name, "<source file>");
    }
    message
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
/// identify the file by ordinal and size only: source paths and file names
/// can contain patient identifiers and are never recorded or logged.
///
/// # Errors
/// Returns an error if a directory cannot be prepared for export or both
/// paths refer to the same directory. Per-file errors are reported in the stats.
pub fn anonymize_dicom_directory(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<AnonymizeStats> {
    Ok(anonymize_directory_run(input_dir, output_dir, options)?.0)
}

/// The directory pass, also returning the paths it wrote so a failed
/// verification gate can remove exactly the run's own files.
fn anonymize_directory_run(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<(AnonymizeStats, Vec<PathBuf>)> {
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
                written.push(target);
            }
            Err(error) => {
                let message = scrub_source_path(format!("{error:#}"), &input_path);
                tracing::warn!(
                    ordinal = stats.file_count,
                    error = %message,
                    "anonymization failed"
                );
                stats.error_count += 1;
                stats.errors.push(AnonymizeErrorRecord {
                    ordinal: stats.file_count,
                    source_size: fs::metadata(&input_path)
                        .map(|meta| meta.len())
                        .unwrap_or(0),
                    message,
                });
            }
        }
    }

    Ok((stats, written))
}

/// Encode once, then claim the next available number without a check/write
/// race. Returns the published path.
fn write_numbered_instance(
    object: &DicomFile,
    output_dir: &Path,
    ordinal: &mut usize,
) -> Result<PathBuf> {
    let mut temporary = tempfile::NamedTempFile::new_in(output_dir)
        .context("Failed to create temporary anonymized DICOM file")?;
    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        object
            .write_all(&mut writer)
            .context("Failed to encode anonymized DICOM")?;
        writer.flush().context("Failed to write anonymized DICOM")?;
    }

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
/// directory. When the gate fails, the files this run wrote are removed
/// first — a rejected export does not stay on disk — while files the run
/// did not write are left alone.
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
    let (stats, written) = anonymize_directory_run(&input_dir, &output_dir, options)?;
    if let Err(error) = verify::ensure_dicom_directory_clean(&output_dir, verify_options) {
        remove_written(&written);
        return Err(error);
    }
    Ok(stats)
}
