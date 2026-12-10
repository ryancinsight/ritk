//! Flat, per-file DICOM anonymization and export.

use std::fs;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Result};
use ritk_dicom::dataset::DicomFile;

use super::{anonymize_object, verify, AnonymizeError, AnonymizeOptions, PixelCleaningError};
use crate::format::dicom::export_source::{numbered_instance_path, read_source, Source};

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
    /// One-based counted input ordinal and identifier-free reason for each failure.
    pub errors: Vec<(usize, String)>,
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
/// [`AnonymizeStats::errors`] and logged at `WARN` level. Both identify the input
/// by its one-based ordinal among counted files. This ordinal is independent of the numbered destination filename.
///
/// # Errors
/// Returns an error if a directory cannot be prepared for export or both
/// paths refer to the same directory. Per-file errors are reported in the stats.
pub fn anonymize_dicom_directory(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<AnonymizeStats> {
    anonymize_dicom_directory_with_source_paths(input_dir, output_dir, options, |_, _| {})
}

/// Run the flat directory export and provide the source path of each failed file
/// to the callback alongside its one-based ordinal in [`AnonymizeStats::errors`].
/// The callback receives identifying data and controls how it is handled.
///
/// # Errors
/// Directory setup errors are returned as in [`anonymize_dicom_directory`].
pub fn anonymize_dicom_directory_with_source_paths(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
    mut on_failed_source: impl FnMut(usize, &Path),
) -> Result<AnonymizeStats> {
    let input_dir = input_dir.as_ref();
    let output_dir = output_dir.as_ref();
    let mut entries: Vec<PathBuf> = fs::read_dir(input_dir)
        .map_err(|_| anyhow!("Failed to read input directory"))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect();
    entries.sort_unstable();

    fs::create_dir_all(output_dir).map_err(|_| anyhow!("Failed to create output directory"))?;
    let same_directory = same_file::is_same_file(input_dir, output_dir)
        .map_err(|_| anyhow!("Failed to compare input and output directories"))?;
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

    for input_path in entries {
        let result = match read_source(&input_path) {
            Source::NotDicom => continue,
            Source::Unreadable(_) => Err("DICOM file could not be read".to_owned()),
            Source::Index => Err("DICOMDIR is unsupported in flat export".to_owned()),
            Source::Instance(object) => anonymize_object(*object, options)
                .map_err(|error| {
                    // Only these typed errors contain exclusively tags, depths, or fixed text.
                    if let Some(pixel) = error.downcast_ref::<PixelCleaningError>() {
                        pixel.to_string()
                    } else if let Some(header) = error.downcast_ref::<AnonymizeError>() {
                        header.to_string()
                    } else {
                        "DICOM anonymization failed".to_owned()
                    }
                })
                .and_then(|(object, _)| {
                    write_numbered_instance(&object, output_dir, &mut ordinal)
                        .map_err(str::to_owned)
                }),
        };
        stats.file_count += 1;

        match result {
            Ok(()) => stats.success_count += 1,
            Err(error) => {
                let input_ordinal = stats.file_count;
                tracing::warn!(input_ordinal, error = %error, "anonymization failed");
                stats.error_count += 1;
                stats.errors.push((input_ordinal, error));
                on_failed_source(input_ordinal, &input_path);
            }
        }
    }

    Ok(stats)
}

/// Encode once, then claim the next available number without a check/write race.
fn write_numbered_instance(
    object: &DicomFile,
    output_dir: &Path,
    ordinal: &mut usize,
) -> Result<(), &'static str> {
    let mut temporary = tempfile::NamedTempFile::new_in(output_dir)
        .map_err(|_| "Failed to create temporary anonymized DICOM file")?;
    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        object
            .write_all(&mut writer)
            .map_err(|_| "Failed to encode anonymized DICOM")?;
        writer
            .flush()
            .map_err(|_| "Failed to write anonymized DICOM")?;
    }

    loop {
        *ordinal = ordinal
            .checked_add(1)
            .ok_or("DICOM export numbering exhausted")?;
        let target = numbered_instance_path(output_dir, *ordinal);
        match temporary.persist_noclobber(&target) {
            Ok(_) => return Ok(()),
            Err(error)
                if error.error.kind() == ErrorKind::AlreadyExists
                    || fs::symlink_metadata(&target).is_ok() =>
            {
                temporary = error.file;
            }
            Err(_) => return Err("Failed to publish anonymized DICOM"),
        }
    }
}

/// Anonymize the files directly in a directory and verify every exported file.
///
/// Runs `anonymize_dicom_directory` and then a cross-file export gate
/// (`verify::ensure_dicom_directory_clean`) that asserts one Study/Series UID
/// set, unique SOPInstanceUIDs, and clean per-file metadata across the output
/// directory.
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
    let stats = anonymize_dicom_directory(&input_dir, &output_dir, options)?;
    verify::ensure_dicom_directory_clean(&output_dir, verify_options)?;
    Ok(stats)
}
