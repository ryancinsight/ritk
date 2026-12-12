//! Flat, per-file DICOM anonymization and export.

use std::fs;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Result};
use ritk_dicom::dataset::DicomFile;

use super::{anonymize_object, verify, AnonymizeError, AnonymizeOptions, PixelCleaningError};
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
    anonymize_directory_run(
        input_dir,
        output_dir,
        options,
        None,
        None::<fn(usize, &Path)>,
    )
}

/// Provide the source path of each failed file to the callback alongside
/// its one-based ordinal in [`AnonymizeStats::errors`]. The callback
/// receives identifying data. Keep paths out of ordinary diagnostics.
///
/// # Errors
/// Directory setup errors are returned as in [`anonymize_dicom_directory`].
pub fn anonymize_dicom_directory_with_source_paths(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
    on_failed_source: impl FnMut(usize, &Path),
) -> Result<AnonymizeStats> {
    anonymize_directory_run(input_dir, output_dir, options, None, Some(on_failed_source))
}

/// Only verified exports retain claimed output paths for rollback. The
/// input counter advances once per counted file, irrespective of destination
/// collisions, uncounted sidecars or whether the instance is published.
fn anonymize_directory_run(
    input_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    options: &AnonymizeOptions,
    gate: Option<&verify::VerifyOptions>,
    mut on_failed_source: Option<impl FnMut(usize, &Path)>,
) -> Result<AnonymizeStats> {
    let input_dir = input_dir.as_ref();
    let output_dir = output_dir.as_ref();
    let entries =
        ordered_files(input_dir).map_err(|_| anyhow!("Failed to read input directory"))?;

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
    let mut written: Vec<PathBuf> = Vec::new();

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
            Ok(target) => {
                stats.success_count += 1;
                if gate.is_some() {
                    written.push(target);
                }
            }
            Err(error) => {
                let input_ordinal = stats.file_count;
                tracing::warn!(input_ordinal, error = %error, "anonymization failed");
                stats.error_count += 1;
                stats.errors.push((input_ordinal, error));
                if let Some(report) = &mut on_failed_source {
                    report(input_ordinal, &input_path);
                }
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

/// Use the same deterministic order for input and verification ordinals.
/// A directory enumeration error must not silently shift later positions.
pub(super) fn ordered_files(directory: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.metadata()?.is_file() {
            paths.push(path);
        }
    }
    paths.sort_unstable();
    Ok(paths)
}

pub(super) fn stage_instance(
    object: &DicomFile,
    output_dir: &Path,
) -> Result<tempfile::NamedTempFile, &'static str> {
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

    Ok(temporary)
}

/// Encode once, then claim the next available number without a check/write
/// race. Returns the published path.
fn write_numbered_instance(
    object: &DicomFile,
    output_dir: &Path,
    ordinal: &mut usize,
) -> Result<PathBuf, &'static str> {
    let mut temporary = stage_instance(object, output_dir)?;

    loop {
        *ordinal = ordinal
            .checked_add(1)
            .ok_or("DICOM export numbering exhausted")?;
        let target = numbered_instance_path(output_dir, *ordinal);
        match temporary.persist_noclobber(&target) {
            Ok(_) => return Ok(target),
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
    anonymize_directory_run(
        input_dir,
        output_dir,
        options,
        Some(verify_options),
        None::<fn(usize, &Path)>,
    )
}
