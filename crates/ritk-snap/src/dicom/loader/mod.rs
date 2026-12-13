//! Volume loading from DICOM folders and NIfTI files.
//!
//! # Functions
//!
//! - [`load_dicom_volume`] — load a DICOM series folder into a [`LoadedVolume`].
//! - [`load_nifti_volume`] — load a NIfTI `.nii` / `.nii.gz` file.
//! - [`load_volume_from_path`] — auto-detect format and dispatch to the above.
//! - [`load_volume_from_series_uid`] — open one explicitly selected DICOM acquisition.
//! - [`load_volume_from_bytes`] — load a pathless in-memory medical file payload.
//! - [`scan_folder_for_series`] — walk a directory tree and return a `SeriesTree`.
//!
//! # Backend
//!
//! All image decoding uses Coeus `SequentialBackend`; the sole allocation at
//! this boundary transfers native pixel ownership into the format-erased
//! [`LoadedVolume`] consumed by the viewer.
//!
//! # Data layout
//!
//! Loaded pixel data is stored in row-major `[depth, rows, cols]` order,
//! matching the RITK tensor convention established in `ritk-io`.
//! Spacing is `[dz, dy, dx]` mm/voxel; origin and direction follow the
//! physical coordinate system of the source format.

use std::path::{Path, PathBuf};

use crate::LoadedVolume;
use anyhow::{Context, Result};

mod bytes;
mod convert;
mod dicom_load;
pub(crate) mod initial;
mod nifti_load;
mod scan;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use dicom_load::load_volume_from_dicom_instance;
pub(crate) use dicom_load::load_volume_from_series_info;
pub use dicom_load::{load_dicom_volume, load_volume_from_scanned_series};
#[cfg(target_arch = "wasm32")]
pub(crate) use dicom_load::{load_volume_from_borrowed_series, load_volume_from_preview_bytes};
pub use nifti_load::load_nifti_volume;
pub use scan::scan_folder_for_series;

/// Load one explicitly selected DICOM acquisition from a path.
///
/// `path` may be a DICOM directory, a `DICOMDIR`, or a DICOM instance whose
/// parent contains the acquisition. The directory is discovered first and the
/// requested SeriesInstanceUID is then loaded through the exact member list
/// returned by discovery. No arbitrary series is chosen when the path contains
/// more than one acquisition.
///
/// # Examples
/// ```no_run
/// let volume = ritk_snap::dicom::loader::load_volume_from_series_uid(
///     "study",
///     "2.25.20260905001",
/// )?;
/// assert_eq!(volume.channels, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// # Errors
/// Returns an error when the path cannot be discovered, the UID is not present,
/// the UID identifies more than one echo, phase, or acquisition stack, the
/// selected members change during the re-scan, or pixel decoding fails.
pub fn load_volume_from_series_uid<P: AsRef<Path>>(
    path: P,
    series_uid: &str,
) -> Result<LoadedVolume> {
    validate_series_uid(series_uid)?;
    let path = path.as_ref();
    let tree = scan_folder_for_series(path)
        .with_context(|| format!("discover DICOM series beneath '{}'", path.display()))?;
    let mut matched = tree
        .iter_series()
        .filter(|entry| entry.acquisition.series_instance_uid() == series_uid);
    let info = matched
        .next()
        .map(|entry| std::sync::Arc::clone(&entry.acquisition))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "SeriesInstanceUID was not found in '{}': {}",
                path.display(),
                series_uid
            )
        })?;
    if matched.next().is_some() {
        anyhow::bail!(
            "SeriesInstanceUID {series_uid} identifies more than one echo, phase, or acquisition stack in '{}'",
            path.display()
        );
    }
    load_volume_from_series_info(&info)
}

pub(crate) fn validate_series_uid(series_uid: &str) -> Result<()> {
    let valid = !series_uid.is_empty()
        && series_uid.len() <= 64
        && series_uid.split('.').all(|component| {
            !component.is_empty()
                && component.bytes().all(|byte| byte.is_ascii_digit())
                && !(component.len() > 1 && component.starts_with('0'))
        });
    if valid {
        Ok(())
    } else {
        anyhow::bail!("invalid SeriesInstanceUID selection")
    }
}

/// Auto-detect the volume format from `path` and load accordingly.
///
/// | Condition | Dispatched to |
/// |------------------------------------------------------|-------------------------|
/// | `path` is a directory | [`load_dicom_volume`] |
/// | Extension is `.nii` or the path ends in `.nii.gz` | [`load_nifti_volume`] |
/// | Extension is `.mha` or `.mhd` | MetaImage (via ritk_io) |
/// | Extension is `.nrrd` | NRRD (via ritk_io) |
/// | Extension is `.mgh`, `.mgz`, or `.mgh.gz` | MGH (via ritk_io) |
/// | No extension / unknown extension | [`load_dicom_volume`] |
///
/// # Errors
///
/// Returns an error when the format is unsupported or when the underlying
/// loader fails.
pub fn load_volume_from_path<P: AsRef<Path>>(path: P) -> Result<LoadedVolume> {
    let path = path.as_ref();

    if crate::dicom::input_path::classify_dicom_input_path(path)
        .dicom_root()
        .is_some()
    {
        return load_dicom_volume(path);
    }

    if let Some(format) = crate::dicom::input_path::scalar_volume_format(path) {
        if format == ritk_io::ImageFormat::NIfTI {
            return load_nifti_volume(path);
        }
        let image = ritk_io::read_image_native(path)
            .with_context(|| format!("failed to read {} '{}'", format.as_str(), path.display()))?;
        return convert::volume_from_image_no_meta(image, path.to_path_buf());
    }

    // Fallback: treat as DICOM folder or single-file DICOM.
    load_dicom_volume(path)
}

/// Load a pathless in-memory medical payload.
///
/// Supports DICOM Part 10 payloads and NIfTI byte payloads identified by
/// `name_hint` (`.nii` / `.nii.gz`). DICOM payloads are scanned and then
/// dispatched through the RITK scalar or RGB multi-frame reader when the
/// object declares more than one frame.
pub fn load_volume_from_bytes(name_hint: &str, bytes: &[u8]) -> Result<LoadedVolume> {
    let name = name_hint.to_ascii_lowercase();

    if bytes::is_likely_dicom_bytes(name_hint, bytes) {
        return load_dicom_series_from_named_bytes(&[(name_hint.to_owned(), bytes)]);
    }

    if name.ends_with(".nii") || name.ends_with(".nii.gz") {
        let backend = coeus_core::SequentialBackend;
        let image = ritk_io::read_nifti_from_bytes_native(bytes, &backend)
            .with_context(|| format!("failed to read dropped NIfTI bytes '{}'", name_hint))?;
        return convert::volume_from_image_no_meta(image, PathBuf::from(name_hint));
    }

    anyhow::bail!(
        "unsupported dropped in-memory file '{}' (supported: DICOM, .nii, .nii.gz)",
        name_hint
    )
}

/// Load a DICOM series from a pathless dropped in-memory byte batch.
///
/// A single ungroupable CT can open in standalone mode. Multiple files
/// still require a valid common series identity.
/// Zero-disk implementation: the batch is scanned in-memory via
/// [`ritk_io::scan_dicom_part10_bytes`] and loaded via the RITK DICOM loader
/// boundary. Conventional series use `ritk_io::load_dicom_from_series`; a
/// single multi-frame object uses the RITK multi-frame reader so no frame is
/// silently reduced to frame zero. Pixel data is decoded from `part10_bytes`
/// stored in each slice's metadata — no temporary files are written to disk.
pub fn load_dicom_series_from_named_bytes(files: &[(String, &[u8])]) -> Result<LoadedVolume> {
    if files.is_empty() {
        anyhow::bail!("empty DICOM byte batch")
    }
    // Filter to DICOM-like payloads and build the scan input.
    let dicom_files: Vec<(&str, &[u8])> = files
        .iter()
        .filter(|(name, bytes)| bytes::is_likely_dicom_bytes(name, bytes))
        .map(|(name, bytes)| (name.as_str(), *bytes))
        .collect();
    if dicom_files.is_empty() {
        anyhow::bail!("no DICOM Part 10 payloads found in the dropped byte batch")
    }
    let series = match ritk_io::scan_dicom_part10_bytes(&dicom_files) {
        Ok(series) => series,
        Err(e) => {
            if let [(name, bytes)] = dicom_files.as_slice()
                && !name.eq_ignore_ascii_case("DICOMDIR")
                && let Ok(image) = standalone_bytes(name, bytes, ritk_io::DicomReadBudget::DEFAULT)
            {
                return dicom_load::load_standalone(image);
            }
            return Err(e).context("failed to scan dropped DICOM byte batch");
        }
    };
    dicom_load::load_volume_from_scanned_series(series)
}

/// Load a DICOM series from SCP-received `StoredInstance` values.
///
/// Zero-disk implementation: instances are scanned in-memory via
/// [`ritk_io::scan_dicom_instances`] and loaded via
/// [`ritk_io::load_dicom_from_series`], which decodes pixel data from
/// `part10_bytes` stored in each slice's metadata — no temporary files
/// are written to disk.
///
/// # Errors
///
/// Returns an error when:
/// - `instances` is empty.
/// - `scan_dicom_instances` fails to parse any instance.
/// - `load_dicom_from_series` fails to decode pixel data or reconstruct
///   the volume geometry.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_dicom_series_from_stored_instances(
    instances: &[ritk_io::StoredInstance],
) -> Result<LoadedVolume> {
    if instances.is_empty() {
        anyhow::bail!("no SCP-received DICOM instances to load");
    }
    let series = ritk_io::scan_dicom_instances(instances)
        .with_context(|| "failed to scan SCP-received DICOM instances")?;
    dicom_load::load_volume_from_scanned_series(series)
}

fn standalone_bytes(
    name: &str,
    bytes: &[u8],
    budget: ritk_io::DicomReadBudget,
) -> Result<ritk_io::format::dicom::StandaloneCt> {
    budget.checked_retained_bytes(bytes.len())?;
    anyhow::ensure!(
        ritk_io::format::dicom::StandaloneCt::is_candidate(bytes),
        "not a standalone CT candidate"
    );
    ritk_io::format::dicom::StandaloneCt::parse(Path::new(name), bytes.to_vec(), budget)
}
