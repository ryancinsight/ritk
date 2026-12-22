//! NIfTI volume loading into LoadedVolume.

use anyhow::{Context, Result};
use std::path::Path;
use tracing::info;

use crate::LoadedVolume;

use super::convert::volume_from_image_no_meta;

/// Load a NIfTI volume from `path` (`.nii` or `.nii.gz`) into a [`LoadedVolume`].
///
/// # Algorithm
/// 1. Checks the active spatial forms before decoding the same bytes.
/// 2. Preserves shape, spacing, origin, and direction from the Coeus image.
/// 3. Transfers pixel ownership into the viewer volume.
///
/// NIfTI files carry no patient metadata; all optional DICOM fields are
/// left as `None`.
///
/// # Errors
/// Propagates any error returned by `ritk_io`.
pub fn load_nifti_volume<P: AsRef<Path>>(path: P) -> Result<LoadedVolume> {
    let path = path.as_ref();
    info!(path = %path.display(), "loading NIfTI volume");

    let document = ritk_nifti::NiftiDocument::read(path).context("read NIfTI document")?;
    decode(document, path)
}

/// Preserve a single byte snapshot across qualification and pixel loading.
pub(super) fn decode(document: ritk_nifti::NiftiDocument, path: &Path) -> Result<LoadedVolume> {
    use ritk_nifti::SpatialFormRelation;
    anyhow::ensure!(
        !matches!(
            document.header().spatial_forms,
            SpatialFormRelation::None | SpatialFormRelation::HandednessConflict
        ),
        "NIfTI patient orientation is missing or conflicting"
    );
    let image = ritk_io::read_nifti_from_bytes_native(
        document.uncompressed_bytes(),
        &coeus_core::SequentialBackend,
    )?;
    volume_from_image_no_meta(image, path.to_path_buf())
}
