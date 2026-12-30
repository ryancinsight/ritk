//! Transactional native reopen. Decode the verified bytes, not a second
//! filesystem read. A failed source leaves the caller's current state untouched.

use super::{RegisteredWorkspace, VolumeReference};
use crate::{
    session::{StudySource, ViewerSessionSnapshot},
    LoadedVolume,
};
use anyhow::{ensure, Context, Result};
use ritk_annotation::{LabelId, LabelImage};
use ritk_nifti::{NiftiDocument, SpatialFormRelation};
use ritk_spatial::{
    CartesianGridGeometry, ContinuousIndex, CoordinateMap, Direction, Point, Spacing,
};
use ritk_vtk::VtkPolyData;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

const MAX_ENCODED_BYTES: u64 = 1 << 30;

/// Fully reopened snapshot, with a single canonical label map and decoded
/// surfaces. All inputs are read-only; rendering and resampling are consumers.
pub struct OpenedWorkspace {
    snapshot: ViewerSessionSnapshot,
    primary: LoadedVolume,
    secondary: Vec<LoadedVolume>,
    labels: LabelImage,
    meshes: Vec<VtkPolyData>,
    grid: CartesianGridGeometry<3>,
    secondary_grids: Vec<CartesianGridGeometry<3>>,
}

impl OpenedWorkspace {
    pub fn snapshot(&self) -> &ViewerSessionSnapshot {
        &self.snapshot
    }
    pub fn primary(&self) -> &LoadedVolume {
        &self.primary
    }
    pub fn secondary(&self) -> &[LoadedVolume] {
        &self.secondary
    }
    pub fn labels(&self) -> &LabelImage {
        &self.labels
    }
    pub fn meshes(&self) -> &[VtkPolyData] {
        &self.meshes
    }

    /// Look up a canonical label at a secondary volume's voxel centre.
    ///
    /// The volume index follows [`Self::secondary`]. Voxel order is depth,
    /// row, column. Invalid source indices are errors. A valid voxel outside
    /// the primary label grid returns None, distinct from background ID zero.
    pub fn label_at_secondary_voxel(
        &self,
        index: usize,
        voxel: [usize; 3],
    ) -> Result<Option<LabelId>> {
        let volume = self
            .secondary
            .get(index)
            .context("secondary volume index out of bounds")?;
        ensure!(
            voxel.iter().zip(volume.shape).all(|(&i, n)| i < n),
            "secondary voxel outside source volume"
        );
        let reference = self
            .snapshot
            .registered_workspace
            .as_ref()
            .and_then(|graph| graph.secondary.get(index))
            .context("missing secondary volume reference")?;
        let point =
            self.secondary_grids[index].point(ContinuousIndex::new(voxel.map(|i| i as f64)));
        self.label_at_frame_mm(&reference.frame, point.to_array())
    }

    /// Query the canonical integer label at a physical point in any declared
    /// frame. Out-of-domain points are None, not a background label.
    pub fn label_at_frame_mm(&self, frame: &str, point: [f64; 3]) -> Result<Option<LabelId>> {
        let workspace = self
            .snapshot
            .registered_workspace
            .as_ref()
            .context("missing registered workspace")?;
        let reference = workspace.reference_point_mm(frame, point)?;
        let voxel = self.grid.index(&Point::new(reference)).to_array();
        ensure!(
            voxel.iter().all(|value| value.is_finite()),
            "non-finite label index"
        );
        let nearest = voxel.map(f64::round);
        if nearest
            .iter()
            .zip(self.primary.shape)
            .any(|(&v, n)| v < 0.0 || v >= n as f64)
        {
            return Ok(None);
        }
        Ok(Some(self.labels.label_at(nearest.map(|v| v as usize))))
    }
}

/// Reopen all assets from verified bytes, preserving their original grids.
/// Returns no partial workspace if any revision, frame, geometry, or codec
/// admission fails. Native filesystem only.
pub fn open_registered_workspace(path: &Path) -> Result<OpenedWorkspace> {
    let snapshot = crate::session::read_snapshot(path)?;
    let workspace = snapshot
        .registered_workspace
        .as_ref()
        .context("not a registered workspace")?;
    workspace.verify_paths(path)?;
    let primary = open_volume(&workspace.primary, path, false).context("opening primary volume")?;
    let secondary = workspace
        .secondary
        .iter()
        .map(|reference| {
            open_volume(reference, path, true)
                .with_context(|| format!("opening secondary frame {}", reference.frame))
        })
        .collect::<Result<Vec<_>>>()?;
    verify_shared_dicom_frames(workspace, &primary, &secondary)?;
    let label_bytes = workspace
        .labels
        .file
        .read_verified(path, MAX_ENCODED_BYTES)?;
    let label_doc = metric_nifti(&label_bytes)?;
    // Registered labels must be exact integer codes; no intensity scaling or
    // rounding of a floating label image is allowed at this boundary.
    ensure!(
        matches!(label_doc.header().datatype_code, 2 | 4 | 8 | 512 | 768),
        "registered label map requires integer stored labels"
    );
    let mut labels = crate::app::segmentation::nifti::read_document(&label_doc, &primary)?;
    labels.table = workspace.labels.table.clone();
    for id in labels.present_labels() {
        ensure!(
            id == LabelId::BACKGROUND || labels.table.get_label(id).is_some(),
            "canonical label ID {} has no definition",
            u32::from(id)
        );
    }
    let meshes = open_meshes(workspace, path)?;
    let secondary_grids = secondary.iter().map(grid).collect::<Result<Vec<_>>>()?;
    let grid = grid(&primary)?;
    Ok(OpenedWorkspace {
        snapshot,
        primary,
        secondary,
        labels,
        meshes,
        grid,
        secondary_grids,
    })
}

fn verify_shared_dicom_frames(
    workspace: &RegisteredWorkspace,
    primary: &LoadedVolume,
    secondary: &[LoadedVolume],
) -> Result<()> {
    let mut frames = std::collections::BTreeMap::new();
    for (reference, volume) in std::iter::once(&workspace.primary)
        .chain(&workspace.secondary)
        .zip(std::iter::once(primary).chain(secondary))
    {
        if let Some(metadata) = volume.metadata.as_deref() {
            let (_, uid) = metadata
                .common_spatial_reference()
                .context("missing or inconsistent DICOM patient frame identity")?;
            if let Some(previous) = frames.insert(reference.frame.as_str(), uid) {
                ensure!(
                    previous == uid,
                    "distinct DICOM frames cannot share frame ID {}",
                    reference.frame
                );
            }
        }
    }
    Ok(())
}

fn metric_nifti(bytes: &[u8]) -> Result<NiftiDocument> {
    let document = NiftiDocument::from_bytes(bytes)?;
    let header = document.header();
    ensure!(
        header.xyzt_units & 7 == 2,
        "NIfTI spatial units must explicitly declare millimetres"
    );
    ensure!(
        !matches!(
            header.spatial_forms,
            SpatialFormRelation::None | SpatialFormRelation::HandednessConflict
        ),
        "missing or conflicting NIfTI patient orientation"
    );
    ensure!(
        header.dimensions[0] == 3,
        "registered workspace needs one three-dimensional NIfTI volume"
    );
    Ok(document)
}

fn open_volume(
    reference: &VolumeReference,
    path: &Path,
    allow_classic_pet: bool,
) -> Result<LoadedVolume> {
    let volume = match &reference.source {
        StudySource::Path(source) => {
            let bytes = reference.revisions[0].read_verified(path, MAX_ENCODED_BYTES)?;
            let document = metric_nifti(&bytes)?;
            drop(bytes);
            let image = document.to_image_precise(&coeus_core::SequentialBackend)?;
            crate::dicom::loader::volume_from_image_no_meta(image, source.clone())?
        }
        StudySource::Dicom { series_uid, .. } => {
            open_dicom(reference, series_uid, path, allow_classic_pet)?
        }
    };
    crate::render::reslice::sampling::validate_volume(&volume)?;
    Ok(volume)
}

fn open_dicom(
    reference: &VolumeReference,
    series_uid: &str,
    path: &Path,
    allow_classic_pet: bool,
) -> Result<LoadedVolume> {
    crate::dicom::loader::validate_series_uid(series_uid)?;
    #[cfg(not(target_arch = "wasm32"))]
    let _permit = crate::dicom::loader::pressure::unmeasured()?;
    let budget = crate::dicom::loader::disk_budget();
    let count = budget.checked_instances(reference.revisions.len())?;
    let mut remaining = usize::try_from(MAX_ENCODED_BYTES)?.min(budget.max_retained_bytes());
    let mut inputs = Vec::new();
    for (index, file) in reference.revisions.iter().enumerate() {
        let data = file.read_dicom(path, budget, remaining)?;
        remaining -= data.len();
        inputs.push((format!("{index}.dcm"), data));
    }
    let scanned = ritk_io::scan_dicom_part10_owned_with_budget(inputs, budget)?;
    ensure!(
        scanned.metadata.series_instance_uid.as_deref() == Some(series_uid),
        "DICOM series UID changed"
    );
    let expected: BTreeSet<_> = (0..count)
        .map(|index| PathBuf::from(format!("dropped://{index}.dcm")))
        .collect();
    let actual: BTreeSet<_> = scanned
        .metadata
        .slices
        .iter()
        .map(|slice| slice.path.clone())
        .collect();
    ensure!(
        actual == expected && scanned.metadata.slices.len() == expected.len(),
        "DICOM source membership does not match exact selected acquisition"
    );
    let classic_pet = allow_classic_pet && scanned.metadata.modality.as_deref() == Some("PT");
    let mut sop = BTreeSet::new();
    for slice in &scanned.metadata.slices {
        ensure!(
            slice
                .sop_instance_uid
                .as_ref()
                .is_some_and(|uid| !uid.is_empty() && sop.insert(uid)),
            "missing or duplicate DICOM SOP instance UID"
        );
        ensure!(
            if classic_pet {
                slice.sop_class_uid.as_deref() == Some("1.2.840.10008.5.1.4.1.1.128")
            } else {
                matches!(
                    slice.sop_class_uid.as_deref(),
                    Some("1.2.840.10008.5.1.4.1.1.2" | "1.2.840.10008.5.1.4.1.1.4")
                )
            },
            "registered DICOM requires classic scalar CT/MR or secondary PET single-frame instances"
        );
    }
    let volume = crate::dicom::loader::load_disk_series(scanned)?;
    // Use existing qualified metric-grid admission rather than treating
    // reader fallback spacing as a measured coordinate system.
    crate::registration::scalar_input(&volume)?;
    Ok(volume)
}

fn grid(volume: &LoadedVolume) -> Result<CartesianGridGeometry<3>> {
    ensure!(
        volume.origin.iter().all(|value| value.is_finite()),
        "non-finite volume origin"
    );
    let geometry = CartesianGridGeometry::new(
        &Point::new(volume.origin),
        &Spacing::try_new(volume.spacing)?,
        &Direction::from_row_major(volume.direction),
        &CoordinateMap::Cartesian,
    )?;
    for z in [0., (volume.shape[0] - 1) as f64] {
        for y in [0., (volume.shape[1] - 1) as f64] {
            for x in [0., (volume.shape[2] - 1) as f64] {
                let point = geometry.point(ContinuousIndex::new([z, y, x])).to_array();
                ensure!(
                    point.iter().all(|value| value.is_finite()),
                    "non-finite physical grid corner"
                );
            }
        }
    }
    Ok(geometry)
}

fn open_meshes(workspace: &RegisteredWorkspace, path: &Path) -> Result<Vec<VtkPolyData>> {
    workspace
        .meshes
        .iter()
        .map(|mesh| {
            let bytes = mesh.file.read_verified(path, MAX_ENCODED_BYTES)?;
            let extension = mesh
                .file
                .path
                .extension()
                .and_then(|ext| ext.to_str())
                .context("surface extension missing")?;
            ritk_vtk::io::read_surface_from_bytes(extension, &bytes)
                .with_context(|| format!("opening mesh {}", mesh.file.path.display()))
        })
        .collect()
}
