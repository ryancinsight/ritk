//! Registered asset graph in the existing viewer session format.
//!
//! Frame coordinates are physical LPS millimetres, not voxel indices.
//! Every non-reference frame has exactly one directed edge toward the reference.
//! No registration or resampling is performed by persistence.

use super::StudySource;
use anyhow::{ensure, Context, Result};
use ritk_annotation::LabelTable;
use ritk_registration::{classical::spatial::transform_point, AffineTransform};
use ritk_spatial::Direction;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

mod revision;
pub(super) use revision::write_manifest;
pub use revision::FileRevision;
#[cfg(not(target_arch = "wasm32"))]
mod reopen;
#[cfg(not(target_arch = "wasm32"))]
pub use reopen::{open_registered_workspace, OpenedWorkspace};

/// Physical axis convention; other conventions require explicit conversion
/// by the capture/import boundary before creating a registered workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameConvention {
    /// Right-handed patient left, posterior, superior coordinates.
    Lps,
}

/// Physical length unit, matching RITK's canonical geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameUnit {
    /// Aequitas millimetre.
    Millimeter,
}

/// Kind of supplied physical mapping. A rigid pose cannot reflect or scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransformKind {
    /// Proper rotation and translation.
    Rigid,
    /// Invertible, orientation-preserving affine.
    Affine,
}

/// Row-major homogeneous transform mapping source-frame LPS millimetres
/// to destination-frame LPS millimetres (column-vector convention).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameTransform {
    pub from: String,
    pub to: String,
    pub kind: TransformKind,
    pub matrix: [f64; 16],
}

impl FrameTransform {
    fn validate(&self) -> Result<()> {
        let m = &self.matrix;
        ensure!(
            m.iter().all(|x| x.is_finite()) && m[12..] == [0., 0., 0., 1.],
            "invalid homogeneous transform {} -> {}",
            self.from,
            self.to
        );
        let linear =
            Direction::<3>::from_row_major([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]);
        ensure!(
            linear.determinant().is_finite()
                && linear.determinant() > 0.0
                && linear.try_inverse().is_some(),
            "singular or reflected transform {} -> {}",
            self.from,
            self.to
        );
        if self.kind == TransformKind::Rigid {
            ensure!(
                linear.is_proper_rotation(),
                "non-rigid pose {} -> {}",
                self.from,
                self.to
            );
        }
        Ok(())
    }
}

/// One exact volume source and its revision for every constituent file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeReference {
    pub frame: String,
    pub source: StudySource,
    pub revisions: Vec<FileRevision>,
}

impl VolumeReference {
    fn validate(&self) -> Result<()> {
        let paths: &[std::path::PathBuf] = match &self.source {
            StudySource::Path(path) => {
                ensure!(
                    is_nifti(path),
                    "registered single-file volumes must be NIfTI"
                );
                std::slice::from_ref(path)
            }
            StudySource::Dicom { series_uid, files } => {
                ensure!(!series_uid.is_empty(), "empty DICOM series UID");
                files
            }
        };
        ensure!(
            !paths.is_empty()
                && paths.len() == self.revisions.len()
                && paths
                    .iter()
                    .zip(&self.revisions)
                    .all(|(path, revision)| path == &revision.path),
            "revisions must match the exact ordered volume source membership"
        );
        Ok(())
    }
}

fn is_nifti(path: &Path) -> bool {
    path.to_str().is_some_and(|name| {
        let name = name.to_ascii_lowercase();
        name.ends_with(".nii") || name.ends_with(".nii.gz")
    })
}

/// One canonical label map in the primary volume's grid and frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalLabels {
    pub frame: String,
    pub file: FileRevision,
    pub table: LabelTable,
}

/// An external single-file surface expressed in its declared physical frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshReference {
    pub frame: String,
    pub file: FileRevision,
}

/// Version 4 payload of ViewerSessionSnapshot, not an image format.
///
/// All frame IDs live in the declared LPS/mm convention. The primary frame is
/// the root. Auxiliary frames may appear as transform endpoints, but every
/// declared frame must connect to the primary with a unique directed chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisteredWorkspace {
    pub convention: FrameConvention,
    pub unit: FrameUnit,
    pub primary: VolumeReference,
    pub secondary: Vec<VolumeReference>,
    pub labels: CanonicalLabels,
    pub meshes: Vec<MeshReference>,
    pub transforms: Vec<FrameTransform>,
}

/// Prepared inverse mapping from the primary physical frame to a destination.
///
/// Retains the validated inverse steps in destination-to-reference order.
/// Mapping a point traverses them in reverse, without walking or validating
/// the graph or allocating storage. A prepared mapping is independent of
/// subsequent graph mutations and should be rebuilt when the graph changes.
#[derive(Debug, Clone)]
pub struct PreparedReferenceToFrame {
    steps: Vec<(Direction<3>, [f64; 3])>,
}

impl PreparedReferenceToFrame {
    /// Transform a physical LPS/mm reference point into the destination frame.
    pub fn map_point(&self, mut point: [f64; 3]) -> Result<[f64; 3]> {
        ensure!(point.iter().all(|x| x.is_finite()), "non-finite landmark");
        for (inverse, translation) in self.steps.iter().rev() {
            let centered = ritk_spatial::Vector::new([
                point[0] - translation[0],
                point[1] - translation[1],
                point[2] - translation[2],
            ]);
            point = (*inverse * centered).to_array();
            ensure!(
                point.iter().all(|x| x.is_finite()),
                "non-finite inverse landmark"
            );
        }
        Ok(point)
    }
}

/// Prepared forward mapping from a destination physical frame to the primary.
/// The immutable coefficients can be reused across all points in a surface.
#[derive(Debug, Clone)]
pub struct PreparedFrameToReference {
    steps: Vec<AffineTransform>,
}

impl PreparedFrameToReference {
    /// Transform a physical LPS/mm point into the reference frame.
    pub fn map_point(&self, mut point: [f64; 3]) -> Result<[f64; 3]> {
        ensure!(point.iter().all(|x| x.is_finite()), "non-finite landmark");
        for transform in &self.steps {
            point = checked_transform_point(point, transform)?;
        }
        Ok(point)
    }
}

fn checked_transform_point(point: [f64; 3], transform: &AffineTransform) -> Result<[f64; 3]> {
    let point = transform_point(&point, transform);
    ensure!(
        point.iter().all(|x| x.is_finite()),
        "non-finite transformed landmark"
    );
    Ok(point)
}

impl RegisteredWorkspace {
    /// Validate the graph and source closure without opening any file.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.secondary.is_empty(),
            "registered workspace requires a secondary volume"
        );
        ensure!(
            self.labels.frame == self.primary.frame,
            "canonical labels must use primary frame"
        );
        ensure!(
            is_nifti(&self.labels.file.path),
            "canonical labels require single-file NIfTI"
        );
        let mut label_ids = BTreeSet::new();
        for entry in self.labels.table.entries() {
            ensure!(
                label_ids.insert(u32::from(entry.id)),
                "duplicate canonical label ID"
            );
        }
        let root = self.primary.frame.as_str();
        let mut frames = BTreeSet::from([root]);
        let mut edges = BTreeMap::new();
        for volume in std::iter::once(&self.primary).chain(&self.secondary) {
            volume.validate()?;
            frames.insert(volume.frame.as_str());
        }
        for mesh in &self.meshes {
            frames.insert(mesh.frame.as_str());
            ensure!(
                mesh.file.path.extension().is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("obj")
                        || ext.eq_ignore_ascii_case("ply")
                        || ext.eq_ignore_ascii_case("stl")
                        || ext.eq_ignore_ascii_case("vtk")
                        || ext.eq_ignore_ascii_case("vtp")
                }),
                "unsupported single-file mesh format: {}",
                mesh.file.path.display()
            );
        }
        for edge in &self.transforms {
            edge.validate()?;
            ensure!(
                edge.from != edge.to && edge.from != root,
                "invalid transform direction from {}",
                edge.from
            );
            ensure!(
                edges.insert(edge.from.as_str(), edge.to.as_str()).is_none(),
                "ambiguous transform chain for {}",
                edge.from
            );
            frames.insert(edge.from.as_str());
            frames.insert(edge.to.as_str());
        }
        for frame in frames {
            ensure!(!frame.trim().is_empty(), "empty frame ID");
            let mut cursor = frame;
            let mut visited = BTreeSet::new();
            while cursor != root {
                ensure!(visited.insert(cursor), "cyclic transform chain for {frame}");
                cursor = edges
                    .get(cursor)
                    .copied()
                    .with_context(|| format!("missing directed transform for frame {cursor}"))?;
            }
        }
        let mut paths = BTreeSet::new();
        for asset in self.files() {
            asset.validate()?;
            ensure!(
                paths.insert(&asset.path),
                "duplicate asset path {}",
                asset.path.display()
            );
        }
        Ok(())
    }

    pub(super) fn files(&self) -> impl Iterator<Item = &FileRevision> {
        std::iter::once(&self.primary)
            .chain(&self.secondary)
            .flat_map(|volume| &volume.revisions)
            .chain(std::iter::once(&self.labels.file))
            .chain(self.meshes.iter().map(|mesh| &mesh.file))
    }

    /// Verify all source revisions against the local session directory.
    /// This is a metadata-only reopen; use open_registered_workspace to
    /// decode a payload from the same bytes that were hashed.
    pub fn verify_revisions(&self, session_path: &Path) -> Result<()> {
        self.verify_paths(session_path)?;
        for asset in self.files() {
            asset.verify(session_path)?;
        }
        Ok(())
    }

    fn verify_paths(&self, session_path: &Path) -> Result<()> {
        self.validate()?;
        let mut paths = BTreeSet::new();
        for asset in self.files() {
            let path = asset
                .resolved_path(session_path)
                .canonicalize()
                .with_context(|| format!("missing workspace asset {}", asset.path.display()))?;
            ensure!(
                paths.insert(path),
                "aliased workspace asset {}",
                asset.path.display()
            );
        }
        Ok(())
    }

    /// Map a physical landmark into the primary frame. No missing edge is
    /// replaced with identity; an identity map is valid only for the same frame.
    pub fn reference_point_mm(&self, frame: &str, mut point: [f64; 3]) -> Result<[f64; 3]> {
        ensure!(point.iter().all(|x| x.is_finite()), "non-finite landmark");
        self.visit_frame_chain(frame, |edge| {
            point = checked_transform_point(point, &AffineTransform::new(edge.matrix))?;
            Ok(())
        })?;
        Ok(point)
    }

    /// Prepare the validated forward mapping for repeated landmark or mesh
    /// transformation, with no graph walk, inversion or allocation per point.
    pub fn prepare_frame_to_reference(&self, frame: &str) -> Result<PreparedFrameToReference> {
        let mut steps = Vec::new();
        self.visit_frame_chain(frame, |edge| {
            steps.push(AffineTransform::new(edge.matrix));
            Ok(())
        })?;
        Ok(PreparedFrameToReference { steps })
    }

    fn visit_frame_chain(
        &self,
        frame: &str,
        mut visit: impl FnMut(&FrameTransform) -> Result<()>,
    ) -> Result<()> {
        let mut cursor = frame;
        let root = self.primary.frame.as_str();
        for _ in 0..=self.transforms.len() {
            if cursor == root {
                return Ok(());
            }
            let mut edges = self.transforms.iter().filter(|edge| edge.from == cursor);
            let edge = edges
                .next()
                .with_context(|| format!("missing directed transform for frame {cursor}"))?;
            ensure!(
                edges.next().is_none(),
                "ambiguous transform chain for {cursor}"
            );
            edge.validate()?;
            visit(edge)?;
            cursor = &edge.to;
        }
        anyhow::bail!("cyclic transform chain for {frame}")
    }

    /// Map a reference-frame landmark back to a declared destination frame.
    /// Inversion reuses RITK/Gaia's direction inverse; no implicit identity.
    pub fn point_from_reference_mm(&self, frame: &str, point: [f64; 3]) -> Result<[f64; 3]> {
        ensure!(point.iter().all(|x| x.is_finite()), "non-finite landmark");
        self.prepare_reference_to_frame(frame)?.map_point(point)
    }

    /// Prepare one validated inverse chain for repeated reference-to-frame
    /// sampling (for example, all pixels in a registered overlay).
    /// No missing edge is replaced with identity.
    pub fn prepare_reference_to_frame(&self, frame: &str) -> Result<PreparedReferenceToFrame> {
        let mut steps = Vec::new();
        self.visit_frame_chain(frame, |edge| {
            let m = &edge.matrix;
            let linear = Direction::<3>::from_row_major([
                m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10],
            ]);
            let inverse = linear.try_inverse().context("non-invertible transform")?;
            steps.push((inverse, [m[3], m[7], m[11]]));
            Ok(())
        })?;
        Ok(PreparedReferenceToFrame { steps })
    }

    /// Map a typed Aequitas physical landmark into the primary frame.
    pub fn reference_point(
        &self,
        frame: &str,
        point: [aequitas::systems::si::quantities::Length; 3],
    ) -> Result<[aequitas::systems::si::quantities::Length; 3]> {
        use aequitas::systems::si::{quantities::Length, units::Millimeter};
        Ok(self
            .reference_point_mm(frame, point.map(|x| x.in_unit::<Millimeter>()))?
            .map(Length::from_unit::<Millimeter>))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests;
