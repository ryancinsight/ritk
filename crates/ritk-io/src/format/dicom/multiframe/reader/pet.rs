//! Temporal and gated Enhanced PET volume decoding.

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::{parse_bytes_with_budget, read_file_with_budget, NativeBackend};
use ritk_spatial::{Direction, Point, Spacing};

use super::{
    concatenation::order_members,
    frame_source::FrameSource,
    volume::{decode_spatial_frames, MultiFrameVolume},
};
use crate::format::dicom::{
    identity::{optional_uid, CONCATENATION_UID},
    multiframe::{
        pet_dimensions::{frame_groups, is_enhanced_pet, PetFrameGroup},
        BodyWeightSuvVolume, EnhancedPetDimension,
    },
    reader::{scan_dicom_path_with_budget, DicomReadBudget, DicomSliceMetadata},
    SliceProvenance,
};
use crate::StoredPaddingMask;

mod origins;
mod qualification;

use origins::FrameOrigins;

#[derive(Debug, PartialEq)]
struct PhaseEvidence {
    padding: StoredPaddingMask,
    origins: Option<FrameOrigins>,
}

// One shared acquisition identity and qualified geometry per phase.
// Never emit study, series or frame identifiers in selection diagnostics.
#[derive(Default, PartialEq)]
struct SelectionEvidence {
    phases: Vec<PhaseEvidence>,
    reference: Option<qualification::Reference>,
    // One compact identifier per bounded input instance, in scan order.
    members: Vec<arrayvec::ArrayString<64>>,
}

impl std::fmt::Debug for SelectionEvidence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectionEvidence")
            .field("phases", &self.phases)
            .field("has_reference", &self.reference.is_some())
            .field("member_count", &self.members.len())
            .finish()
    }
}

/// One spatial volume in a temporal or gated Enhanced PET object.
#[derive(Debug, Clone, PartialEq)]
pub struct EnhancedPetVolume {
    /// Nonspatial dimensions identifying the volume, in DICOM dimension order.
    pub dimensions: Vec<EnhancedPetDimension>,
    /// Display values in depth, row, column order.
    pub data: Arc<Vec<f32>>,
    /// Body-weight SUV aligned with the display voxel indices.
    pub suv_bw: Option<BodyWeightSuvVolume>,
    /// Per-plane source for a resampled reconstruction.
    pub slice_provenance: Option<Vec<SliceProvenance>>,
    /// Volume shape in depth, row, column order.
    pub shape: [usize; 3],
    /// Patient-space position of the first voxel, in millimetres.
    pub origin: Point<3>,
    /// Depth, row, and column spacing in millimetres.
    pub spacing: Spacing<3>,
    /// Direction of the three storage axes in patient space.
    pub direction: Direction<3>,
}

/// Selection within a shared, independently reconstructed Enhanced PET volume set.
#[derive(Debug, Clone, PartialEq)]
pub struct EnhancedPetSelection {
    volumes: Arc<[EnhancedPetVolume]>,
    // Evidence and volume are appended together in decode order.
    evidence: Arc<SelectionEvidence>,
    selected: usize,
}

impl EnhancedPetSelection {
    /// Select the first of a set of caller-provided volumes without stored
    /// exclusions. Use [Self::from_instances] for padding-aware measurements.
    pub fn new(volumes: Vec<EnhancedPetVolume>) -> Option<Self> {
        (!volumes.is_empty()).then(|| Self {
            evidence: Arc::new(SelectionEvidence {
                phases: volumes
                    .iter()
                    .map(|v| PhaseEvidence {
                        padding: StoredPaddingMask::new(v.data.len()),
                        origins: None,
                    })
                    .collect(),
                reference: None,
                members: Vec::new(),
            }),
            volumes: volumes.into(),
            selected: 0,
        })
    }

    /// Decode the scanned acquisition with each phase's stored padding mask.
    /// Samples and masks undergo the same reconstruction and reordering.
    ///
    /// # Errors
    /// Rejects invalid acquisitions, empty phase sets and inputs exceeding
    /// the read budget including retained packed padding words and measured origins.
    pub fn from_instances(
        instances: &[DicomSliceMetadata],
        budget: &DicomReadBudget,
    ) -> Result<Self> {
        let mut evidence = SelectionEvidence::default();
        let volumes = decode_instances(instances, budget, Some(&mut evidence))?;
        Self::with_evidence(volumes, evidence)
    }

    /// Transfer a disk scan's validated buffers to the parser. The returned
    /// metadata preserves the original order and identities without raw pixels.
    /// Never reopen paths during the transfer.
    ///
    /// # Errors
    /// Rejects absent buffers and all failures of the ordinary selection checks.
    pub fn from_owned_instances(
        mut instances: Vec<DicomSliceMetadata>,
        budget: &DicomReadBudget,
    ) -> Result<(Self, Vec<DicomSliceMetadata>)> {
        budget.checked_instances(instances.len())?;
        ensure!(!instances.is_empty(), "empty Enhanced PET acquisition");
        let mut retained = 0;
        let mut parsed = Vec::new();
        parsed.try_reserve_exact(instances.len())?;
        for member in &mut instances {
            let bytes = member
                .part10_bytes
                .take()
                .context("missing scanned PET bytes")?;
            charge_retained_bytes(&mut retained, bytes.len(), budget)?;
            parsed.push(
                DicomFile::parse(bytes.into(), &budget.parser())
                    .context("failed to parse scanned Enhanced PET member")?,
            );
        }
        let objects = instances
            .iter()
            .zip(parsed)
            .map(|(member, object)| (member.path.as_path(), object))
            .collect::<Vec<_>>();
        let mut evidence = SelectionEvidence::default();
        let volumes = decode_objects(&instances, &objects, budget, Some(&mut evidence))?;
        Ok((Self::with_evidence(volumes, evidence)?, instances))
    }

    fn with_evidence(volumes: Vec<EnhancedPetVolume>, evidence: SelectionEvidence) -> Result<Self> {
        ensure!(!volumes.is_empty(), "Enhanced PET has no spatial volume");
        Ok(Self {
            volumes: volumes.into(),
            evidence: Arc::new(evidence),
            selected: 0,
        })
    }

    /// Packed stored-value exclusions on the selected reconstruction grid.
    #[must_use]
    pub fn selected_padding(&self) -> &StoredPaddingMask {
        &self.evidence.phases[self.selected].padding
    }

    /// Whether explicit functional groups establish every acquired plane on
    /// the selected patient grid. This is independent of identity and SUV.
    /// Inferred grids, resampling, contradictory nonspatial coordinates and
    /// caller-constructed volumes return false.
    #[must_use]
    pub fn selected_has_patient_geometry(&self) -> bool {
        self.evidence.phases[self.selected].origins.is_some()
    }

    /// Patient XYZ position in millimetres of the first pixel at zero-based
    /// depth in the selected volume, in decoded order. This preserves the
    /// acquired Image Position (Patient), including sub-pitch deviations.
    /// Returns None outside the volume or without [Self::selected_has_patient_geometry].
    #[must_use]
    pub fn selected_frame_origin(&self, depth: usize) -> Option<[f64; 3]> {
        self.evidence.phases[self.selected]
            .origins
            .as_ref()?
            .at(&self.volumes[self.selected], depth)
    }

    /// The Study Instance, Series Instance and Frame of Reference UIDs, in
    /// that order, when the selected grid is frame-qualified and every
    /// decoded instance agrees with the scan. Callers must still establish
    /// compatibility with the other series, including patient identity.
    #[must_use]
    pub fn selected_spatial_reference(&self) -> Option<(&str, &str, &str)> {
        let [study, series, frame] = self.evidence.reference.as_ref()?;
        self.selected_has_patient_geometry()
            .then_some((study, series, frame))
    }

    /// Check that the retained scan still names the same Enhanced PET SOP
    /// instances in source order, even after a viewer clones its metadata.
    /// A manually constructed selection has no decoded source identities.
    #[must_use]
    pub fn matches_source_instances(&self, instances: &[DicomSliceMetadata]) -> bool {
        self.evidence.reference.is_some()
            && self.evidence.members.len() == instances.len()
            && self
                .evidence
                .members
                .iter()
                .zip(instances)
                .all(|(uid, instance)| {
                    instance.sop_instance_uid.as_ref() == Some(uid)
                        && instance
                            .sop_class_uid
                            .as_deref()
                            .is_some_and(is_enhanced_pet)
                })
    }

    /// Spatial volumes ordered by their nonspatial dimension ordinals.
    pub fn volumes(&self) -> &[EnhancedPetVolume] {
        &self.volumes
    }

    /// Zero-based index of the current volume.
    pub const fn selected_index(&self) -> usize {
        self.selected
    }

    /// Choose a volume by index. An invalid index leaves the selection intact.
    pub fn select(&mut self, index: usize) -> Option<&EnhancedPetVolume> {
        let volume = self.volumes.get(index)?;
        self.selected = index;
        Some(volume)
    }
}

/// Decode a standalone Enhanced PET object or discover a selected member's concatenation.
///
/// Each time point, gate, and stack combination has its own calibrated volume.
/// Volumes appear in ascending DICOM dimension ordinal order.
///
/// # Errors
///
/// Returns an error for non-PET input, inconsistent dimensions, invalid
/// geometry or pixels, or a read budget violation.
pub fn load_enhanced_pet_volumes(path: impl AsRef<Path>) -> Result<Vec<EnhancedPetVolume>> {
    let path = path.as_ref();
    let budget = DicomReadBudget::DEFAULT;
    let bytes = read_file_with_budget(path, &budget.parser())?;
    let mut retained = 0;
    charge_retained_bytes(&mut retained, bytes.len(), &budget)?;
    let obj = DicomFile::parse(bytes.into(), &budget.parser())?;
    if optional_uid(&obj, CONCATENATION_UID)?.is_some() {
        drop(obj);
        let series = scan_dicom_path_with_budget(path, &budget)?;
        return load_enhanced_pet_volumes_from_instances(&series.metadata.slices, &budget);
    }
    decode_pet(&[(path, obj)], &budget, None)
}

/// Decode the spatial volumes in one named Enhanced PET byte payload.
///
/// The name identifies the object in diagnostics. The same structural and
/// decoded-byte budget applies to the complete object.
///
/// # Errors
///
/// Returns an error for non-PET input, inconsistent dimensions, invalid
/// geometry or pixels, or a read budget violation.
pub fn load_enhanced_pet_volumes_from_bytes(
    name: impl AsRef<Path>,
    bytes: &[u8],
    budget: &DicomReadBudget,
) -> Result<Vec<EnhancedPetVolume>> {
    let mut retained = 0;
    charge_retained_bytes(&mut retained, bytes.len(), budget)?;
    let obj = parse_bytes_with_budget::<NativeBackend>(bytes, &budget.parser())?;
    decode_pet(&[(name.as_ref(), obj)], budget, None)
}

/// Decode the spatial volumes from the exact scanned members of one
/// Enhanced PET acquisition. Member order is established by DICOM frame offsets.
/// If Part 10 bytes are present, they take precedence over the path.
/// # Errors
/// Rejects mixed acquisitions, missing or overlapping known members, conflicting
/// dimension definitions, malformed pixels, and budget violations. A missing
/// final member is detectable only when a total is declared.
pub fn load_enhanced_pet_volumes_from_instances(
    instances: &[DicomSliceMetadata],
    budget: &DicomReadBudget,
) -> Result<Vec<EnhancedPetVolume>> {
    decode_instances(instances, budget, None)
}

fn decode_instances(
    instances: &[DicomSliceMetadata],
    budget: &DicomReadBudget,
    evidence: Option<&mut SelectionEvidence>,
) -> Result<Vec<EnhancedPetVolume>> {
    ensure!(
        !instances.is_empty() && instances.len() <= budget.max_instances(),
        "Invalid Enhanced PET instance count for read budget"
    );
    let mut retained = 0;
    let mut objects = Vec::with_capacity(instances.len());
    for instance in instances {
        let owned;
        let bytes = if let Some(bytes) = instance.part10_bytes.as_deref() {
            bytes
        } else {
            owned = read_file_with_budget(&instance.path, &budget.parser())?;
            &owned
        };
        charge_retained_bytes(&mut retained, bytes.len(), budget)?;
        let object = parse_bytes_with_budget::<NativeBackend>(bytes, &budget.parser())
            .with_context(|| format!("Failed to parse Enhanced PET member {:?}", instance.path))?;
        objects.push((instance.path.as_path(), object));
    }
    decode_objects(instances, &objects, budget, evidence)
}

fn decode_objects(
    instances: &[DicomSliceMetadata],
    objects: &[(&Path, DicomFile)],
    budget: &DicomReadBudget,
    evidence: Option<&mut SelectionEvidence>,
) -> Result<Vec<EnhancedPetVolume>> {
    let phases = evidence.map(|selection| {
        selection.reference = qualification::common_reference(instances, objects);
        if selection.reference.is_some() {
            // common_reference validated the individual SOP identities above.
            selection.members = instances
                .iter()
                .filter_map(|i| i.sop_instance_uid)
                .collect();
        }
        &mut selection.phases
    });
    decode_pet(objects, budget, phases)
}

fn charge_retained_bytes(total: &mut usize, bytes: usize, budget: &DicomReadBudget) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .context("Enhanced PET retained byte count overflows usize")?;
    ensure!(
        *total <= budget.max_retained_bytes(),
        "Enhanced PET exceeds retained-byte budget"
    );
    Ok(())
}

fn pet_source<'a>(
    path: &'a Path,
    obj: &'a DicomFile,
    budget: &DicomReadBudget,
) -> Result<FrameSource<'a>> {
    ensure!(
        is_enhanced_pet(&obj.meta().media_storage_sop_class_uid),
        "DICOM object {path:?} is not Enhanced PET Image Storage"
    );
    FrameSource::read(path, obj, budget)
}

pub(super) fn decode_single_spatial_pet(
    path: &Path,
    obj: &DicomFile,
    budget: &DicomReadBudget,
    policy: &crate::CtStackPolicy,
) -> Result<MultiFrameVolume> {
    let sources = [pet_source(path, obj, budget)?];
    let members = order_members(&sources)?;
    let groups = frame_groups(&sources, &members)?;
    let [group] = groups.as_slice() else {
        anyhow::bail!(
            "Enhanced PET has multiple temporal or gated volumes; use load_enhanced_pet_volumes"
        );
    };
    decode_spatial_frames(&sources, budget, Some(&group.frames), policy)
}

fn decode_pet(
    objects: &[(&Path, DicomFile)],
    budget: &DicomReadBudget,
    mut phases: Option<&mut Vec<PhaseEvidence>>,
) -> Result<Vec<EnhancedPetVolume>> {
    let mut original_bytes = 0usize;
    let sources = objects
        .iter()
        .map(|(path, obj)| {
            let instance = pet_source(path, obj, budget)?;
            let info = &instance.info;
            original_bytes = info
                .rows
                .checked_mul(info.cols)
                .and_then(|pixels| pixels.checked_mul(info.n_frames))
                .and_then(|pixels| pixels.checked_mul(2 * size_of::<f32>()))
                .and_then(|bytes| original_bytes.checked_add(bytes))
                .context("Enhanced PET decoded size overflows usize")?;
            // For a single object, report malformed membership before the
            // combined display + quantitative reservation. Multi-member
            // inputs still fail at the first excessive partial sum.
            if objects.len() > 1 {
                budget.checked_decoded_bytes(original_bytes)?;
            }
            Ok(instance)
        })
        .collect::<Result<Vec<_>>>()?;
    let members = order_members(&sources)?;
    budget.checked_decoded_bytes(original_bytes)?;
    let groups = frame_groups(&sources, &members)?;
    let mut volumes = Vec::new();
    let mut remaining = budget.max_decoded_bytes();
    for PetFrameGroup {
        dimensions,
        frames,
        coordinates_agree,
    } in groups
    {
        let volume_budget =
            DicomReadBudget::try_new(budget.parser(), budget.max_retained_bytes(), remaining)?;
        let spatial = decode_spatial_frames(
            &sources,
            &volume_budget,
            Some(&frames),
            &crate::CtStackPolicy::default(),
        )?;
        // Charge both carriers conservatively even if this volume has no valid SUV.
        let bytes = spatial
            .data
            .len()
            .checked_mul(2 * size_of::<f32>())
            .and_then(|bytes| {
                let planes = spatial.slice_provenance.as_ref().map_or(0, Vec::len);
                bytes.checked_add(planes.checked_mul(size_of::<SliceProvenance>())?)
            })
            .context("Enhanced PET decoded volume size overflows usize")?;
        // A nonempty mask owns ceil(samples / 64) packed words. Account
        // for the retained payload before budgeting the next phase.
        let mask_bytes = if phases.is_some() && !spatial.padding.is_empty() {
            spatial.padding.capacity_bytes()
        } else {
            0
        };
        remaining = remaining
            .checked_sub(bytes)
            .and_then(|left| left.checked_sub(mask_bytes))
            .context("Enhanced PET volume set exceeds decoded-byte budget")?;
        if let Some(phases) = phases.as_deref_mut() {
            let origins = if coordinates_agree
                && qualification::has_patient_geometry(&sources, &frames, &spatial)
            {
                Some(FrameOrigins::retain(
                    &sources,
                    &frames,
                    &spatial,
                    &mut remaining,
                )?)
            } else {
                None
            };
            phases.try_reserve(1)?;
            phases.push(PhaseEvidence {
                origins,
                padding: spatial.padding.into_shared(),
            });
        }
        volumes.push(EnhancedPetVolume {
            dimensions,
            data: Arc::new(spatial.data),
            suv_bw: spatial.suv_bw,
            slice_provenance: spatial.slice_provenance,
            shape: spatial.shape,
            origin: spatial.origin,
            spacing: spatial.spacing,
            direction: spatial.direction,
        });
    }
    Ok(volumes)
}
