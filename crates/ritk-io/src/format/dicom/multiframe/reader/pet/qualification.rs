//! Bind fusion evidence to the same source addresses used to decode each phase.
//!
//! Missing evidence only withholds admission. It cannot remove standalone
//! frames, change their calibration or substitute an inferred coordinate.

use std::path::Path;

use aequitas::systems::si::units::Millimeter;
use arrayvec::ArrayString;
use ritk_dicom::{
    dataset::{Dataset, DicomFile, VR},
    tags, DicomTag as Tag,
};

use super::super::{
    frame_source::{FrameAddress, FrameSource},
    volume::MultiFrameVolume,
};
use crate::format::dicom::{
    identity::optional_uid,
    multiframe::{
        geometry::millimetres,
        pet_dimensions::{items, one_item, PER_FRAME, SHARED},
        types::PerFrameInfo,
    },
    reader::{
        geometry::COLLINEAR_TOLERANCE, slice_normal_from_iop, spatial_reference::uid,
        DicomSliceMetadata,
    },
    writer::pixel_encoding::validate_spatial_metadata,
};

type Uid = ArrayString<64>;
pub(super) type Reference = [Uid; 3];

/// Require agreement between file meta, the decoded dataset and the scan.
/// Store a single UID triple for the acquisition, independent of phase count.
pub(super) fn common_reference(
    instances: &[DicomSliceMetadata],
    objects: &[(&Path, DicomFile)],
) -> Option<Reference> {
    let mut identities = instances.iter().zip(objects).map(|(slice, (_, obj))| {
        let read = |tag| {
            (obj.get(tag)?.vr() == VR::UI).then_some(())?;
            optional_uid(obj, tag).ok()?
        };
        let class = read(tags::SOP_CLASS_UID)?;
        let instance = read(tags::SOP_INSTANCE_UID)?;
        if slice.sop_class_uid.as_ref() != Some(&class)
            || slice.sop_instance_uid.as_ref() != Some(&instance)
            || obj
                .meta()
                .media_storage_sop_class_uid()
                .trim_end_matches('\0')
                != class.as_str()
            || obj
                .meta()
                .media_storage_sop_instance_uid()
                .trim_end_matches('\0')
                != instance.as_str()
        {
            return None;
        }
        let spatial = |tag: Tag| {
            let value = read(tag)?;
            (value.as_str() == uid(slice, tag.element)?).then_some(value)
        };
        Some([
            spatial(tags::STUDY_INSTANCE_UID)?,
            // Series identity is scan-wide, not part of DicomSliceMetadata.
            read(tags::SERIES_INSTANCE_UID)?,
            spatial(Tag::new(0x20, 0x52))?,
        ])
    });
    let first = identities.next()??;
    identities.all(|ids| ids == Some(first)).then_some(first)
}

/// PS3.3 C.8.16.2.1.2. A projection or distorted acquisition may supply
/// a plausible affine. Only explicit VOLUME permits geometric operations.
/// When an older object omits the attribute, still require all three patient
/// geometry macros below. Never use that omission to override a declaration.
fn volumetric(dataset: &Dataset) -> bool {
    dataset.get(Tag::new(8, 0x9206)).is_none_or(|item| {
        item.vr() == VR::CS && item.to_str().is_ok_and(|value| value.trim() == "VOLUME")
    })
}

/// PS3.3 C.7.6.16 permits a macro in exactly one of the two groups.
/// Validate its structure before using the already parsed frame values.
/// This excludes fallback geometry and permissive DS prefix parsing.
fn explicit_frame<'a>(
    source: &'a FrameSource<'_>,
    local: usize,
    pitch: f64,
) -> Option<&'a PerFrameInfo> {
    let groups = items(source.obj, PER_FRAME)?;
    if groups.len() != source.info.n_frames {
        return None;
    }
    let frame = groups.get(local)?;
    let shared = match source.obj.get(SHARED) {
        Some(_) => Some(one_item(source.obj, SHARED)?),
        None => None,
    };
    let kind = Tag::new(0x18, 0x9751);
    if !volumetric(source.obj) {
        return None;
    }
    match (
        shared.filter(|group| group.get(kind).is_some()),
        frame.get(kind),
    ) {
        (None, None) => {}
        (Some(owner), None) if volumetric(one_item(owner, kind)?) => {}
        (None, Some(_)) if volumetric(one_item(frame, kind)?) => {}
        _ => return None,
    }
    let required = |sequence, attribute, count| {
        let owner = match (
            shared.filter(|group| group.get(sequence).is_some()),
            frame.get(sequence),
        ) {
            (Some(group), None) => group,
            (None, Some(_)) => frame,
            _ => return None,
        };
        let item = one_item(owner, sequence)?;
        let value = item.get(attribute)?;
        (value.vr() == VR::DS && value.to_str().ok()?.split('\\').count() == count).then_some(item)
    };
    required(Tag::new(0x20, 0x9113), tags::IMAGE_POSITION_PATIENT, 3)?;
    required(Tag::new(0x20, 0x9116), tags::IMAGE_ORIENTATION_PATIENT, 6)?;
    let measures: &Dataset = required(Tag::new(0x28, 0x9110), tags::PIXEL_SPACING, 2)?;
    if let Some(value) = measures.get(Tag::new(0x18, 0x0088)) {
        let declared = value.to_str().ok()?.trim().parse::<f64>().ok()?;
        (value.vr() == VR::DS
            && declared > 0.0
            && (declared - pitch).abs() <= COLLINEAR_TOLERANCE.in_unit::<Millimeter>())
        .then_some(())?;
    }
    source.geometry.get(local)
}

/// In storage order (depth, row, column), the columns of the affine
/// direction matrix are (normal, second IOP vector, first IOP vector).
/// Compare each *acquired* plane k against origin + k × pitch × normal.
/// Bounding the entire displacement from the first plane catches both
/// transverse shear and accumulated drift below the resampling threshold.
pub(super) fn has_patient_geometry(
    sources: &[FrameSource<'_>],
    frames: &[FrameAddress],
    volume: &MultiFrameVolume,
) -> bool {
    let spacing = volume.spacing.to_array();
    let origin = volume.origin.to_array();
    let axes = volume.direction.to_column_major();
    if frames.len() < 2
        || volume.shape[0] != frames.len()
        || volume.slice_provenance.is_some()
        || validate_spatial_metadata(&spacing, &origin, &axes).is_err()
    {
        return false;
    }
    let [nx, ny, nz, cx, cy, cz, rx, ry, rz] = axes;
    let iop = [rx, ry, rz, cx, cy, cz];
    let normal = [nx, ny, nz];
    if slice_normal_from_iop(iop) != Some(normal) {
        return false;
    }
    let [pitch, row, column] = spacing;
    frames.iter().enumerate().all(|(k, address)| {
        let Some(frame) = explicit_frame(&sources[address.source], address.local, pitch) else {
            return false;
        };
        let (Some(point), Ok(index)) = (frame.image_position, u32::try_from(k)) else {
            return false;
        };
        // DICOM frame indices fit in u32 and are exactly representable in binary64.
        let point = millimetres(point);
        let depth = f64::from(index) * pitch;
        let [x, y, z] = std::array::from_fn(|i| point[i] - (origin[i] + depth * normal[i]));
        frame.image_orientation == Some(iop)
            && frame.pixel_spacing.map(millimetres) == Some([row, column])
            && x.hypot(y).hypot(z) <= COLLINEAR_TOLERANCE.in_unit::<Millimeter>()
    })
}
