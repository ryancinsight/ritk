//! Group Enhanced PET frames using DICOM Dimension Index Values.

use std::collections::BTreeMap;

use aequitas::systems::si::{
    quantities::{Dimensionless, Time},
    units::Millisecond,
};
use anyhow::{bail, ensure, Context, Result};
use ritk_dicom::{
    dataset::{Dataset, PrimitiveValue, Value},
    DicomTag as Tag,
};

use crate::format::dicom::sop_class::{classify_sop_class, SopClassKind};

use super::reader::frame_source::{FrameAddress, FrameSource};
use super::temporal::reject_temporal_organization;
use crate::format::dicom::reader::{
    geometry::{transverse_offset, COLLINEAR_TOLERANCE},
    slice_normal_from_iop,
};

pub(super) const DIMENSIONS: Tag = Tag::new(0x0020, 0x9222);
pub(super) const POINTER: Tag = Tag::new(0x0020, 0x9165);
const GROUP: Tag = Tag::new(0x0020, 0x9167);
pub(super) const PER_FRAME: Tag = Tag::new(0x5200, 0x9230);
pub(super) const SHARED: Tag = Tag::new(0x5200, 0x9229);
pub(super) const CONTENT: Tag = Tag::new(0x0020, 0x9111);
pub(super) const INDICES: Tag = Tag::new(0x0020, 0x9157);
pub(super) const IN_STACK: Tag = Tag::new(0x0020, 0x9057);
pub(super) const POSITION: Tag = Tag::new(0x0020, 0x0032);
pub(super) const TEMPORAL: Tag = Tag::new(0x0020, 0x9128);

/// A nominal coordinate for a DICOM dimension, when the input supplies it.
#[derive(Debug, Clone, PartialEq)]
pub enum EnhancedPetCoordinate {
    /// Temporal position relative to the organization in the object.
    TemporalPosition(u32),
    /// Nominal cardiac or respiratory phase, expressed as a ratio of a cycle.
    CyclePhase(Dimensionless),
    /// Respiratory amplitude relative to nominal maximum inspiration.
    RespiratoryAmplitude(Dimensionless),
    /// Trigger delay in the cardiac or respiratory cycle.
    TriggerDelay(Time),
    /// Stack identity or a categorical gate label.
    Label(String),
}

/// One nonspatial coordinate in an Enhanced PET volume key.
#[derive(Debug, Clone, PartialEq)]
pub struct EnhancedPetDimension {
    /// The DICOM dimension attribute.
    pub attribute: Tag,
    /// The positive ordinal in Dimension Index Values.
    pub ordinal: u32,
    /// Nominal coordinate when represented in the referenced functional group.
    pub coordinate: Option<EnhancedPetCoordinate>,
}

pub(super) struct PetFrameGroup {
    pub dimensions: Vec<EnhancedPetDimension>,
    pub frames: Vec<FrameAddress>,
}

pub(super) fn is_enhanced_pet(uid: &str) -> bool {
    classify_sop_class(uid.trim_end_matches([' ', '\0'])) == SopClassKind::EnhancedPetImageStorage
}

pub(super) fn items(obj: &Dataset, tag: Tag) -> Option<&[Dataset]> {
    obj.element(tag).ok()?.items()
}

pub(super) fn one_item(obj: &Dataset, tag: Tag) -> Option<&Dataset> {
    let [item] = items(obj, tag)? else {
        return None;
    };
    Some(item)
}

pub(super) fn single_tag(obj: &Dataset, key: Tag) -> Result<Tag> {
    let Value::Primitive(PrimitiveValue::Tags(tags)) = obj.element(key)?.value() else {
        bail!("Enhanced dimension pointer {key:?} must contain an attribute tag");
    };
    let [tag] = tags.as_slice() else {
        bail!("Enhanced dimension pointer {key:?} must contain exactly one attribute tag");
    };
    Ok(*tag)
}

#[derive(Clone, Copy)]
struct Axis {
    attribute: Tag,
    group: Option<Tag>,
}

impl Axis {
    fn coordinate(
        self,
        frame: &Dataset,
        shared: Option<&Dataset>,
    ) -> Option<EnhancedPetCoordinate> {
        let attr = match self.group {
            Some(group) => one_item(frame, group)
                .or_else(|| shared.and_then(|obj| one_item(obj, group)))?
                .element(self.attribute)
                .ok()?,
            None => frame.element(self.attribute).ok()?,
        };
        match self.attribute {
            TEMPORAL => attr
                .to_num::<u32>()
                .ok()
                .filter(|v| *v > 0)
                .map(EnhancedPetCoordinate::TemporalPosition),
            Tag {
                group: 0x0020,
                element: 0x9241 | 0x9245,
            } => {
                let percent = attr.to_num::<f64>().ok()?;
                (0.0..=100.0).contains(&percent).then(|| {
                    EnhancedPetCoordinate::CyclePhase(Dimensionless::from_base(percent / 100.0))
                })
            }
            Tag {
                group: 0x0020,
                element: 0x9246 | 0x9248,
            } => {
                let percent = attr.to_num::<f64>().ok()?;
                percent.is_finite().then(|| {
                    EnhancedPetCoordinate::RespiratoryAmplitude(Dimensionless::from_base(
                        percent / 100.0,
                    ))
                })
            }
            Tag {
                group: 0x0020,
                element: 0x9153 | 0x9154 | 0x9155 | 0x9252 | 0x9255 | 0x9257,
            } => {
                let delay = attr.to_num::<f64>().ok()?;
                delay.is_finite().then(|| {
                    EnhancedPetCoordinate::TriggerDelay(Time::from_unit::<Millisecond>(delay))
                })
            }
            _ => attr
                .to_str()
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
                .map(EnhancedPetCoordinate::Label),
        }
    }
}

type SpatialPlanes = BTreeMap<Vec<u32>, FrameAddress>;
type Partitions = BTreeMap<Vec<u32>, (Vec<EnhancedPetDimension>, SpatialPlanes)>;

/// Group by nonspatial ordinals before sorting each volume by patient position.
/// Source-local addresses preserve encoding and calibration across concatenations.
pub(super) fn frame_groups(
    sources: &[FrameSource<'_>],
    ordered_members: &[usize],
) -> Result<Vec<PetFrameGroup>> {
    let mut partitions = Partitions::new();
    for &source in ordered_members {
        let instance = &sources[source];
        if !partition_instance(&mut partitions, source, instance)? {
            ensure!(
                sources.len() == 1,
                "Enhanced PET concatenation requires DimensionIndexSequence"
            );
            return Ok(vec![PetFrameGroup {
                dimensions: Vec::new(),
                // A static acquisition can also be stored in descending order.
                // Use the same address permutation as the scalar volume reader,
                // before decoding stored values, transforms and padding.
                frames: super::reader::ascending_frame_order(instance).unwrap_or_else(|| {
                    (0..instance.info.n_frames)
                        .map(|local| FrameAddress { source, local })
                        .collect()
                }),
            }]);
        }
    }
    partitions
        .into_values()
        .map(|(dimensions, planes)| {
            let frames = order_planes(planes, sources)?;
            Ok(PetFrameGroup { dimensions, frames })
        })
        .collect()
}

fn partition_instance(
    partitions: &mut Partitions,
    source: usize,
    instance: &FrameSource<'_>,
) -> Result<bool> {
    let FrameSource {
        obj, path, info, ..
    } = instance;
    let dynamic = obj
        .element(Tag::new(0x0008, 0x0008))
        .ok()
        .and_then(|element| element.to_str().ok())
        .is_some_and(|value| {
            value
                .split('\\')
                .nth(2)
                .is_some_and(|v| v.trim() == "DYNAMIC")
        });
    let gated = items(obj, PER_FRAME)
        .into_iter()
        .flatten()
        .chain(items(obj, SHARED).into_iter().flatten())
        .any(|group| {
            group.element(Tag::new(0x0018, 0x9118)).is_ok()
                || group.element(Tag::new(0x0020, 0x9253)).is_ok()
        });
    if obj.element(DIMENSIONS).is_err() {
        reject_temporal_organization(path, obj)?;
        ensure!(
            !dynamic && !gated,
            "Dynamic or gated Enhanced PET requires DimensionIndexSequence in {path:?}"
        );
        return Ok(false);
    }
    let axes = items(obj, DIMENSIONS)
        .context("Enhanced PET DimensionIndexSequence must be a sequence")?
        .iter()
        .map(|item| {
            Ok(Axis {
                attribute: single_tag(item, POINTER)?,
                group: item
                    .element(GROUP)
                    .ok()
                    .map(|_| single_tag(item, GROUP))
                    .transpose()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !axes.is_empty(),
        "Enhanced PET DimensionIndexSequence is empty"
    );
    ensure!(
        !dynamic || axes.iter().any(|axis| axis.attribute == TEMPORAL),
        "Dynamic Enhanced PET must index Temporal Position"
    );
    ensure!(
        !gated
            || axes.iter().any(|axis| !matches!(
                axis.attribute,
                IN_STACK
                    | POSITION
                    | TEMPORAL
                    | Tag {
                        group: 0x0020,
                        element: 0x9056
                    }
            )),
        "Gated Enhanced PET has no timing or gate dimension"
    );
    let spatial: Vec<_> = axes
        .iter()
        .enumerate()
        .filter_map(|(i, axis)| matches!(axis.attribute, IN_STACK | POSITION).then_some(i))
        .collect();
    let groups = items(obj, PER_FRAME)
        .context("Enhanced PET dimensions require per-frame functional groups")?;
    ensure!(
        groups.len() == info.n_frames,
        "Enhanced PET per-frame group count must equal NumberOfFrames"
    );
    ensure!(
        !spatial.is_empty(),
        "Enhanced PET dimensions require an in-stack or patient-position axis"
    );
    let shared = one_item(obj, SHARED);
    for (index, frame) in groups.iter().enumerate() {
        let content =
            one_item(frame, CONTENT).context("Enhanced PET frame is missing Frame Content")?;
        let ordinals = content.element(INDICES)?.to_numbers::<u32>()?;
        ensure!(
            ordinals.len() == axes.len() && !ordinals.contains(&0),
            "Enhanced PET frame {index} has invalid Dimension Index Values"
        );
        let key: Vec<_> = ordinals
            .iter()
            .enumerate()
            .filter_map(|(i, &ordinal)| (!spatial.contains(&i)).then_some(ordinal))
            .collect();
        let plane: Vec<_> = spatial.iter().map(|&i| ordinals[i]).collect();
        let (_, planes) = partitions.entry(key).or_insert_with(|| {
            let dimensions = axes
                .iter()
                .enumerate()
                .filter(|(i, _)| !spatial.contains(i))
                .map(|(i, axis)| EnhancedPetDimension {
                    attribute: axis.attribute,
                    ordinal: ordinals[i],
                    coordinate: axis.coordinate(frame, shared),
                })
                .collect();
            (dimensions, BTreeMap::new())
        });
        ensure!(
            planes
                .insert(
                    plane,
                    FrameAddress {
                        source,
                        local: index
                    }
                )
                .is_none(),
            "Enhanced PET volume contains duplicate spatial indices"
        );
    }
    Ok(true)
}

fn order_planes(planes: SpatialPlanes, sources: &[FrameSource<'_>]) -> Result<Vec<FrameAddress>> {
    if planes.len() < 2 {
        return Ok(planes.into_values().collect());
    }
    let orientation_and_spacing = |address: FrameAddress| {
        let source = &sources[address.source];
        let frame = &source.geometry[address.local];
        (
            frame.image_orientation.or(source.info.image_orientation),
            frame.pixel_spacing.or(source.info.pixel_spacing),
        )
    };
    let first = *planes
        .first_key_value()
        .expect("at least two spatial frames")
        .1;
    let (iop, spacing) = orientation_and_spacing(first);
    let normal = iop
        .and_then(slice_normal_from_iop)
        .context("Missing or invalid Enhanced PET orientation")?;
    let mut positions = planes
        .into_values()
        .map(|address| {
            ensure!(
                orientation_and_spacing(address) == (iop, spacing),
                "Enhanced PET geometry changes within one volume"
            );
            let frame = &sources[address.source].geometry[address.local];
            let position = frame
                .image_position
                .context("Enhanced PET slice lacks patient position")?;
            let projected = super::geometry::project_position(position, normal);
            ensure!(
                projected.as_base().is_finite(),
                "Enhanced PET slice has a nonfinite position"
            );
            Ok((projected, address, position))
        })
        .collect::<Result<Vec<_>>>()?;
    positions.sort_by(|a, b| a.0.as_base().total_cmp(b.0.as_base()));
    ensure!(
        positions.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "Enhanced PET volume contains duplicate patient slice positions"
    );
    // A reconstruction uses one in-plane origin for every depth. Compare
    // with the actual first plane after sorting, not successive pairs (small
    // per-step shifts can accumulate). Whole-phase translations are valid.
    let origin = positions[0].2;
    ensure!(
        positions
            .iter()
            .all(|&(_, _, p)| transverse_offset(origin, p, normal) <= COLLINEAR_TOLERANCE),
        "Enhanced PET has unsupported in-plane displacement within one volume"
    );
    Ok(positions
        .into_iter()
        .map(|(_, address, _)| address)
        .collect())
}
