//! Select one enhanced MR acquisition without splitting the source into synthetic objects.

use super::super::{
    geometry::millimetres,
    pet_dimensions::{
        items, one_item, single_tag, CONTENT, DIMENSIONS, INDICES, IN_STACK, PER_FRAME, POINTER,
        POSITION, TEMPORAL,
    },
};
use super::frame_source::{FrameAddress, FrameSource};
use super::volume::{decode_spatial_frames, MultiFrameVolume};
use crate::format::dicom::reader::{
    geometry::{analyze_slice_spacing, dot, SpacingUniformity},
    slice_normal_from_iop, DicomReadBudget,
};
use anyhow::{ensure, Context, Result};
use ritk_dicom::dataset::{PrimitiveValue, Value};
use ritk_dicom::{parse_bytes_with_budget, tags, DicomTag as Tag, NativeBackend};
use std::{collections::BTreeMap, path::Path};

const MR: &str = "1.2.840.10008.5.1.4.1.1.4.1";
const ECHO: Tag = Tag::new(0x0018, 0x9082);

/// A spatial volume within one Enhanced MR SOP instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MrStack {
    /// A non-identifying dimension summary.
    pub label: String,
    /// Zero-based object-local frame numbers in ascending patient-plane order.
    pub frames: Vec<usize>,
    /// All planes share positive in-plane spacing.
    pub spacing_valid: bool,
    /// Plane centres establish a regular spatial grid.
    pub depth_valid: bool,
    instance: arrayvec::ArrayString<64>,
    key: Vec<u32>,
}

/// Partition one Enhanced MR object by non-spatial Dimension Index Values.
/// An empty list leaves unindexed spatial images to the standard reader.
///
/// # Errors
/// Rejects invalid frame counts, dimensions, layouts or spatial geometry.
pub fn mr_stacks(bytes: &[u8]) -> Result<Vec<MrStack>> {
    mr_stacks_with_budget(bytes, &DicomReadBudget::DEFAULT)
}

/// Inspect Enhanced MR groups within explicit limits.
/// # Errors
/// Rejects invalid objects, geometry or excessive encoded data.
pub fn mr_stacks_with_budget(bytes: &[u8], budget: &DicomReadBudget) -> Result<Vec<MrStack>> {
    inspect(bytes, budget, |_, stacks| Ok(stacks))
}

/// Open the first indexed MR stack without parsing the source twice.
/// An unindexed object has no selection and returns `None`.
///
/// # Errors
/// Rejects invalid objects and spatial geometry or failed frame decoding.
pub fn load_initial_mr_stack(bytes: &[u8]) -> Result<Option<(MrStack, MultiFrameVolume)>> {
    load_initial_mr_stack_with_budget(bytes, &DicomReadBudget::DEFAULT)
}

/// Open the first indexed MR stack under explicit limits.
/// # Errors
/// Rejects invalid frames, geometry, resource or decode failures.
pub fn load_initial_mr_stack_with_budget(
    bytes: &[u8],
    budget: &DicomReadBudget,
) -> Result<Option<(MrStack, MultiFrameVolume)>> {
    inspect(bytes, budget, |source, stacks| {
        let Some(stack) = stacks.into_iter().next() else {
            return Ok(None);
        };
        let volume = decode(source, &stack, budget)?;
        Ok(Some((stack, volume)))
    })
}

/// Revalidate a catalog selection, including object and dimension identity, before decoding.
///
/// # Errors
/// Rejects changed identity or frame grouping, malformed inputs and pixel decode errors.
pub fn load_selected_mr_stack(bytes: &[u8], selection: &MrStack) -> Result<MultiFrameVolume> {
    load_selected_mr_stack_with_budget(bytes, selection, &DicomReadBudget::DEFAULT)
}

/// Validate and decode a spatial MR group within a caller-supplied preview budget.
///
/// # Errors
/// Rejects changed selection, invalid frames or excessive memory requirements.
pub fn load_selected_mr_stack_with_budget(
    bytes: &[u8],
    selection: &MrStack,
    budget: &DicomReadBudget,
) -> Result<MultiFrameVolume> {
    inspect(bytes, budget, |source, stacks| {
        let stack = stacks
            .iter()
            .find(|&s| s == selection)
            .context("Enhanced MR selection no longer matches this object")?;
        decode(source, stack, budget)
    })
}

fn decode(
    source: FrameSource<'_>,
    stack: &MrStack,
    budget: &DicomReadBudget,
) -> Result<MultiFrameVolume> {
    let frames: Vec<_> = stack
        .frames
        .iter()
        .map(|&local| FrameAddress { source: 0, local })
        .collect();
    decode_spatial_frames(
        &[source],
        budget,
        Some(&frames),
        &crate::CtStackPolicy::default(),
    )
}

fn inspect<T>(
    bytes: &[u8],
    budget: &DicomReadBudget,
    consume: impl FnOnce(FrameSource<'_>, Vec<MrStack>) -> Result<T>,
) -> Result<T> {
    budget.checked_retained_bytes(bytes.len())?;
    let obj = parse_bytes_with_budget::<NativeBackend>(bytes, &budget.parser())?;
    ensure!(
        obj.element(tags::SOP_CLASS_UID)?
            .to_str()?
            .trim_end_matches([' ', '\0'])
            == MR,
        "Expected Enhanced MR"
    );
    let count = obj.element(Tag::new(0x28, 8))?.to_num::<usize>()?;
    let indexed = obj.get(DIMENSIONS).is_some();
    if indexed {
        ensure!(
            count > 0 && items(&obj, PER_FRAME).is_some_and(|f| f.len() == count),
            "Enhanced MR per-frame count mismatch"
        );
    }
    budget.checked_decoded_bytes(
        count
            .checked_mul(size_of::<super::super::types::PerFrameInfo>())
            .context("Enhanced MR metadata size overflow")?,
    )?;
    let source = FrameSource::read(Path::new("Enhanced MR"), &obj, budget)?;
    ensure!(
        source.info.n_frames == count,
        "Invalid Enhanced MR frame count"
    );
    let stacks = if indexed {
        partition(&source)?
    } else {
        Vec::new()
    };
    consume(source, stacks)
}

fn partition(source: &FrameSource<'_>) -> Result<Vec<MrStack>> {
    let obj = source.obj;
    let instance = crate::format::dicom::identity::optional_uid(obj, tags::SOP_INSTANCE_UID)?
        .context("Enhanced MR requires a SOP Instance UID")?;
    let axes = items(obj, DIMENSIONS)
        .context("Invalid Enhanced MR dimensions")?
        .iter()
        .map(|item| single_tag(item, POINTER))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        axes.iter().any(|&a| matches!(a, IN_STACK | POSITION)),
        "Enhanced MR needs a spatial dimension"
    );
    let groups = items(obj, PER_FRAME).context("Missing MR frame groups")?;
    let mut stacks = BTreeMap::<Vec<u32>, Vec<usize>>::new();
    for (index, group) in groups.iter().enumerate() {
        let content = one_item(group, CONTENT).context("Missing MR frame content")?;
        let Value::Primitive(PrimitiveValue::U32(values)) = content.element(INDICES)?.value()
        else {
            anyhow::bail!("Invalid Enhanced MR dimension index representation")
        };
        ensure!(
            values.len() == axes.len(),
            "MR dimension index count mismatch"
        );
        let mut key = Vec::with_capacity(values.len());
        for (&tag, &value) in axes.iter().zip(values.iter()) {
            // Philips uses zero-based ordinals for private component dimensions.
            ensure!(
                value != 0 || tag.group % 2 == 1,
                "Invalid Enhanced MR dimension index"
            );
            if !matches!(tag, IN_STACK | POSITION) {
                key.push(value);
            }
        }
        stacks.entry(key).or_default().push(index);
    }
    let mut output = Vec::with_capacity(stacks.len());
    for (ordinal, (key, mut frames)) in stacks.into_iter().enumerate() {
        let (spacing_valid, depth_valid) = order(source, &mut frames)?;
        let mut label = format!("MR {}", ordinal + 1);
        let coords = axes
            .iter()
            .filter(|&&t| !matches!(t, IN_STACK | POSITION))
            .zip(&key);
        for (&tag, &value) in coords {
            match tag {
                TEMPORAL => label.push_str(&format!(" · time {value}")),
                ECHO => label.push_str(&format!(" · echo {value}")),
                _ => {}
            }
        }
        if let Some(component) = one_item(&groups[frames[0]], Tag::new(0x18, 0x9226))
            .and_then(|s| s.get(Tag::new(8, 0x9208)))
            .and_then(|e| e.to_str().ok())
            && matches!(
                component.trim(),
                "MAGNITUDE" | "PHASE" | "REAL" | "IMAGINARY"
            )
        {
            label.push_str(" · ");
            label.push_str(component.trim());
        }
        output.push(MrStack {
            label,
            frames,
            spacing_valid,
            depth_valid,
            instance,
            key,
        });
    }
    Ok(output)
}

fn order(source: &FrameSource<'_>, frames: &mut [usize]) -> Result<(bool, bool)> {
    let first = &source.geometry[frames[0]];
    let iop = first
        .image_orientation
        .or(source.info.image_orientation)
        .context("Missing Enhanced MR orientation")?;
    let [a, b, c, d, e, f] = iop;
    let (x, y) = ([a, b, c], [d, e, f]);
    ensure!(
        (dot(x, x) - 1.).abs() < 0.002 && (dot(y, y) - 1.).abs() < 0.002 && dot(x, y).abs() < 0.001,
        "Invalid Enhanced MR direction cosines"
    );
    let normal = slice_normal_from_iop(iop).context("Invalid Enhanced MR orientation")?;
    let spacing = first.pixel_spacing.or(source.info.pixel_spacing);
    let spacing_valid =
        spacing.is_some_and(|s| millimetres(s).iter().all(|&p| p > 0. && p.is_finite()));
    let origin = millimetres(
        first
            .image_position
            .context("Missing Enhanced MR position")?,
    );
    let mut sorted = Vec::with_capacity(frames.len());
    for &local in frames.iter() {
        let f = &source.geometry[local];
        ensure!(
            f.image_orientation.or(source.info.image_orientation) == Some(iop)
                && f.pixel_spacing.or(source.info.pixel_spacing) == spacing,
            "Inconsistent geometry within Enhanced MR stack"
        );
        let slope = f.rescale_slope.unwrap_or(source.info.rescale_slope) as f32;
        let intercept = f.rescale_intercept.unwrap_or(source.info.rescale_intercept) as f32;
        ensure!(
            slope.is_finite() && slope != 0.0 && intercept.is_finite(),
            "Invalid MR frame rescale"
        );
        let p = millimetres(f.image_position.context("Missing Enhanced MR position")?);
        let delta = std::array::from_fn(|k| p[k] - origin[k]);
        let z = dot(delta, normal);
        ensure!(
            z.is_finite() && (0..3).all(|k| (delta[k] - z * normal[k]).abs() < 0.01),
            "Enhanced MR stack has in-plane shifts"
        );
        sorted.push((z, local));
    }
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let positions = sorted
        .into_iter()
        .zip(frames.iter_mut())
        .map(|((z, local), slot)| {
            *slot = local;
            z
        })
        .collect::<Vec<_>>();
    let depth_valid = positions.len() > 1
        && analyze_slice_spacing(&positions)?.spacing_uniformity == SpacingUniformity::Uniform;
    Ok((spacing_valid, depth_valid))
}

#[cfg(test)]
#[test]
#[ignore = "set DCM_QA_ENH to neurolabusc/dcm_qa_enh checkout 5b42d0a"]
fn enhanced_mr_public_reference() -> Result<()> {
    // FNV-1a over pydicom 3.0.2 float32 LE samples, nonspatial index tuple
    // first, then ascending dot(IPP, cross(IOP axes)), applying each frame's
    // own transform or its shared functional group transform.
    let root = std::path::PathBuf::from(std::env::var("DCM_QA_ENH")?).join("In");
    for (name, count, depth, hash) in [
        ("Canon/DTI_PA", 13, 40, 0x4ee7daeac50e298d),
        ("Philips/IM_0006_T1", 2, 32, 0x1b12dbd272fa8fa4),
        ("Philips/IM_0027_fMAP", 2, 32, 0xf2e489bac680f150),
        ("Philips/IM_0035_fMRI", 8, 32, 0x708eeea0a0373d98),
        ("Siemens/XA10/6_1", 1, 6, 0x3704521dab9ceeeb),
        ("Siemens/XA10/6_2", 1, 6, 0xb9d6608db1f3d5bf),
        ("Siemens/XA10/6_3", 1, 6, 0x9447c22984a58801),
        ("Siemens/XA10/6_4", 1, 6, 0x2e2fb54ea7672be2),
    ] {
        let bytes = std::fs::read(root.join(format!("{name}.dcm")))?;
        let stacks = mr_stacks(&bytes)?;
        assert_eq!(stacks.len(), count, "{name}");
        let mut actual = 0xcbf29ce484222325u64;
        for stack in stacks {
            assert_eq!(stack.frames.len(), depth);
            assert!(stack.depth_valid && stack.spacing_valid);
            let vol = load_selected_mr_stack(&bytes, &stack)?;
            assert_eq!(vol.shape[0], depth);
            actual = vol
                .data
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .fold(actual, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                });
        }
        assert_eq!(actual, hash, "{name}");
    }
    Ok(())
}
