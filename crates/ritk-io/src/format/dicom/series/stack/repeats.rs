//! Last resort for classic MR repeats without a temporal or diffusion key.
//! A complete rectangular sampling pattern is required. Do not infer a
//! timestamp, b-value or gradient from the ordinal.
use super::{positions_coincide, CatalogInstance};
use crate::format::dicom::reader::geometry::{dot, slice_normal_from_iop};
use aequitas::systems::si::units::Millimeter;
use std::collections::HashMap;

pub(super) fn resolve(items: &mut [CatalogInstance]) {
    let mut buckets = HashMap::new();
    for (i, v) in items
        .iter()
        .enumerate()
        .filter(|(_, v)| v.modality.as_str() == "MR")
    {
        buckets
            .entry((v.uid, v.stack.clone()))
            .or_insert_with(Vec::new)
            .push(i);
    }
    for mut indices in buckets.into_values() {
        if let Some(count) = rectangle(items, &mut indices) {
            for (rank, i) in indices.into_iter().enumerate() {
                items[i].stack.repeat = Some(rank % count + 1);
            }
        }
    }
}

// Compare instance numbers both across the planes of each repeat (a common
// stride) and across the repeats of each plane (another common stride).
// GE numbers a whole volume at a time. Philips can number by position.
fn rectangle(items: &[CatalogInstance], indices: &mut [usize]) -> Option<usize> {
    if indices.len() < 4 {
        return None;
    }
    // Avoid overriding an unresolved echo/component conflict with a
    // plausible numbering pattern. Grouping by contrast has already run.
    let contrast = items[indices[0]].contrast;
    let iop = items[indices[0]].orientation?;
    let normal = slice_normal_from_iop(iop)?;
    if !indices.iter().all(|&i| {
        let v = &items[i];
        v.contrast == contrast
            && v.number.is_some()
            && v.position.is_some()
            && v.orientation == Some(iop)
    }) {
        return None;
    }
    let pos = |i: usize| items[i].position.expect("validated position");
    let z = |i: usize| dot(pos(i).map(|x| x.in_unit::<Millimeter>()), normal);
    let number = |i: usize| i64::from(items[i].number.expect("validated number"));
    indices.sort_unstable_by(|&a, &b| z(a).total_cmp(&z(b)));
    let first = pos(indices[0]);
    let count = indices
        .iter()
        .position(|&i| !positions_coincide(pos(i), first))?;
    if count < 2 || !indices.len().is_multiple_of(count) {
        return None;
    }
    for plane in indices.chunks_exact_mut(count) {
        plane.sort_unstable_by_key(|&i| number(i));
        if !plane
            .iter()
            .all(|&i| positions_coincide(pos(i), pos(plane[0])))
        {
            return None;
        }
    }
    let origin = number(indices[0]);
    let repeat_step = number(indices[1]) - origin;
    let plane_step = number(indices[count]) - origin;
    let pitch = z(indices[count]) - z(indices[0]);
    if !pitch.is_finite()
        || pitch <= 0.01
        || !(repeat_step == 1 && plane_step.unsigned_abs() >= count as u64
            || plane_step.abs() == 1 && repeat_step >= (indices.len() / count) as i64)
    {
        return None;
    }
    for (r, plane) in indices.chunks_exact(count).enumerate() {
        let measured = pos(plane[0]);
        if (0..3).any(|axis| {
            let offset = (measured[axis] - first[axis]).in_unit::<Millimeter>();
            (offset - normal[axis] * pitch * r as f64).abs() > 0.01
        }) {
            return None;
        }
        for (c, &i) in plane.iter().enumerate() {
            if number(i) != origin + plane_step * r as i64 + repeat_step * c as i64 {
                return None;
            }
        }
    }
    Some(count)
}
