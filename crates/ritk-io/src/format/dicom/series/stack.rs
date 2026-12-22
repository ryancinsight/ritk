//! Split one Series Instance UID into echo, phase, acquisition, and diffusion stacks.
//!
//! Echo, phase, and diffusion always separate stacks. AcquisitionNumber
//! separates them only when two instances with different numbers share a
//! patient position. Distinct positions stay one volume. A label is emitted
//! only for components that vary.

use std::collections::HashMap;
use std::path::PathBuf;

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::Result;
use arrayvec::ArrayString;
use ritk_dicom::DicomTag;

use super::types::{AcquisitionStackKey, DicomSeriesInfo};

pub(super) const SERIES_NUMBER: DicomTag = DicomTag::new(0x0020, 0x0011);
pub(super) const ECHO_NUMBERS: DicomTag = DicomTag::new(0x0018, 0x0086);
pub(super) const TEMPORAL_POSITION_IDENTIFIER: DicomTag = DicomTag::new(0x0020, 0x0100);
pub(super) const ACQUISITION_NUMBER: DicomTag = DicomTag::new(0x0020, 0x0012);
pub(super) const DIFFUSION_B_VALUE: DicomTag = DicomTag::new(0x0018, 0x9087);
pub(super) const DIFFUSION_GRADIENT_ORIENTATION: DicomTag = DicomTag::new(0x0018, 0x9089);
pub(super) const IMAGE_POSITION_PATIENT: DicomTag = DicomTag::new(0x0020, 0x0032);
pub(super) mod contrast;
mod diffusion;
mod repeats;
pub(super) mod views;
pub(super) use diffusion::DiffusionAttribute;
use diffusion::{diffusion_scalar, parse_diffusion_direction};
/// Two patient positions closer than this are the same plane.
const COINCIDENT_POSITION_MM: f64 = 0.01;

pub(super) struct CatalogInstance {
    pub(super) number: Option<i32>,
    pub(super) location: Option<f64>,
    pub(super) orientation: Option<[f64; 6]>,
    pub(super) contrast: contrast::Contrast,
    pub(super) secondary_capture: bool,
    pub(super) uid: ArrayString<64>,
    pub(super) description: String,
    pub(super) modality: ArrayString<16>,
    pub(super) patient_id: String,
    pub(super) series_number: Option<i32>,
    pub(super) stack: AcquisitionStackKey,
    /// Image Position (Patient), when the three decimal components parse.
    pub(super) position: Option<[Length; 3]>,
    pub(super) path: PathBuf,
}

pub(super) fn acquisition_stack_key(
    echo_numbers: Option<&str>,
    temporal_position: Option<&str>,
    acquisition_number: Option<&str>,
    diffusion_b_value: Option<DiffusionAttribute<'_>>,
    diffusion_direction: Option<DiffusionAttribute<'_>>,
) -> Result<AcquisitionStackKey> {
    Ok(AcquisitionStackKey {
        view: views::View::default(),
        isolated: None,
        repeat: None,
        contrast: Default::default(),
        echoes: integer_list(echo_numbers, "EchoNumbers")?,
        temporal_position: single_integer(temporal_position, "TemporalPositionIdentifier")?,
        acquisition_number: single_integer(acquisition_number, "AcquisitionNumber")?,
        diffusion_b_value: diffusion_scalar(diffusion_b_value, "Diffusion b-value")?,
        diffusion_direction: parse_diffusion_direction(diffusion_direction)?,
    })
}

pub(super) fn parse_series_number(text: Option<&str>) -> Result<Option<i32>> {
    single_integer(text, "SeriesNumber")
}

pub(super) fn parse_patient_position(text: Option<&str>) -> Option<[Length; 3]> {
    let text = text.map(str::trim).filter(|text| !text.is_empty())?;
    let mut parts = text.split('\\');
    let coordinates = [parts.next()?, parts.next()?, parts.next()?];
    if parts.next().is_some() {
        return None;
    }
    let mut lengths = [Length::from_unit::<Millimeter>(0.0); 3];
    for (index, component) in coordinates.into_iter().enumerate() {
        let millimetres = component.trim().parse::<f64>().ok()?;
        if !millimetres.is_finite() {
            return None;
        }
        lengths[index] = Length::from_unit::<Millimeter>(millimetres);
    }
    Some(lengths)
}

pub(super) fn partition_catalog_instances(
    mut instances: Vec<CatalogInstance>,
) -> Vec<DicomSeriesInfo> {
    resolve_stacks(&mut instances);
    let mut groups: Vec<Group> = Vec::new();
    // Ambiguous MR series can yield one group per image.
    let mut indices = HashMap::new();
    for instance in instances {
        let key = (
            instance.uid,
            instance.stack.clone(),
            instance.secondary_capture,
        );
        let index = *indices.entry(key).or_insert(groups.len());
        if let Some(group) = groups.get_mut(index) {
            group.missing_position |= instance.position.is_none();
            if group.common_position != instance.position {
                group.common_position = None;
            }
            group.paths.push(instance.path);
            continue;
        }
        groups.push(Group {
            secondary_capture: instance.secondary_capture,
            common_position: instance.position,
            missing_position: instance.position.is_none(),
            uid: instance.uid,
            description: instance.description,
            modality: instance.modality,
            patient_id: instance.patient_id,
            series_number: instance.series_number,
            stack: instance.stack,
            paths: vec![instance.path],
        });
    }

    drop(indices);
    let mut by_uid: HashMap<ArrayString<64>, Vec<usize>> = HashMap::new();
    for (index, group) in groups.iter().enumerate() {
        by_uid.entry(group.uid).or_default().push(index);
    }
    let mut qualifiers = vec![None; groups.len()];
    for indices in by_uid.values() {
        let keys: Vec<_> = indices
            .iter()
            .map(|index| groups[*index].stack.clone())
            .collect::<Vec<_>>();
        for (index, qualifier) in indices.iter().zip(stack_qualifiers(&keys)) {
            qualifiers[*index] = qualifier;
        }
    }

    let mut output = Vec::with_capacity(groups.len());
    for (mut group, qualifier) in groups.into_iter().zip(qualifiers) {
        group.paths.sort();
        // A CT surview can contain multiple exposures at exactly one IPP.
        // Secondary captures can mix dose sheets and screenshots of arbitrary
        // sizes. Expose each image independently without inventing spacing.
        let split = group.paths.len() > 1
            && group.modality.as_str() == "CT"
            && ((group.secondary_capture && group.missing_position)
                || group.common_position.is_some());
        let mut entry = DicomSeriesInfo {
            series_instance_uid: group.uid,
            series_description: group.description,
            modality: group.modality,
            patient_id: group.patient_id,
            file_paths: group.paths,
            series_number: group.series_number,
            stack_key: group.stack,
            stack_qualifier: qualifier,
            mr_stack: None,
            source_index: None,
        };
        if split {
            let kind = if group.secondary_capture {
                "secondary capture"
            } else {
                "same-position image"
            };
            tracing::warn!(
                count = entry.file_paths.len(),
                kind,
                "Opening CT images as separate catalog entries"
            );
            for (i, path) in std::mem::take(&mut entry.file_paths)
                .into_iter()
                .enumerate()
            {
                let label = format!("{kind} {}", i + 1);
                output.push(DicomSeriesInfo {
                    file_paths: vec![path],
                    stack_qualifier: Some(match &entry.stack_qualifier {
                        Some(prefix) => format!("{prefix} · {label}"),
                        None => label,
                    }),
                    ..entry.clone()
                });
            }
        } else {
            output.push(entry);
        }
    }
    output
}

pub(super) fn stack_qualifiers(keys: &[AcquisitionStackKey]) -> Vec<Option<String>> {
    let Some(first) = keys.first() else {
        return Vec::new();
    };
    if keys.iter().all(|key| key == first) {
        return vec![None; keys.len()];
    }
    let view_varies = keys.iter().any(|key| key.view != first.view);
    let echo_varies = keys.iter().any(|key| key.echoes != first.echoes);
    let temporal_varies = keys
        .iter()
        .any(|key| key.temporal_position != first.temporal_position);
    let acquisition_varies = keys
        .iter()
        .any(|key| key.acquisition_number != first.acquisition_number);
    let b_value_varies = keys
        .iter()
        .any(|key| key.diffusion_b_value != first.diffusion_b_value);
    let direction_varies = keys
        .iter()
        .any(|key| key.diffusion_direction != first.diffusion_direction);
    keys.iter()
        .map(|key| {
            Some(qualifier_text(
                key,
                view_varies,
                echo_varies,
                temporal_varies,
                acquisition_varies,
                b_value_varies,
                direction_varies,
            ))
        })
        .collect()
}

fn qualifier_text(
    key: &AcquisitionStackKey,
    view_varies: bool,
    echo_varies: bool,
    temporal_varies: bool,
    acquisition_varies: bool,
    b_value_varies: bool,
    direction_varies: bool,
) -> String {
    let mut parts = Vec::new();
    if view_varies {
        parts.push(key.view.label());
    }
    if echo_varies {
        parts.push(if key.echoes.is_empty() {
            "echo unspecified".to_owned()
        } else {
            let mut text = String::from("echo ");
            for (index, echo) in key.echoes.iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }
                text.push_str(&echo.to_string());
            }
            text
        });
    }
    if temporal_varies {
        parts.push(match key.temporal_position {
            Some(position) => format!("phase {position}"),
            None => "phase unspecified".to_owned(),
        });
    }
    if acquisition_varies {
        parts.push(match key.acquisition_number {
            Some(number) => format!("acquisition {number}"),
            None => "acquisition unspecified".to_owned(),
        });
    }
    if b_value_varies {
        parts.push(match key.diffusion_b_value {
            Some(value) => format!("b {}", format_micro(value)),
            None => "b unspecified".to_owned(),
        });
    }
    if direction_varies {
        parts.push(match key.diffusion_direction {
            Some(direction) => format!(
                "direction {},{},{}",
                format_micro(direction[0]),
                format_micro(direction[1]),
                format_micro(direction[2])
            ),
            None => "direction unspecified".to_owned(),
        });
    }
    if let Some(i) = key.isolated {
        parts.push(format!("uncertain MR position · individual image {i}"));
    }
    if let Some(n) = key.repeat {
        parts.push(format!("inferred repeat {n} · verify grouping"));
    }
    key.contrast.append(&mut parts);
    parts.join(" · ")
}

fn format_micro(value: i64) -> String {
    let negative = value < 0;
    let magnitude = value.unsigned_abs();
    let whole = magnitude / 1_000_000;
    let fraction = magnitude % 1_000_000;
    let mut text = if fraction == 0 {
        whole.to_string()
    } else {
        let mut digits = format!("{fraction:06}");
        while digits.ends_with('0') {
            digits.pop();
        }
        format!("{whole}.{digits}")
    };
    if negative {
        text.insert(0, '-');
    }
    text
}

fn integer_list(text: Option<&str>, name: &str) -> Result<Vec<i32>> {
    let Some(text) = text else {
        return Ok(Vec::new());
    };
    let mut values = Vec::new();
    for component in text.split('\\') {
        let component = component.trim();
        if component.is_empty() {
            continue;
        }
        match component.parse::<i32>() {
            Ok(value) => values.push(value),
            Err(error) => {
                tracing::warn!(%error, tag = name, "optional DICOM grouping tag is not an integer; treating it as absent");
                return Ok(Vec::new());
            }
        }
    }
    Ok(values)
}

fn single_integer(text: Option<&str>, name: &str) -> Result<Option<i32>> {
    let Some(text) = text.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    if text.contains('\\') {
        tracing::warn!(
            tag = name,
            "optional DICOM grouping tag has several values; treating it as absent"
        );
        return Ok(None);
    }
    match text.parse::<i32>() {
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            tracing::warn!(%error, tag = name, "optional DICOM grouping tag is not an integer; treating it as absent");
            Ok(None)
        }
    }
}

pub(super) fn resolve_stacks(instances: &mut [CatalogInstance]) {
    views::resolve(instances);
    relax_acquisition_without_coincident_positions(instances);
    contrast::resolve(instances);
    repeats::resolve(instances);
    isolate_ambiguous(instances);
}

// Run only on affected UIDs after separating contrasts. Both folder and
// dropped-file catalogs must retain every image when a grid cannot be fit.
fn isolate_ambiguous(instances: &mut [CatalogInstance]) {
    use crate::format::dicom::reader::scan::mr_order::{plan, Plane};
    if !instances
        .iter()
        .any(|i| i.modality.as_str() == "MR" && i.position.is_none())
    {
        return;
    }
    let mut groups = HashMap::new();
    for (index, item) in instances
        .iter()
        .enumerate()
        .filter(|(_, i)| i.modality.as_str() == "MR")
    {
        groups
            .entry((item.uid, item.stack.clone()))
            .or_insert_with(Vec::new)
            .push(index);
    }
    for indices in groups.into_values() {
        if indices.iter().all(|&i| instances[i].position.is_none())
            || indices.iter().all(|&i| instances[i].position.is_some())
        {
            continue;
        }
        let mut planes = indices
            .iter()
            .map(|&i| {
                let item = &instances[i];
                Plane {
                    position: item.position.map(|p| p.map(|l| l.in_unit::<Millimeter>())),
                    orientation: item.orientation,
                    location: item.location,
                    number: item.number,
                }
            })
            .collect::<Vec<_>>();
        if plan(&mut planes).is_none() {
            for (number, i) in indices.into_iter().enumerate() {
                instances[i].stack.isolated = Some(number + 1);
            }
        }
    }
}

fn relax_acquisition_without_coincident_positions(instances: &mut [CatalogInstance]) {
    let mut buckets: HashMap<(ArrayString<64>, AcquisitionStackKey), Vec<usize>> = HashMap::new();
    for (index, instance) in instances.iter().enumerate() {
        let mut identity = instance.stack.clone();
        identity.acquisition_number = None;
        buckets
            .entry((instance.uid, identity))
            .or_default()
            .push(index);
    }
    for indices in buckets.values() {
        if acquisitions_share_a_position(instances, indices) {
            continue;
        }
        for index in indices {
            instances[*index].stack.acquisition_number = None;
        }
    }
}

fn acquisitions_share_a_position(instances: &[CatalogInstance], indices: &[usize]) -> bool {
    if indices.iter().all(|&i| {
        instances[i].stack.acquisition_number == instances[indices[0]].stack.acquisition_number
    }) {
        return false;
    }
    for (offset, left_index) in indices.iter().enumerate() {
        for right_index in indices.iter().skip(offset + 1) {
            let left = &instances[*left_index];
            let right = &instances[*right_index];
            if left.stack.acquisition_number == right.stack.acquisition_number {
                continue;
            }
            let (Some(left_position), Some(right_position)) = (left.position, right.position)
            else {
                continue;
            };
            if positions_coincide(left_position, right_position) {
                return true;
            }
        }
    }
    false
}

fn positions_coincide(left: [Length; 3], right: [Length; 3]) -> bool {
    let distance = left
        .into_iter()
        .zip(right)
        .map(|(left, right)| {
            let delta = left.in_unit::<Millimeter>() - right.in_unit::<Millimeter>();
            delta * delta
        })
        .sum::<f64>();
    distance <= COINCIDENT_POSITION_MM * COINCIDENT_POSITION_MM
}

struct Group {
    secondary_capture: bool,
    common_position: Option<[Length; 3]>,
    missing_position: bool,
    uid: ArrayString<64>,
    description: String,
    modality: ArrayString<16>,
    patient_id: String,
    series_number: Option<i32>,
    stack: AcquisitionStackKey,
    paths: Vec<PathBuf>,
}

#[cfg(test)]
mod tests;
