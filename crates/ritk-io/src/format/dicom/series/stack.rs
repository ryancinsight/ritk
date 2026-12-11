//! Split one Series Instance UID into echo, phase, and acquisition stacks.
//!
//! The key is (EchoNumbers, TemporalPositionIdentifier, AcquisitionNumber).
//! AcquisitionNumber is the fallback discriminator: its label is emitted only
//! when echo and phase do not already separate the instances. Instances that
//! share the whole key stay together, so a duplicated plane still fails the
//! single-stack spacing check.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use arrayvec::ArrayString;
use ritk_dicom::DicomTag;

use super::types::{AcquisitionStackKey, DicomSeriesInfo};

pub(super) const SERIES_NUMBER: DicomTag = DicomTag::new(0x0020, 0x0011);
pub(super) const ECHO_NUMBERS: DicomTag = DicomTag::new(0x0018, 0x0086);
pub(super) const TEMPORAL_POSITION_IDENTIFIER: DicomTag = DicomTag::new(0x0020, 0x0100);
pub(super) const ACQUISITION_NUMBER: DicomTag = DicomTag::new(0x0020, 0x0012);

pub(super) struct CatalogInstance {
    pub(super) uid: ArrayString<64>,
    pub(super) description: String,
    pub(super) modality: ArrayString<16>,
    pub(super) patient_id: String,
    pub(super) series_number: Option<i32>,
    pub(super) stack: AcquisitionStackKey,
    pub(super) path: PathBuf,
}

pub(super) fn acquisition_stack_key(
    echo_numbers: Option<&str>,
    temporal_position: Option<&str>,
    acquisition_number: Option<&str>,
) -> Result<AcquisitionStackKey> {
    Ok(AcquisitionStackKey {
        echoes: integer_list(echo_numbers, "EchoNumbers")?,
        temporal_position: single_integer(temporal_position, "TemporalPositionIdentifier")?,
        acquisition_number: single_integer(acquisition_number, "AcquisitionNumber")?,
    })
}

pub(super) fn parse_series_number(text: Option<&str>) -> Result<Option<i32>> {
    single_integer(text, "SeriesNumber")
}

pub(super) fn partition_catalog_instances(instances: Vec<CatalogInstance>) -> Vec<DicomSeriesInfo> {
    let mut groups: Vec<Group> = Vec::new();
    for instance in instances {
        if let Some(group) = groups
            .iter_mut()
            .find(|group| group.uid == instance.uid && group.stack == instance.stack)
        {
            group.paths.push(instance.path);
            continue;
        }
        groups.push(Group {
            uid: instance.uid,
            description: instance.description,
            modality: instance.modality,
            patient_id: instance.patient_id,
            series_number: instance.series_number,
            stack: instance.stack,
            paths: vec![instance.path],
        });
    }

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

    groups
        .into_iter()
        .zip(qualifiers)
        .map(|(mut group, qualifier)| {
            group.paths.sort();
            DicomSeriesInfo {
                series_instance_uid: group.uid,
                series_description: group.description,
                modality: group.modality,
                patient_id: group.patient_id,
                file_paths: group.paths,
                series_number: group.series_number,
                stack_key: group.stack,
                stack_qualifier: qualifier,
            }
        })
        .collect()
}

fn stack_qualifiers(keys: &[AcquisitionStackKey]) -> Vec<Option<String>> {
    let Some(first) = keys.first() else {
        return Vec::new();
    };
    if keys.iter().all(|key| key == first) {
        return vec![None; keys.len()];
    }
    let echo_varies = keys.iter().any(|key| key.echoes != first.echoes);
    let temporal_varies = keys
        .iter()
        .any(|key| key.temporal_position != first.temporal_position);
    let acquisition_varies = keys
        .iter()
        .any(|key| key.acquisition_number != first.acquisition_number);
    keys.iter()
        .map(|key| {
            Some(qualifier_text(
                key,
                echo_varies,
                temporal_varies,
                acquisition_varies,
            ))
        })
        .collect()
}

fn qualifier_text(
    key: &AcquisitionStackKey,
    echo_varies: bool,
    temporal_varies: bool,
    acquisition_varies: bool,
) -> String {
    let mut parts = Vec::new();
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
    parts.join(" · ")
}

fn integer_list(text: Option<&str>, name: &str) -> Result<Vec<i32>> {
    let Some(text) = text else {
        return Ok(Vec::new());
    };
    let mut values = Vec::new();
    for component in text.split('\\') {
        let component = component.trim();
        if !component.is_empty() {
            values.push(parse_is(component, name)?);
        }
    }
    Ok(values)
}

fn single_integer(text: Option<&str>, name: &str) -> Result<Option<i32>> {
    let Some(text) = text.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    if text.contains('\\') {
        bail!("DICOM {name} must contain one integer");
    }
    Ok(Some(parse_is(text, name)?))
}

fn parse_is(text: &str, name: &str) -> Result<i32> {
    text.parse::<i32>()
        .with_context(|| format!("invalid DICOM {name}"))
}

struct Group {
    uid: ArrayString<64>,
    description: String,
    modality: ArrayString<16>,
    patient_id: String,
    series_number: Option<i32>,
    stack: AcquisitionStackKey,
    paths: Vec<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::{acquisition_stack_key, stack_qualifiers};
    use crate::format::dicom::series::types::AcquisitionStackKey;

    fn key(echoes: &[i32], temporal: Option<i32>, acquisition: Option<i32>) -> AcquisitionStackKey {
        AcquisitionStackKey {
            echoes: echoes.to_vec(),
            temporal_position: temporal,
            acquisition_number: acquisition,
        }
    }

    #[test]
    fn uniform_keys_have_no_qualifier() {
        let keys = [key(&[1], None, Some(1)), key(&[1], None, Some(1))];
        assert_eq!(stack_qualifiers(&keys), [None, None]);
    }

    #[test]
    fn qualifiers_name_only_the_component_that_splits_the_series() {
        assert_eq!(
            stack_qualifiers(&[key(&[1], None, Some(4)), key(&[2], None, Some(4))]),
            [Some("echo 1".to_owned()), Some("echo 2".to_owned())]
        );
        assert_eq!(
            stack_qualifiers(&[key(&[], Some(1), None), key(&[], Some(2), None)]),
            [Some("phase 1".to_owned()), Some("phase 2".to_owned())]
        );
        assert_eq!(
            stack_qualifiers(&[key(&[], None, Some(1)), key(&[], None, Some(2))]),
            [
                Some("acquisition 1".to_owned()),
                Some("acquisition 2".to_owned())
            ]
        );
    }

    #[test]
    fn integer_components_reject_malformed_text_and_keep_absence_distinct() {
        let parsed = acquisition_stack_key(Some("1\\2"), Some(" 3 "), None).expect("stack key");
        assert_eq!(parsed, key(&[1, 2], Some(3), None));
        assert_eq!(
            acquisition_stack_key(Some("  "), None, Some("")).expect("absent components"),
            key(&[], None, None)
        );
        assert!(acquisition_stack_key(Some("x"), None, None).is_err());
        assert!(acquisition_stack_key(None, Some("1\\2"), None).is_err());
    }
}
