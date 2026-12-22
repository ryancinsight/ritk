//! Directory scanning and series discovery.

use crate::format::dicom::reader::dicomdir::discover_candidates;
use anyhow::{Context, Result};
use ritk_dicom::tags;
use std::path::Path;

use crate::format::dicom::export_source::has_part10_prefix_bytes;
use crate::format::dicom::identity::image_series_uid_from;
use crate::format::dicom::reader::import::scan_import_attributes;
use crate::format::dicom::reader::types::{literal_arraystring, truncate_arraystring};
use crate::format::dicom::reader::DicomReadBudget;

use super::stack::{
    self, acquisition_stack_key, parse_series_number, partition_catalog_instances, CatalogInstance,
};
use super::types::DicomSeriesInfo;
use text::AttributeText;

mod text;

pub(crate) fn sort_discovered_series(series_list: &mut [DicomSeriesInfo]) {
    series_list.sort_by(|a, b| {
        a.patient_id
            .cmp(&b.patient_id)
            .then_with(|| a.modality.cmp(&b.modality))
            .then_with(|| a.series_description.cmp(&b.series_description))
            .then_with(|| a.series_instance_uid.cmp(&b.series_instance_uid))
            .then_with(|| a.stack_key.cmp(&b.stack_key))
            .then_with(|| a.file_paths.first().cmp(&b.file_paths.first()))
    });
}

/// Scan a directory for DICOM series.
///
/// Instances that share a Series Instance UID stay together unless EchoNumbers,
/// TemporalPositionIdentifier, or AcquisitionNumber separates them into stacks.
/// Each stack is one catalog entry, so the later spacing check sees one plane
/// set.
///
/// This function scans the directory in parallel to parse DICOM headers.
pub fn scan_dicom_directory<P: AsRef<Path>>(path: P) -> Result<Vec<DicomSeriesInfo>> {
    scan_dicom_directory_with_budget(path, &DicomReadBudget::DEFAULT)
}

pub(super) fn scan_dicom_directory_with_budget<P: AsRef<Path>>(
    path: P,
    budget: &DicomReadBudget,
) -> Result<Vec<DicomSeriesInfo>> {
    scan_candidates(path.as_ref(), budget, false)
}

enum Member {
    Series(CatalogInstance, Option<usize>),
    Standalone(DicomSeriesInfo),
}

/// Whether the name alone, not a content hint, marks the file as DICOM.
fn named_dicom(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ["dcm", "dicom", "ima"]
                .iter()
                .any(|known| ext.eq_ignore_ascii_case(known))
        })
}

pub(super) fn scan_candidates(
    path: &Path,
    budget: &DicomReadBudget,
    viewer: bool,
) -> Result<Vec<DicomSeriesInfo>> {
    type Observer = fn(&str, &str, Option<usize>) -> Result<()>;
    discover(path, budget, viewer, None::<Observer>)
}

pub(super) fn discover(
    path: &Path,
    budget: &DicomReadBudget,
    viewer: bool,
    observer: Option<impl FnMut(&str, &str, Option<usize>) -> Result<()>>,
) -> Result<Vec<DicomSeriesInfo>> {
    let parser_budget = budget.parser();
    let entries = discover_candidates(path, budget, viewer, None)?;

    if entries.is_empty() {
        return Ok(Vec::new());
    }
    budget
        .checked_instances(entries.len())
        .context("DICOM catalog candidate count exceeds budget")?;
    let declared_bytes = entries.iter().try_fold(0_usize, |total, entry| {
        let declared = std::fs::metadata(entry)
            .context("failed to inspect discovered DICOM member")?
            .len();
        let member_bytes = parser_budget
            .checked_bytes(declared, "DICOM catalog member")
            .context("discovered DICOM member exceeds parse budget")?;
        total
            .checked_add(member_bytes)
            .context("DICOM catalog encoded byte total overflow")
    })?;
    budget
        .checked_retained_bytes(declared_bytes)
        .context("DICOM catalog encoded bytes exceed budget")?;

    let parse = |file_path: &mut std::path::PathBuf, bytes: Vec<u8>| {
        let standalone = |path: &Path, data: Vec<u8>| -> Result<Option<Member>> {
            let meta =
                crate::format::dicom::StandaloneCt::parse(path, data, *budget)?.into_metadata();
            let label = if meta.slices[0].sop_class_uid.is_none() {
                "ACR-NEMA 2.0"
            } else {
                "Invalid series UID"
            };
            let row = DicomSeriesInfo::new(
                "",
                format!("{label} · standalone CT"),
                "CT",
                meta.patient_id.unwrap_or_default(),
                vec![path.to_owned()],
            );
            Ok(Some(Member::Standalone(row)))
        };
        if viewer
            && file_path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("acr"))
            && !has_part10_prefix_bytes(&bytes)
        {
            return standalone(file_path, bytes);
        }
        let scanned = scan_import_attributes(&bytes, &parser_budget, CATALOG_TAGS);
        let attributes = match scanned {
            Ok(attributes) => attributes,
            // The viewer admits unnamed files by a cheap native prefix hint.
            // One that is neither importable nor a standalone CT is not a
            // DICOM member, so it must not hide the rest of the folder.
            Err(error) if viewer && !has_part10_prefix_bytes(&bytes) => {
                let named = named_dicom(file_path);
                return match standalone(file_path, bytes) {
                    Ok(member) => Ok(member),
                    Err(_) if !named => Ok(None),
                    Err(_) => Err(error.context("failed to parse discovered DICOM member")),
                };
            }
            Err(error) => return Err(error.context("failed to parse discovered DICOM member")),
        };
        let text = AttributeText::new(&attributes)?;
        let identity = if has_part10_prefix_bytes(&bytes)
            && attributes.primitive(tags::SOP_CLASS_UID)?.is_none()
            && attributes.primitive(tags::SERIES_INSTANCE_UID)?.is_none()
        {
            // The lightweight dataset scan omits the File Meta SOP class.
            let object = ritk_dicom::parse_bytes_with_budget::<ritk_dicom::NativeBackend>(
                &bytes,
                &parser_budget,
            )?;
            crate::format::dicom::identity::image_series_uid(&object)?
        } else {
            match image_series_uid_from(|tag| text.default_text(tag)) {
                Ok(uid) => uid,
                Err(error) if viewer => return standalone(file_path, bytes).map_err(|_| error),
                Err(error) => return Err(error),
            }
        };
        let Some(uid) = identity else {
            return Ok(None);
        };

        let frames = match text.default_text(FRAMES) {
            Ok(None) => Some(1),
            Ok(Some(value)) => value
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .and_then(|n| usize::try_from(n).ok()),
            Err(_) => None,
        };
        Ok(Some(Member::Series(
            member(&attributes, &text, uid, Some(std::mem::take(file_path)))?,
            frames,
        )))
    };
    let raw = if let Some(mut report) = observer {
        super::members::stream_members(entries, budget, parse, |item| match item {
            Member::Series(instance, frames) => {
                report(&instance.patient_id, &instance.uid, *frames)
            }
            Member::Standalone(single) => report(&single.patient_id, "", Some(1)),
        })?
    } else {
        super::members::parse_members(entries, budget, parse)?
    };

    let mut singles = Vec::new();
    let regular = raw
        .into_iter()
        .filter_map(|member| match member {
            Member::Series(instance, _) => Some(instance),
            Member::Standalone(single) => {
                singles.push(single);
                None
            }
        })
        .collect();
    let mut series_list = partition_catalog_instances(regular);
    series_list.extend(singles);
    sort_discovered_series(&mut series_list);

    Ok(series_list)
}

const INSTANCE: ritk_dicom::DicomTag = ritk_dicom::DicomTag::new(0x20, 0x13);
const LOCATION: ritk_dicom::DicomTag = ritk_dicom::DicomTag::new(0x20, 0x1041);
const ORIENTATION: ritk_dicom::DicomTag = ritk_dicom::DicomTag::new(0x20, 0x37);

fn orientation(text: &str) -> Option<[f64; 6]> {
    let mut parts = text.split('\\');
    let mut values = [0.; 6];
    for v in &mut values {
        *v = parts.next()?.trim().parse().ok()?;
    }
    parts.next().is_none().then_some(values)
}

const FRAMES: ritk_dicom::DicomTag = ritk_dicom::DicomTag::new(0x28, 0x08);
const CATALOG_TAGS: [ritk_dicom::DicomTag; 20] = [
    FRAMES,
    INSTANCE,
    LOCATION,
    ORIENTATION,
    tags::SPECIFIC_CHARACTER_SET,
    tags::SOP_CLASS_UID,
    tags::SERIES_INSTANCE_UID,
    tags::SERIES_DESCRIPTION,
    tags::MODALITY,
    tags::PATIENT_ID,
    stack::SERIES_NUMBER,
    stack::ECHO_NUMBERS,
    stack::contrast::IMAGE_TYPE,
    stack::contrast::ECHO_TIME,
    stack::contrast::COMPLEX_COMPONENT,
    stack::TEMPORAL_POSITION_IDENTIFIER,
    stack::ACQUISITION_NUMBER,
    stack::IMAGE_POSITION_PATIENT,
    stack::DIFFUSION_B_VALUE,
    stack::DIFFUSION_GRADIENT_ORIENTATION,
];

fn member(
    attributes: &ritk_dicom::DatasetAttributes<'_, { CATALOG_TAGS.len() }>,
    text: &AttributeText<'_, '_, { CATALOG_TAGS.len() }>,
    uid: arrayvec::ArrayString<64>,
    path: Option<std::path::PathBuf>,
) -> Result<CatalogInstance> {
    let description = if path.is_none() {
        String::new()
    } else {
        text.local_text(tags::SERIES_DESCRIPTION)?
            .map_or_else(String::new, std::borrow::Cow::into_owned)
    };
    let modality = text
        .default_text(tags::MODALITY)?
        .map(|s| truncate_arraystring::<16>(s.trim()))
        .unwrap_or_else(|| literal_arraystring("OT"));
    let patient_id = if path.is_none() {
        String::new()
    } else {
        text.local_text(tags::PATIENT_ID)?
            .map_or_else(String::new, std::borrow::Cow::into_owned)
    };
    let echo = text.default_text(stack::ECHO_NUMBERS)?;
    let temporal = text.default_text(stack::TEMPORAL_POSITION_IDENTIFIER)?;
    let acquisition = text.default_text(stack::ACQUISITION_NUMBER)?;
    let series_number = text.default_text(stack::SERIES_NUMBER)?;
    let diffusion = |tag| -> Result<Option<stack::DiffusionAttribute<'_>>> {
        let Some(bytes) = attributes.primitive(tag)? else {
            return Ok(None);
        };
        let vr = attributes
            .primitive_vr(tag)
            .context("missing diffusion VR")?;
        Ok(Some(stack::DiffusionAttribute::new(
            bytes,
            vr,
            attributes.transfer_syntax(),
        )))
    };
    let b_value = diffusion(stack::DIFFUSION_B_VALUE)?;
    let direction = diffusion(stack::DIFFUSION_GRADIENT_ORIENTATION)?;
    // Study Open displays the outer error. Preserve the attribute-specific
    // reason without including potentially identifying file or directory names.
    let mut stack_key = acquisition_stack_key(
        echo.as_deref(),
        temporal.as_deref(),
        acquisition.as_deref(),
        b_value,
        direction,
    )?;
    let series_number = parse_series_number(series_number.as_deref())?;
    let position =
        stack::parse_patient_position(text.default_text(stack::IMAGE_POSITION_PATIENT)?.as_deref());

    use crate::format::dicom::sop_class::{classify_sop_class, SopClassKind};
    let class = text
        .default_text(tags::SOP_CLASS_UID)?
        .map(|uid| classify_sop_class(uid.trim_end_matches([' ', '\0'])));
    let secondary_capture = class == Some(SopClassKind::SecondaryCaptureImageStorage);
    let classic_mr = class == Some(SopClassKind::MrImageStorage) && modality.as_str() == "MR";
    let classic_ct = class == Some(SopClassKind::CtImageStorage) && modality.as_str() == "CT";
    let image_type = if classic_ct || classic_mr {
        text.default_text(stack::contrast::IMAGE_TYPE)?
    } else {
        None
    };
    if let Some(value) = image_type.as_deref() {
        stack_key.view = stack::views::View::parse(value);
    }
    let contrast = if classic_mr {
        stack::contrast::Contrast::parse(
            text.default_text(stack::contrast::ECHO_TIME)?.as_deref(),
            text.default_text(stack::contrast::COMPLEX_COMPONENT)?
                .as_deref(),
            image_type.as_deref(),
        )
    } else {
        Default::default()
    };
    let (number, location, orientation) =
        if classic_mr || stack_key.view != stack::views::View::Ordinary {
            (
                text.default_text(INSTANCE)?
                    .and_then(|s| s.trim().parse().ok()),
                text.default_text(LOCATION)?
                    .and_then(|s| s.trim().parse().ok()),
                text.default_text(ORIENTATION)?
                    .as_deref()
                    .and_then(orientation),
            )
        } else {
            (None, None, None)
        };
    Ok(CatalogInstance {
        number,
        location,
        orientation,
        contrast,
        secondary_capture,
        uid,
        description,
        modality,
        patient_id,
        series_number,
        stack: stack_key,
        position,
        path: path.unwrap_or_default(),
    })
}

/// Resolve MR catalog membership using borrowed primitive attributes only.
/// Group by input ordinal so even files with identical display names stay distinct.
pub(in crate::format::dicom) fn mr_groups<'a>(
    payloads: impl ExactSizeIterator<Item = &'a [u8]>,
    budget: &DicomReadBudget,
) -> Result<(Vec<usize>, std::collections::HashMap<usize, String>)> {
    use std::collections::HashMap;
    let mut groups = vec![0; payloads.len()];
    if groups.len() < 2 {
        return Ok((groups, HashMap::new()));
    }
    let mut indices = Vec::new();
    let mut classic = Vec::new();
    for (i, bytes) in payloads.enumerate() {
        let Ok(attrs) = scan_import_attributes(bytes, &budget.parser(), CATALOG_TAGS) else {
            continue;
        };
        let Some(sop) = attrs.primitive(tags::SOP_CLASS_UID)? else {
            continue;
        };
        match std::str::from_utf8(sop)?.trim_end_matches([' ', '\0']) {
            "1.2.840.10008.5.1.4.1.1.4.1" | "1.2.840.10008.5.1.4.1.1.4.4" => groups[i] = i + 1,
            "1.2.840.10008.5.1.4.1.1.4" => {
                let text = AttributeText::new(&attrs)?;
                if let Some(uid) = image_series_uid_from(|tag| text.default_text(tag))? {
                    classic.push(member(&attrs, &text, uid, None)?);
                    indices.push(i);
                }
            }
            _ => {}
        }
    }
    stack::resolve_stacks(&mut classic);
    let mut identities = HashMap::new();
    for (i, item) in indices.into_iter().zip(classic) {
        groups[i] = *identities.entry((item.uid, item.stack)).or_insert(i + 1);
    }
    let mut by_uid = HashMap::new();
    for ((uid, stack), id) in identities {
        let (ids, keys) = by_uid
            .entry(uid)
            .or_insert_with(|| (Vec::new(), Vec::new()));
        ids.push(id);
        keys.push(stack);
    }
    let mut labels = HashMap::new();
    for (ids, keys) in by_uid.into_values() {
        for (id, qualifier) in ids.into_iter().zip(stack::stack_qualifiers(&keys)) {
            if let Some(label) = qualifier {
                labels.insert(id, label);
            }
        }
    }
    Ok((groups, labels))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;
    use ritk_dicom::ParseBudget;
    use std::path::PathBuf;

    #[test]
    fn test_scan_empty_dir() {
        let temp = tempfile::tempdir().unwrap();
        let series = scan_dicom_directory(temp.path()).unwrap();
        assert!(series.is_empty());
    }

    #[test]
    fn discovered_series_sort_is_deterministic() {
        let mut v = vec![
            DicomSeriesInfo::new(
                "2",
                "B".to_owned(),
                "MR",
                "P2".to_owned(),
                vec![PathBuf::from("z/2.dcm")],
            ),
            DicomSeriesInfo::new(
                "1",
                "A".to_owned(),
                "CT",
                "P1".to_owned(),
                vec![PathBuf::from("a/1.dcm")],
            ),
            DicomSeriesInfo::new(
                "3",
                "A".to_owned(),
                "CT",
                "P1".to_owned(),
                vec![PathBuf::from("b/1.dcm")],
            ),
        ];

        sort_discovered_series(&mut v);

        let uids: Vec<&str> = v.iter().map(|s| s.series_instance_uid.as_str()).collect();
        assert_eq!(uids, vec!["1", "3", "2"]);
    }

    #[test]
    fn catalog_bounds_reject_malformed_candidates_before_parsing() {
        let root = tempfile::tempdir().unwrap();
        let count = root.path().join("count");
        std::fs::create_dir(&count).unwrap();
        std::fs::write(count.join("first.dcm"), [0_u8; 16]).unwrap();
        std::fs::write(count.join("second.dcm"), [0_u8; 16]).unwrap();
        let count_budget =
            DicomReadBudget::try_new_with_max_instances(ParseBudget::new(64, 64, 8), 64, 64, 1)
                .unwrap();
        let count_error = scan_dicom_directory_with_budget(&count, &count_budget).unwrap_err();
        assert!(format!("{count_error:#}").contains("candidate count exceeds budget"));

        let bytes = root.path().join("bytes");
        std::fs::create_dir(&bytes).unwrap();
        std::fs::write(bytes.join("oversized.dcm"), [0_u8; 256]).unwrap();
        let byte_budget =
            DicomReadBudget::try_new_with_max_instances(ParseBudget::new(512, 64, 8), 255, 512, 1)
                .unwrap();
        let byte_error = scan_dicom_directory_with_budget(&bytes, &byte_budget).unwrap_err();
        assert!(format!("{byte_error:#}").contains("catalog encoded bytes exceed budget"));

        let exact_budget =
            DicomReadBudget::try_new_with_max_instances(ParseBudget::new(512, 64, 8), 256, 512, 1)
                .unwrap();
        let exact_error = scan_dicom_directory_with_budget(&bytes, &exact_budget).unwrap_err();
        assert!(format!("{exact_error:#}").contains("failed to parse discovered DICOM member"));
    }
}
