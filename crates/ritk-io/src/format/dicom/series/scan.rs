//! Directory scanning and series discovery.

use crate::format::dicom::reader::dicomdir::discover_files_with_budget;
use anyhow::{Context, Result};
use ritk_dicom::{read_file_with_budget, tags};
use std::path::Path;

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
    let path = path.as_ref();
    let parser_budget = budget.parser();
    let entries = discover_files_with_budget(path, &parser_budget)?;

    if entries.is_empty() {
        return Ok(Vec::new());
    }
    budget
        .checked_instances(entries.len())
        .context("DICOM catalog candidate count exceeds budget")?;
    let declared_bytes = entries.iter().try_fold(0_usize, |total, entry| {
        let declared = std::fs::metadata(entry)
            .with_context(|| format!("failed to inspect discovered DICOM member {entry:?}"))?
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

    let mut encoded = Vec::new();
    let mut encoded_bytes = 0_usize;
    for entry in entries {
        let bytes = read_file_with_budget(&entry, &parser_budget)
            .context("failed to read discovered DICOM member")?;
        encoded_bytes = encoded_bytes
            .checked_add(bytes.len())
            .context("DICOM catalog encoded byte total overflow")?;
        budget
            .checked_retained_bytes(encoded_bytes)
            .context("DICOM catalog encoded bytes exceed budget")?;
        encoded
            .try_reserve(1)
            .context("failed to reserve DICOM catalog storage")?;
        encoded.push((entry, bytes));
    }

    // 1. Parallel-collect per-file data (no Mutex during parallel phase).
    let raw: Vec<CatalogInstance> = moirai::map_collect_index_with::<moirai::Adaptive, _, _>(
        encoded.len(),
        |i| -> anyhow::Result<Option<CatalogInstance>> {
            let (file_path, bytes) = &encoded[i];
            let attributes = scan_import_attributes(
                bytes,
                &parser_budget,
                [
                    tags::SPECIFIC_CHARACTER_SET,
                    tags::SOP_CLASS_UID,
                    tags::SERIES_INSTANCE_UID,
                    tags::SERIES_DESCRIPTION,
                    tags::MODALITY,
                    tags::PATIENT_ID,
                    stack::SERIES_NUMBER,
                    stack::ECHO_NUMBERS,
                    stack::TEMPORAL_POSITION_IDENTIFIER,
                    stack::ACQUISITION_NUMBER,
                    stack::IMAGE_POSITION_PATIENT,
                    stack::DIFFUSION_B_VALUE,
                    stack::DIFFUSION_GRADIENT_ORIENTATION,
                ],
            )
            .context("failed to parse discovered DICOM member")?;
            let text = AttributeText::new(&attributes)?;
            let Some(uid) = image_series_uid_from(|tag| text.default_text(tag))? else {
                return Ok(None);
            };

            let description = text
                .local_text(tags::SERIES_DESCRIPTION)?
                .map_or_else(String::new, std::borrow::Cow::into_owned);
            let modality = text
                .default_text(tags::MODALITY)?
                .map(|s| truncate_arraystring::<16>(s.trim()))
                .unwrap_or_else(|| literal_arraystring("OT"));
            let patient_id = text
                .local_text(tags::PATIENT_ID)?
                .map_or_else(String::new, std::borrow::Cow::into_owned);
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
            let stack_key = acquisition_stack_key(
                echo.as_deref(),
                temporal.as_deref(),
                acquisition.as_deref(),
                b_value,
                direction,
            )
            .with_context(|| format!("invalid acquisition stack key in {}", file_path.display()))?;
            let series_number = parse_series_number(series_number.as_deref())
                .with_context(|| format!("invalid SeriesNumber in {}", file_path.display()))?;
            let position = stack::parse_patient_position(
                text.default_text(stack::IMAGE_POSITION_PATIENT)?.as_deref(),
            );

            Ok(Some(CatalogInstance {
                uid,
                description,
                modality,
                patient_id,
                series_number,
                stack: stack_key,
                position,
                path: file_path.clone(),
            }))
        },
    )
    .into_iter()
    .collect::<Result<Vec<_>>>()?
    .into_iter()
    .flatten()
    .collect();

    let mut series_list = partition_catalog_instances(raw);
    sort_discovered_series(&mut series_list);

    Ok(series_list)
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
