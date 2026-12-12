//! A repaired copy of a study folder.

use super::{
    repair_dicom_study, repair_dicom_study_with_locations, StudyRepairError, StudyRepairReport,
};
use crate::format::dicom::export_tree::ExportTreeError;
use crate::format::dicom::repair::{RepairSummary, UnresolvedRepairCounts};
use ritk_dicom::dataset::{DataElement, DicomTag, PrimitiveValue, VR};
use ritk_dicom::dataset::{Dataset, FileMetaBuilder};
use std::path::Path;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const CT_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.2";
const MR_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.4";
const MEDIA_STORAGE_DIRECTORY: &str = "1.2.840.10008.1.3.10";
const SOP_CLASS_UID: DicomTag = DicomTag::new(0x0008, 0x0016);
const SOP_INSTANCE_UID: DicomTag = DicomTag::new(0x0008, 0x0018);
const STUDY_DATE: DicomTag = DicomTag::new(0x0008, 0x0020);
const SERIES_DATE: DicomTag = DicomTag::new(0x0008, 0x0021);
const STUDY_TIME: DicomTag = DicomTag::new(0x0008, 0x0030);
const STUDY_UID: DicomTag = DicomTag::new(0x0020, 0x000D);
const SERIES_UID: DicomTag = DicomTag::new(0x0020, 0x000E);

/// Write an instance holding `elements`, with a file meta group naming
/// `meta_class` and `meta_sop`.
fn write(
    path: &Path,
    (meta_class, meta_sop): (&str, &str),
    elements: &[(DicomTag, VR, &str)],
) -> TestResult {
    let mut object = Dataset::new();
    for (tag, vr, value) in elements {
        object.put(DataElement::new(*tag, *vr, PrimitiveValue::from(*value)));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = object.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(meta_class)
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )?;
    // `with_meta` takes the class and instance UIDs from the data set.
    file.update_meta(|meta| {
        meta.media_storage_sop_class_uid = meta_class.to_owned();
        meta.media_storage_sop_instance_uid = meta_sop.to_owned();
    });
    file.write_to_file(path)?;
    Ok(())
}

/// The file meta class and instance UIDs, then the stored text of `tags`.
fn stored(path: &Path, tags: &[DicomTag]) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let object = ritk_dicom::dataset::DicomFile::open(path)?;
    let mut values = vec![
        object.meta().media_storage_sop_class_uid().to_owned(),
        object.meta().media_storage_sop_instance_uid().to_owned(),
    ];
    for tag in tags {
        values.push(object.element(*tag)?.to_str()?.into_owned());
    }
    Ok(values)
}

#[test]
fn a_study_copy_is_repaired_and_the_source_is_untouched() -> TestResult {
    let root = tempfile::tempdir()?;
    let (input, output) = (root.path().join("study"), root.path().join("copy"));
    // Value defects only: two dates and one time.
    let values_only = input.join("s1/a.dcm");
    write(
        &values_only,
        (CT_IMAGE_STORAGE, "1.2.3.1"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "1.2.3.1"),
            (STUDY_DATE, VR::DA, "1994.07.21"),
            (SERIES_DATE, VR::DA, "1994.07.22"),
            (STUDY_TIME, VR::TM, "10:20:30"),
        ],
    )?;
    // A stale file meta instance UID only.
    write(
        &input.join("s1/b.dcm"),
        (CT_IMAGE_STORAGE, "1.2.3.99"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "1.2.3.2"),
            (STUDY_DATE, VR::DA, "19940721"),
        ],
    )?;
    // Four zero-led UIDs, two of them repeated in the file meta group, and a
    // date.
    write(
        &input.join("s2/c.dcm"),
        ("1.2.840.10008.5.1.4.1.1.02", "1.2.3.04"),
        &[
            (SOP_CLASS_UID, VR::UI, "1.2.840.10008.5.1.4.1.1.02"),
            (SOP_INSTANCE_UID, VR::UI, "1.2.3.04"),
            (STUDY_DATE, VR::DA, "1994.07.23"),
            (STUDY_UID, VR::UI, "1.02.3"),
            (SERIES_UID, VR::UI, "1.2.03.7"),
        ],
    )?;
    // A stale file meta class only, then an instance with nothing to repair.
    for (name, meta_class, sop) in [
        ("s2/d.dcm", MR_IMAGE_STORAGE, "1.2.3.5"),
        ("s2/e.dcm", CT_IMAGE_STORAGE, "1.2.3.8"),
    ] {
        write(
            &input.join(name),
            (meta_class, sop),
            &[
                (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
                (SOP_INSTANCE_UID, VR::UI, sop),
                (STUDY_DATE, VR::DA, "19940721"),
            ],
        )?;
    }
    write(
        &input.join("DICOMDIR"),
        (MEDIA_STORAGE_DIRECTORY, "1.2.3.6"),
        &[(SOP_INSTANCE_UID, VR::UI, "1.2.3.6")],
    )?;
    std::fs::write(input.join("notes.txt"), "not DICOM")?;
    std::fs::write(input.join("s1/report.txt"), "not DICOM either")?;
    let source_bytes = std::fs::read(&values_only)?;

    let report = repair_dicom_study(&input, &output)?;

    assert_eq!(
        report,
        StudyRepairReport {
            instances_written: 5,
            instances_repaired: 4,
            values: RepairSummary {
                dates: 3,
                times: 1,
                uids: 4,
            },
            file_meta_uids_aligned: 3,
            non_dicom_skipped: 2,
            indexes_omitted: 1,
            ..StudyRepairReport::default()
        }
    );
    assert_eq!(
        stored(
            &output.join("s1/a.dcm"),
            &[STUDY_DATE, SERIES_DATE, STUDY_TIME]
        )?,
        [
            CT_IMAGE_STORAGE,
            "1.2.3.1",
            "19940721",
            "19940722",
            "102030"
        ]
    );
    assert_eq!(
        stored(&output.join("s1/b.dcm"), &[SOP_INSTANCE_UID, STUDY_DATE])?,
        [CT_IMAGE_STORAGE, "1.2.3.2", "1.2.3.2", "19940721"]
    );
    assert_eq!(
        stored(
            &output.join("s2/c.dcm"),
            &[
                SOP_CLASS_UID,
                SOP_INSTANCE_UID,
                STUDY_DATE,
                STUDY_UID,
                SERIES_UID
            ]
        )?,
        [
            CT_IMAGE_STORAGE,
            "1.2.3.4",
            CT_IMAGE_STORAGE,
            "1.2.3.4",
            "19940723",
            "1.2.3",
            "1.2.3.7"
        ]
    );
    for (name, sop) in [("s2/d.dcm", "1.2.3.5"), ("s2/e.dcm", "1.2.3.8")] {
        assert_eq!(
            stored(&output.join(name), &[SOP_INSTANCE_UID, STUDY_DATE])?,
            [CT_IMAGE_STORAGE, sop, sop, "19940721"]
        );
    }
    for left_out in ["DICOMDIR", "notes.txt", "s1/report.txt"] {
        assert!(!output.join(left_out).exists(), "{left_out}");
    }
    assert_eq!(std::fs::read(&values_only)?, source_bytes);
    assert_eq!(
        stored(&values_only, &[STUDY_DATE, SERIES_DATE, STUDY_TIME])?,
        [
            CT_IMAGE_STORAGE,
            "1.2.3.1",
            "1994.07.21",
            "1994.07.22",
            "10:20:30"
        ]
    );
    Ok(())
}

#[test]
fn invalid_class_and_instance_uids_leave_the_file_meta_group_as_stored() -> TestResult {
    let root = tempfile::tempdir()?;
    let (input, output) = (root.path().join("study"), root.path().join("copy"));
    write(
        &input.join("a.dcm"),
        (MR_IMAGE_STORAGE, "1.2.3.9"),
        &[
            (SOP_CLASS_UID, VR::UI, "1..5"),
            (SOP_INSTANCE_UID, VR::UI, "1..2"),
        ],
    )?;

    let report = repair_dicom_study(&input, &output)?;

    assert_eq!(
        report,
        StudyRepairReport {
            instances_written: 1,
            unresolved: UnresolvedRepairCounts {
                uids: 2,
                ..UnresolvedRepairCounts::default()
            },
            instances_with_unresolved_values: 1,
            ..StudyRepairReport::default()
        }
    );
    assert_eq!(
        stored(&output.join("a.dcm"), &[SOP_INSTANCE_UID])?,
        [MR_IMAGE_STORAGE, "1.2.3.9", "1..2"]
    );
    Ok(())
}

#[test]
fn a_folder_without_instances_produces_no_copy() -> TestResult {
    let root = tempfile::tempdir()?;
    let (input, output) = (root.path().join("study"), root.path().join("copy"));
    std::fs::create_dir_all(&input)?;
    std::fs::write(input.join("notes.txt"), "not DICOM")?;

    let error = repair_dicom_study(&input, &output).expect_err("nothing to repair");

    assert!(
        matches!(&error, StudyRepairError::NoInstances(path) if path.ends_with("study")),
        "{error:?}"
    );
    Ok(())
}

#[test]
fn a_missing_source_and_an_output_inside_the_study_are_refused() -> TestResult {
    let root = tempfile::tempdir()?;
    let input = root.path().join("study");

    let missing = repair_dicom_study(&input, root.path().join("copy"))
        .expect_err("the source does not exist");
    assert!(
        matches!(
            &missing,
            StudyRepairError::Tree(ExportTreeError::Io { action: "resolve", path, .. })
                if path == &input
        ),
        "{missing:?}"
    );

    write(
        &input.join("a.dcm"),
        (CT_IMAGE_STORAGE, "1.2.3.4"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "1.2.3.4"),
        ],
    )?;
    let overlapping =
        repair_dicom_study(&input, input.join("copy")).expect_err("overlapping output");
    assert!(
        matches!(
            overlapping,
            StudyRepairError::Tree(ExportTreeError::OutputOverlapsInput { .. })
        ),
        "{overlapping:?}"
    );
    assert!(!input.join("copy").exists());
    Ok(())
}

#[test]
fn a_truncated_instance_ends_the_repair_export_and_is_named() -> TestResult {
    let root = tempfile::tempdir()?;
    let input = root.path().join("study");
    let output = root.path().join("copy");
    for (name, sop) in [("a.dcm", "1.2.3.1"), ("b.dcm", "1.2.3.2")] {
        write(
            &input.join(name),
            (CT_IMAGE_STORAGE, sop),
            &[
                (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
                (SOP_INSTANCE_UID, VR::UI, sop),
                (STUDY_DATE, VR::DA, "19940721"),
            ],
        )?;
    }
    let truncated = input.join("b.dcm");
    let bytes = std::fs::read(&truncated)?;
    assert_eq!(&bytes[128..132], b"DICM");
    std::fs::write(&truncated, &bytes[..bytes.len() / 2])?;
    let truncated = truncated.canonicalize()?;

    let error =
        repair_dicom_study(&input, &output).expect_err("a truncated instance must end the export");

    assert_eq!(
        error.to_string(),
        format!("DICOM file {truncated:?} could not be read")
    );
    assert!(matches!(error, StudyRepairError::Unreadable { path, .. } if path == truncated));
    // a.dcm was written before b.dcm was read.
    let left: Vec<_> = std::fs::read_dir(&output)?.collect::<Result<_, _>>()?;
    assert_eq!(left.len(), 0, "{left:?}");
    Ok(())
}

#[test]
fn repaired_clock_files_preserve_source_bytes_geometry_and_pixels() -> TestResult {
    let content_time = DicomTag::new(0x0008, 0x0033);
    let acquisition_time = DicomTag::new(0x0008, 0x0032);
    let position = DicomTag::new(0x0020, 0x0032);
    let pixels = DicomTag::new(0x7FE0, 0x0010);
    let root = tempfile::tempdir()?;
    let (input, output) = (root.path().join("study"), root.path().join("copy"));
    let source = input.join("a.dcm");
    write(
        &source,
        (CT_IMAGE_STORAGE, "1.2.3.1"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "1.2.3.1"),
            (STUDY_TIME, VR::TM, "1020.5"),
            (content_time, VR::TM, " 12:00:00. "),
            (acquisition_time, VR::TM, "120001.1234560"),
            (position, VR::DS, "0\\0\\12.5"),
        ],
    )?;
    let mut original = ritk_dicom::dataset::DicomFile::open(&source)?;
    for (tag, value) in [
        (DicomTag::new(0x0028, 0x0010), 2_u16),
        (DicomTag::new(0x0028, 0x0011), 2),
        (DicomTag::new(0x0028, 0x0002), 1),
        (DicomTag::new(0x0028, 0x0100), 16),
        (DicomTag::new(0x0028, 0x0101), 16),
        (DicomTag::new(0x0028, 0x0102), 15),
        (DicomTag::new(0x0028, 0x0103), 0),
    ] {
        original.put(DataElement::new(tag, VR::US, PrimitiveValue::from(value)));
    }
    original.put(DataElement::new(
        pixels,
        VR::OW,
        PrimitiveValue::U16(vec![10, 20, 30, 40].into()),
    ));
    original.write_to_file(&source)?;
    let source_bytes = std::fs::read(&source)?;
    let original = ritk_dicom::dataset::DicomFile::open(&source)?;

    let mut locations = Vec::new();
    let report = repair_dicom_study_with_locations(&input, &output, |path, location| {
        assert!(location.sequence_items.is_empty());
        locations.push((
            path.to_path_buf(),
            location.tag,
            location.vr,
            location.component_index,
        ));
    })?;
    assert_eq!(
        locations,
        [(
            std::path::PathBuf::from("a.dcm"),
            STUDY_TIME,
            VR::TM,
            Some(0)
        )]
    );
    assert_eq!(report.instances_written, 1);
    assert_eq!(report.instances_repaired, 1);
    assert_eq!(report.values.times, 2);
    assert_eq!(report.unresolved.times, 1);
    assert_eq!(report.instances_with_unresolved_values, 1);
    assert_eq!(std::fs::read(&source)?, source_bytes);

    let repaired_path = output.join("a.dcm");
    assert_eq!(
        stored(
            &repaired_path,
            &[STUDY_TIME, content_time, acquisition_time, position]
        )?,
        [
            CT_IMAGE_STORAGE,
            "1.2.3.1",
            "1020.5",
            "120000",
            "120001.123456",
            "0\\0\\12.5"
        ]
    );
    let repaired = ritk_dicom::dataset::DicomFile::open(&repaired_path)?;
    assert_eq!(
        original.element(pixels)?.to_bytes()?,
        repaired.element(pixels)?.to_bytes()?
    );
    Ok(())
}

mod native;

#[test]
fn repair_restores_missing_preamble_and_discards_retired_group_lengths() -> TestResult {
    let root = tempfile::tempdir()?;
    let source = root.path().join("legacy.dcm");
    let output = root.path().join("copy");
    let group_length = DicomTag::new(0x0008, 0x0000);
    let nested_length = DicomTag::new(0x0011, 0x0000);
    let seq_tag = DicomTag::new(0x0008, 0x1115);
    let mut object = Dataset::new();
    object.put_value(SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE);
    object.put_value(SOP_INSTANCE_UID, VR::UI, "2.25.777");
    object.put_value(STUDY_DATE, VR::DA, "1994.07.21");
    object.put_value(group_length, VR::UL, 0_u32);
    let mut nested = Dataset::new();
    nested.put_value(nested_length, VR::UL, 0_u32);
    nested.put_value(STUDY_TIME, VR::TM, "102030");
    object.put(DataElement::new(
        seq_tag,
        VR::SQ,
        ritk_dicom::dataset::Sequence::from(vec![nested]),
    ));
    let file = object.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("2.25.777")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )?;
    let mut wire = Vec::new();
    file.write_all(&mut wire)?;
    let source_bytes = &wire[128..];
    std::fs::write(&source, source_bytes)?;
    assert_eq!(&source_bytes[..4], b"DICM");
    let report = repair_dicom_study(&source, &output)?;
    assert_eq!(report.instances_repaired, 1);
    assert_eq!(report.preambles_restored, 1);
    assert_eq!(report.retired_group_lengths_removed, 2);
    assert_eq!(report.values.dates, 1);
    let target = output.join("legacy.dcm");
    let encoded = std::fs::read(&target)?;
    assert_eq!(&encoded[..128], &[0; 128]);
    assert_eq!(&encoded[128..132], b"DICM");
    let repaired = ritk_dicom::dataset::DicomFile::open(&target)?;
    assert!(repaired.get(group_length).is_none());
    let items = repaired
        .element(seq_tag)?
        .items()
        .ok_or("sequence missing")?;
    assert!(items[0].get(nested_length).is_none());
    assert_eq!(items[0].element(STUDY_TIME)?.to_str()?, "102030");
    assert_eq!(repaired.element(STUDY_DATE)?.to_str()?, "19940721");
    assert_eq!(std::fs::read(&source)?, source_bytes);
    Ok(())
}

mod protection;
