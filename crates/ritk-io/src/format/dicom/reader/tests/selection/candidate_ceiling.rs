//! The count applies to input candidates, before series selection and parsing.

use super::fixtures::{index, instance, SERIES};
use crate::format::dicom::{
    decode_dicom_series, literal_arraystring, scan_dicom_directory_with_budget,
    scan_dicom_files_with_budget, scan_dicom_instances_with_budget,
    scan_dicom_part10_bytes_with_budget, scan_dicom_path_with_budget, DicomReadBudget,
    ScannedDicomSeries, StoredInstance,
};
use anyhow::Result;
use ritk_dicom::{parse_bytes_with_budget, NativeBackend, ParseBudget, TransferSyntaxKind};

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn budget(limit: usize) -> Result<DicomReadBudget> {
    let default = DicomReadBudget::DEFAULT;
    DicomReadBudget::try_new_with_max_instances(
        default.parser(),
        default.max_retained_bytes(),
        default.max_decoded_bytes(),
        limit,
    )
}

fn check(scan: impl Fn(&DicomReadBudget) -> Result<ScannedDicomSeries>) -> Result<()> {
    let exact = budget(2)?;
    let short = budget(1)?;
    let (decoded, rejected) = tracing::info_span!("act").in_scope(|| {
        (
            scan(&exact).and_then(|series| decode_dicom_series(series, &exact)),
            scan(&short),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    let image = decoded?;
    assert_eq!(image.shape, [2, 2, 2]);
    assert_eq!(image.volume, [11., 11., 11., 11., 13., 13., 13., 13.]);
    assert_eq!(
        rejected
            .expect_err("one candidate over the ceiling")
            .to_string(),
        "DICOM candidate instance count 2 exceeds budget 1"
    );
    Ok(())
}

fn files() -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for (name, number, value) in [("ONE", 1, 11), ("TWO", 2, 13)] {
        std::fs::write(dir.path().join(name), instance(Some(SERIES), number, value))?;
    }
    Ok(dir)
}

#[test]
fn exact_members() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    let members = ["TWO", "ONE"].map(|name| dir.path().join(name));
    check(|b| scan_dicom_files_with_budget(&members, b))
}

#[test]
fn directory() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    check(|b| scan_dicom_directory_with_budget(dir.path(), b))
}

#[test]
fn selected_path() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    check(|b| scan_dicom_path_with_budget(dir.path().join("ONE"), b))
}

#[test]
fn indexed_members() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    let path = dir.path().join("DICOMDIR");
    index(&path, &["ONE", "TWO"]);
    check(|b| scan_dicom_directory_with_budget(&path, b))
}

#[test]
fn named_bytes() -> Result<()> {
    let _trace = trace();
    let [a, b] = tracing::info_span!("arrange")
        .in_scope(|| [instance(Some(SERIES), 1, 11), instance(Some(SERIES), 2, 13)]);
    check(|limit| scan_dicom_part10_bytes_with_budget(&[("ONE", &a), ("TWO", &b)], limit))
}

fn received(number: u16, value: u16) -> Result<StoredInstance> {
    let bytes = instance(Some(SERIES), number, value);
    let file = parse_bytes_with_budget::<NativeBackend>(&bytes, &ParseBudget::DEFAULT)?;
    let mut dataset_bytes = Vec::new();
    file.write_dataset(
        &mut dataset_bytes,
        &TransferSyntaxKind::ExplicitVrLittleEndian,
    )?;
    Ok(StoredInstance {
        sop_instance_uid: format!("2.25.74001.{number}").as_str().parse()?,
        sop_class_uid: literal_arraystring("1.2.840.10008.5.1.4.1.1.2"),
        transfer_syntax_uid: literal_arraystring("1.2.840.10008.1.2.1"),
        dataset_bytes,
    })
}

#[test]
fn received_instances() -> Result<()> {
    let _trace = trace();
    let instances = tracing::info_span!("arrange")
        .in_scope(|| -> Result<_> { Ok([received(1, 11)?, received(2, 13)?]) })?;
    check(|b| scan_dicom_instances_with_budget(&instances, b))
}

#[test]
fn indexed_limit_precedes_member_io_and_ignores_inactive_records() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(super::fixtures::indexed_study);
    let path = dir.path().join("DICOMDIR");
    let limit = budget(2)?;
    std::fs::remove_file(dir.path().join("IMAGES/ONE"))?;
    let rejected =
        tracing::info_span!("act").in_scope(|| scan_dicom_path_with_budget(&path, &limit));
    super::fixtures::set_record_in_use(&path, 3, 0);
    let accepted =
        tracing::info_span!("act").in_scope(|| scan_dicom_path_with_budget(&path, &limit));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        rejected.expect_err("three active references").to_string(),
        "DICOM candidate instance count 3 exceeds budget 2"
    );
    let image = decode_dicom_series(accepted?, &limit)?;
    assert_eq!(image.volume, [13., 13., 13., 13., 17., 17., 17., 17.]);
    Ok(())
}

#[test]
fn limit_precedes_selected_file_parse() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    let path = dir.path().join("ONE");
    // Retain the Part 10 marker but truncate the metadata.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)?
        .set_len(132)?;
    let limit = budget(1)?;
    let result = tracing::info_span!("act").in_scope(|| scan_dicom_path_with_budget(&path, &limit));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        result.expect_err("count must win").to_string(),
        "DICOM candidate instance count 2 exceeds budget 1"
    );
    Ok(())
}

#[test]
fn selected_file_must_belong_to_the_admitted_set_before_parsing() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    index(&dir.path().join("DICOMDIR"), &["ONE"]);
    let selected = dir.path().join("TWO");
    std::fs::write(&selected, [0, 1, 2])?;
    let limit = budget(1)?;
    let (indexed, explicit) = tracing::info_span!("act").in_scope(|| {
        (
            scan_dicom_path_with_budget(&selected, &limit),
            crate::format::dicom::scan_dicom_stack_from_files(&[dir.path().join("ONE")], &selected),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    for result in [indexed, explicit] {
        assert_eq!(
            result.expect_err("unindexed selection").to_string(),
            "selected DICOM instance is not a member of the containing file set"
        );
    }
    Ok(())
}

#[test]
fn repeated_references_count_before_path_deduplication() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    let path = dir.path().join("DICOMDIR");
    index(&path, &["ONE", "ONE"]);
    super::fixtures::set_record_sop_instance(&path, 4, "2.25.74001.1");
    let (short, exact) = (budget(1)?, budget(2)?);
    let (rejected, accepted) = tracing::info_span!("act").in_scope(|| {
        (
            scan_dicom_path_with_budget(&path, &short),
            scan_dicom_path_with_budget(&path, &exact),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        rejected.expect_err("two identity checks").to_string(),
        "DICOM candidate instance count 2 exceeds budget 1"
    );
    assert_eq!(decode_dicom_series(accepted?, &exact)?.volume, [11.; 4]);
    Ok(())
}

#[test]
fn series_filter_cannot_hide_a_candidate() -> Result<()> {
    let _trace = trace();
    let dir = tracing::info_span!("arrange").in_scope(files)?;
    std::fs::write(
        dir.path().join("TWO"),
        instance(Some(super::fixtures::OTHER), 2, 97),
    )?;
    let selected = dir.path().join("ONE");
    let (short, exact) = (budget(1)?, budget(2)?);
    let (rejected, accepted) = tracing::info_span!("act").in_scope(|| {
        (
            scan_dicom_path_with_budget(&selected, &short),
            scan_dicom_path_with_budget(&selected, &exact),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        rejected.expect_err("two series").to_string(),
        "DICOM candidate instance count 2 exceeds budget 1"
    );
    assert_eq!(decode_dicom_series(accepted?, &exact)?.volume, [11.; 4]);
    Ok(())
}

#[test]
fn file_meta_origin_survives_decode() -> Result<()> {
    use crate::format::dicom::DicomSourceFraming::{OriginalPart10, ReconstructedPart10};
    let _trace = trace();
    let (stored, source, limit) = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        Ok((
            [received(1, 11)?],
            instance(Some(SERIES), 1, 11),
            budget(1)?,
        ))
    })?;
    let cases = tracing::info_span!("act").in_scope(|| {
        [
            (
                scan_dicom_part10_bytes_with_budget(&[("original", &source)], &limit),
                OriginalPart10,
            ),
            (
                scan_dicom_instances_with_budget(&stored, &limit),
                ReconstructedPart10,
            ),
        ]
    });
    for (scan, expected) in cases {
        let series = scan?;
        let before = series.metadata.slices[0].preservation.source_framing;
        let image = tracing::info_span!("act").in_scope(|| decode_dicom_series(series, &limit))?;
        let _assert = tracing::info_span!("assert", ?expected).entered();
        assert_eq!(image.volume, [11.; 4]);
        let after = image.metadata.slices[0].preservation.source_framing;
        assert_eq!((before, after), (expected, expected));
    }
    Ok(())
}
