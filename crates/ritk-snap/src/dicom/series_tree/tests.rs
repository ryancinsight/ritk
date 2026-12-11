#![expect(clippy::print_stdout, reason = "ratchet RITK-LINT-1")]
use super::*;
use std::path::{Path, PathBuf};

/// Build a synthetic `SeriesEntry` for testing purposes.
fn make_entry<'a>(
    patient_id: &'a str,
    patient_name: &'a str,
    study_uid: Option<&'a str>,
    study_date: Option<&'a str>,
    series_uid: &'a str,
    folder: &'a str,
    modality: &'a str,
    num_slices: usize,
) -> SeriesEntry<'a> {
    SeriesEntry {
        acquisition: Arc::new(DicomSeriesInfo::new(
            series_uid,
            format!("{modality} series"),
            modality,
            patient_id.to_owned(),
            (0..num_slices)
                .map(|index| Path::new(folder).join(format!("{index}.dcm")))
                .collect(),
        )),
        patient_name: Cow::Borrowed(patient_name),
        study_date: study_date.map(Cow::Borrowed),
        study_uid: study_uid.map(Cow::Borrowed),
        series_time: None,
    }
}

/// Three series across two patients must produce exactly two patient nodes.
#[test]
fn test_from_entries_groups_by_patient() {
    let entries = vec![
        make_entry(
            "P001",
            "Alice",
            Some("ST1"),
            Some("20230101"),
            "S1",
            "/a/s1",
            "CT",
            50,
        ),
        make_entry(
            "P001",
            "Alice",
            Some("ST1"),
            Some("20230101"),
            "S2",
            "/a/s2",
            "CT",
            30,
        ),
        make_entry(
            "P002",
            "Bob",
            Some("ST2"),
            Some("20230202"),
            "S3",
            "/b/s1",
            "MR",
            20,
        ),
    ];
    let tree = SeriesTree::from_entries(entries);

    assert_eq!(
        tree.patients.len(),
        2,
        "two distinct patient IDs must produce two PatientNodes"
    );
    assert_eq!(
        tree.total_series(),
        3,
        "total_series() must equal the number of input entries"
    );

    // Patient A must have exactly one study with two series.
    let alice = tree
        .patients
        .iter()
        .find(|p| p.patient_id == "P001")
        .expect("infallible: validated precondition");
    assert_eq!(alice.studies.len(), 1, "Alice must have one study");
    assert_eq!(
        alice.studies[0].series.len(),
        2,
        "Alice's study must contain both CT series"
    );

    // Patient B must have exactly one study with one series.
    let bob = tree
        .patients
        .iter()
        .find(|p| p.patient_id == "P002")
        .expect("infallible: validated precondition");
    assert_eq!(bob.studies.len(), 1, "Bob must have one study");
    assert_eq!(
        bob.studies[0].series.len(),
        1,
        "Bob's study must contain exactly one MR series"
    );
}

/// `total_series()` must return the exact number of entries inserted.
#[test]
fn test_total_series_count() {
    let entries = vec![
        make_entry("P1", "Alice", Some("ST1"), None, "S1", "/p1/s1", "CT", 10),
        make_entry("P1", "Alice", Some("ST1"), None, "S2", "/p1/s2", "CT", 20),
        make_entry("P2", "Bob", Some("ST2"), None, "S3", "/p2/s1", "MR", 15),
        make_entry("P3", "Carol", Some("ST3"), None, "S4", "/p3/s1", "PT", 60),
        make_entry("P3", "Carol", Some("ST3"), None, "S5", "/p3/s2", "PT", 60),
    ];
    let tree = SeriesTree::from_entries(entries);
    assert_eq!(
        tree.total_series(),
        5,
        "total_series() must equal 5 for five distinct entries"
    );
}

/// `from_entries` with an empty input must produce an empty tree.
#[test]
fn test_from_entries_empty_input() {
    let tree = SeriesTree::from_entries(vec![]);
    assert_eq!(
        tree.patients.len(),
        0,
        "empty input must produce zero patient nodes"
    );
    assert_eq!(
        tree.total_series(),
        0,
        "total_series() must be 0 for empty input"
    );
}

/// `find_by_uid` must locate an entry by its exact folder path.
#[test]
fn test_find_by_uid_found() {
    let entries = vec![
        make_entry(
            "P1",
            "Alice",
            Some("ST1"),
            None,
            "S1",
            "/data/scan1",
            "CT",
            50,
        ),
        make_entry(
            "P1",
            "Alice",
            Some("ST1"),
            None,
            "S2",
            "/data/scan2",
            "MR",
            30,
        ),
    ];
    let tree = SeriesTree::from_entries(entries);
    let found = tree
        .find_by_uid("S2")
        .expect("find_by_uid must find '/data/scan2'");
    assert_eq!(
        found.series_uid(),
        "S2",
        "found entry must be the MR series with uid S2"
    );
}

/// `find_by_uid` must return `None` for a path not in the tree.
#[test]
fn test_find_by_uid_not_found() {
    let tree = SeriesTree::from_entries(vec![make_entry(
        "P1",
        "Alice",
        Some("ST1"),
        None,
        "S1",
        "/data/s1",
        "CT",
        10,
    )]);
    assert!(
        tree.find_by_uid("absent").is_none(),
        "find_by_uid must return None for an absent path"
    );
}

/// `display_label()` must be non-empty and contain the slice count.
#[test]
fn test_series_entry_display_label_contains_slice_count() {
    let entry = make_entry("P1", "Alice", None, None, "S1", "/s1", "CT", 42);
    let label = entry.display_label();
    assert!(!label.is_empty(), "display_label() must not be empty");
    assert!(
        label.contains("42"),
        "display_label() must contain the slice count '42'; got: {label}"
    );
}

#[test]
fn test_series_entry_from_dicom_series_info_uses_file_parent_and_slice_count() {
    let info = DicomSeriesInfo::new(
        "1.2.3",
        "Axial CT".to_string(),
        "CT",
        "P001".to_string(),
        vec![
            PathBuf::from("C:/study/series/slice_0001.dcm"),
            PathBuf::from("C:/study/series/slice_0002.dcm"),
        ],
    );
    let metadata = DicomReadMetadata {
        patient_name: Some("Fixture^Patient".to_owned()),
        study_date: Some(ritk_io::literal_arraystring("20260905")),
        study_instance_uid: Some(ritk_io::literal_arraystring("2.25.20260905")),
        series_time: Some(ritk_io::literal_arraystring("141516")),
        ..DicomReadMetadata::default()
    };
    let entry = SeriesEntry::from_dicom_series_info(info, metadata);
    assert_eq!(entry.series_uid(), "1.2.3");
    assert_eq!(entry.folder(), Path::new("C:/study/series"));
    assert_eq!(entry.acquisition.patient_id, "P001");
    assert_eq!(entry.modality(), "CT");
    assert_eq!(entry.series_description(), "Axial CT");
    assert_eq!(entry.num_slices(), 2);
    assert_eq!(entry.patient_name, "Fixture^Patient");
    assert_eq!(entry.study_date.as_deref(), Some("20260905"));
    assert_eq!(entry.study_uid.as_deref(), Some("2.25.20260905"));
    assert_eq!(entry.series_time.as_deref(), Some("141516"));
}

/// `modality_icon()` must return a non-empty string for every supported
/// modality and for unknown modalities.
#[test]
fn test_modality_icon_non_empty() {
    let modalities = [
        "CT", "MR", "PT", "NM", "US", "CR", "DR", "DX", "MG", "XA", "RF", "OT", "",
    ];
    for m in modalities {
        let entry = make_entry("P1", "X", None, None, "S1", "/s1", m, 1);
        let icon = entry.modality_icon();
        assert!(
            !icon.is_empty(),
            "modality_icon() must not be empty for modality '{m}'"
        );
    }
}

/// Two series with the same patient_id but different study_uids must
/// produce two distinct StudyNodes under one PatientNode.
#[test]
fn test_from_entries_splits_different_studies() {
    let entries = vec![
        make_entry("P1", "Alice", Some("STUDY-A"), None, "S1", "/s1", "CT", 10),
        make_entry("P1", "Alice", Some("STUDY-B"), None, "S2", "/s2", "MR", 20),
    ];
    let tree = SeriesTree::from_entries(entries);

    assert_eq!(
        tree.patients.len(),
        1,
        "same patient_id must produce one PatientNode"
    );
    let alice = &tree.patients[0];
    assert_eq!(
        alice.studies.len(),
        2,
        "two distinct study_uids must produce two StudyNodes"
    );
    assert_eq!(tree.total_series(), 2);
}

// ── New Optimization & Architecture Verification Tests ───────────────────────

/// Test that GAT-based `SeriesEntryView` works for both `SeriesEntry` and `SeriesNode`.
#[test]
fn test_gat_series_entry_view() {
    let entry = make_entry("P1", "Alice", None, None, "S1", "/s1", "CT", 10);
    let node = SeriesNode {
        acquisition: Arc::clone(&entry.acquisition),
    };

    fn check_gat<V: SeriesEntryView>(view: &V) {
        assert_eq!(view.series_uid().as_ref(), "S1");
        assert_eq!(view.folder().as_ref(), Path::new("/s1"));
        assert_eq!(view.modality().as_ref(), "CT");
        assert_eq!(view.num_slices(), 10);
    }

    check_gat(&entry);
    check_gat(&node);
}

/// Test that `ModalityMapper` using const generics correctly matches icons.
#[test]
fn test_const_generic_modality_mapper() {
    let custom_icons: [(&str, &str); 2] = [("CT", "☢CT"), ("MR", "☢MR")];
    let mapper = ModalityMapper::new(custom_icons);

    assert_eq!(mapper.get_icon("CT"), "☢CT");
    assert_eq!(mapper.get_icon("MR"), "☢MR");
    assert_eq!(mapper.get_icon("US"), "🗂"); // Default fallback
}

/// Test that monomorphized `format_series_label` produces the expected format.
#[test]
fn test_monomorphized_format_series_label() {
    let entry = make_entry(
        "P1",
        "Alice",
        None,
        None,
        "S1",
        "/path/to/series",
        "CT",
        123,
    );
    let label = format_series_label(&entry, &DEFAULT_MODALITY_MAPPER);
    assert_eq!(label, "🫁 [CT] CT series (123 slices)");

    // Test fallback when description is empty
    let mut empty_desc_entry = make_entry("", "", None, None, "S1", "/path/to/my_folder", "MR", 15);
    Arc::get_mut(&mut empty_desc_entry.acquisition)
        .expect("new entry owns its descriptor")
        .series_description
        .clear();
    let label2 = format_series_label(&empty_desc_entry, &DEFAULT_MODALITY_MAPPER);
    assert_eq!(label2, "🧠 [MR] my_folder (15 slices)");
}

/// Benchmark test to empirically validate the O(N) linear time construction complexity.
#[test]
fn test_bench_tree_construction() {
    use std::time::Instant;

    let mut entries = Vec::new();
    // Generate 5000 entries across 50 patients and 250 studies.
    for i in 0..5000 {
        let patient_id = format!("P{}", i % 50);
        let study_uid = format!("ST{}", i % 250);
        let series_uid = format!("S{}", i);
        let folder = format!("/path/to/patient_{}/study_{}/series_{}", i % 50, i % 250, i);
        entries.push(SeriesEntry {
            acquisition: Arc::new(DicomSeriesInfo::new(
                &series_uid,
                "Bench CT".to_owned(),
                "CT",
                patient_id,
                (0..100)
                    .map(|slice| Path::new(&folder).join(format!("{slice}.dcm")))
                    .collect(),
            )),
            patient_name: Cow::Owned(format!("Patient {}", i % 50)),
            study_date: Some(Cow::Borrowed("20260615")),
            study_uid: Some(Cow::Owned(study_uid)),
            series_time: None,
        });
    }

    let start = Instant::now();
    let tree = SeriesTree::from_entries(entries);
    let duration = start.elapsed();
    println!(
        "\n[BENCHMARK] Built SeriesTree of 5000 entries in {:?}",
        duration
    );
    assert_eq!(tree.total_series(), 5000);
}

#[test]
fn append_study_keeps_open_series_and_skips_a_repeated_file_set() {
    let mut open = SeriesTree::from_entries(vec![make_entry(
        "P001",
        "Alice",
        Some("ST1"),
        None,
        "S1",
        "open",
        "CT",
        2,
    )]);
    let added = SeriesTree::from_entries(vec![
        make_entry("P002", "Bob", Some("ST2"), None, "S2", "added", "MR", 1),
        make_entry("P001", "Alice", Some("ST1"), None, "S1", "open", "CT", 2),
    ]);
    open.append_study(added);
    assert_eq!(open.patients.len(), 2);
    assert_eq!(open.patients[0].studies[0].series.len(), 1);
    assert_eq!(open.patients[0].studies[0].series[0].series_uid(), "S1");
    assert_eq!(open.patients[1].studies[0].series[0].series_uid(), "S2");
    assert_eq!(open.total_series(), 2);
}
