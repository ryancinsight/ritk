use super::SeriesBrowser;
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};
use std::path::Path;
use std::sync::Arc;

fn write_echo(root: &Path, name: &str, sop: &str, echo: &str, pixel: u8) -> std::path::PathBuf {
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        // EchoNumbers distinguishes stacks in classic MR Image Storage.
        // Secondary Capture with Modality=MR has no such selection contract.
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.4"),
        (0x0008, 0x0018, "UI", sop),
        (0x0008, 0x0060, "CS", "MR"),
        (0x0010, 0x0010, "PN", "Echo"),
        (0x0010, 0x0020, "LO", "P-echo"),
        (0x0020, 0x000D, "UI", "2.25.1393.1"),
        (0x0020, 0x000E, "UI", "2.25.1393.1.1"),
        (0x0020, 0x0011, "IS", "5"),
        (0x0020, 0x0013, "IS", echo),
        (0x0018, 0x0086, "IS", echo),
        (0x0020, 0x0032, "DS", "0\\0\\0"),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0030, "DS", "1\\1"),
        (0x0018, 0x0050, "DS", "1"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 1),
        (0x0011, 1),
        (0x0100, 16),
        (0x0101, 16),
        (0x0102, 15),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OW",
        u16::from(pixel).to_le_bytes().to_vec(),
    ));
    let path = root.join(name);
    ritk_io::write_dicom_object(&model, &path).expect("write echo instance");
    path
}

fn write_other(root: &Path) {
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
        (0x0008, 0x0018, "UI", "2.25.1393.2.1.1"),
        (0x0008, 0x0060, "CS", "CT"),
        (0x0010, 0x0020, "LO", "P-other"),
        (0x0020, 0x000D, "UI", "2.25.1393.2"),
        (0x0020, 0x000E, "UI", "2.25.1393.2.1"),
        (0x0020, 0x0032, "DS", "0\\0\\0"),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0030, "DS", "1\\1"),
        (0x0018, 0x0050, "DS", "1"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 1),
        (0x0011, 1),
        (0x0100, 8),
        (0x0101, 8),
        (0x0102, 7),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OB",
        vec![7],
    ));
    ritk_io::write_dicom_object(&model, &root.join("other.dcm")).expect("write other study");
}

fn row_for(browser: &SeriesBrowser, name: &str) -> usize {
    (0..browser.len())
        .find(|index| {
            browser
                .choice(*index)
                .expect("row")
                .acquisition
                .file_paths
                .iter()
                .any(|path| path.ends_with(name))
        })
        .expect("catalog row")
}

fn test_trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn adding_a_study_keeps_the_selected_echo_and_the_other_echo_still_loads() {
    let _trace = test_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let echoes = tempfile::tempdir().expect("echo study");
    let echo1 = write_echo(echoes.path(), "echo1.dcm", "2.25.1393.1.1.1", "1", 10);
    let echo2 = write_echo(echoes.path(), "echo2.dcm", "2.25.1393.1.1.2", "2", 200);
    let mut tree =
        crate::dicom::loader::scan_folder_for_series(echoes.path()).expect("split echoes");
    let browser = SeriesBrowser::from_tree(&tree, None).expect("echo catalog");
    let first = row_for(&browser, "echo1.dcm");
    let second = row_for(&browser, "echo2.dcm");
    assert_ne!(first, second);
    assert_eq!(
        browser
            .choice(first)
            .expect("echo 1")
            .acquisition
            .series_instance_uid(),
        browser
            .choice(second)
            .expect("echo 2")
            .acquisition
            .series_instance_uid()
    );
    let kept = Arc::clone(&browser.choice(second).expect("echo 2").acquisition);
    let other = tempfile::tempdir().expect("other study");
    write_other(other.path());
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    tree.append_study(
        crate::dicom::loader::scan_folder_for_series(other.path()).expect("other catalog"),
    );
    let browser = SeriesBrowser::from_tree_keeping(&tree, Some(&kept)).expect("rebuilt catalog");
    assert_eq!(browser.active_index(), second);
    let selected = crate::dicom::loader::load_volume_from_series_info(
        &browser
            .choice(browser.active_index())
            .expect("selected echo")
            .acquisition,
    )
    .expect("load selected echo");
    let direct_second = crate::dicom::loader::load_volume_from_path(&echo2).expect("echo 2 file");
    let first_loaded = crate::dicom::loader::load_volume_from_series_info(
        &browser.choice(first).expect("first echo").acquisition,
    )
    .expect("load the other echo");
    let direct_first = crate::dicom::loader::load_volume_from_path(&echo1).expect("echo 1 file");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(selected.data.as_slice(), &[200.0]);
    assert_eq!(selected.data.as_slice(), direct_second.data.as_slice());
    assert_eq!(first_loaded.data.as_slice(), &[10.0]);
    assert_eq!(first_loaded.data.as_slice(), direct_first.data.as_slice());
    assert_ne!(selected.data.as_slice(), first_loaded.data.as_slice());
}

#[test]
fn duplicate_position_in_one_echo_is_ambiguous() {
    let _trace = test_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let echoes = tempfile::tempdir().expect("echo study");
    let first = write_echo(echoes.path(), "a.dcm", "2.25.1393.1.1.1", "1", 10);
    write_echo(echoes.path(), "b.dcm", "2.25.1393.1.1.2", "1", 200);
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let error = crate::dicom::loader::load_volume_from_path(&first)
        .expect_err("conflicting planes within the same echo must fail");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(format!("{error:#}").contains("share a slice position"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn workflow_review_rejects_shared_echo_uid_before_applying_labels() -> anyhow::Result<()> {
    use super::super::{
        review::Review, startup::create_session, NativePresentationMode,
        NativePresentationSelection,
    };
    let _trace = test_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    let instance = write_echo(dir.path(), "a.dcm", "2.25.1393.1.1.1", "1", 10);
    write_echo(dir.path(), "b.dcm", "2.25.1393.1.1.2", "2", 200);
    let review: Review = serde_json::from_str(r#"{"voxel":[0,0,0],"window":[100,200]}"#)?;
    let launch = |path: &Path, uid: Option<&str>| {
        create_session(
            Some(path),
            uid,
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
            false,
            None,
            Arc::default(),
        )
    };
    let uid = Some("2.25.1393.1.1");
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let shared = review.apply(&mut launch(dir.path(), uid)?, uid);
    let unselected = review.apply(&mut launch(dir.path(), None)?, None);
    let explicit = review.apply(&mut launch(&instance, None)?, None);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(shared.is_err() && unselected.is_err());
    explicit
}
