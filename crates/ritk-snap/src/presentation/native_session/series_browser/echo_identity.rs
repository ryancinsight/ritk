use super::SeriesBrowser;
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};
use std::path::Path;
use std::sync::Arc;

fn write_echo(root: &Path, name: &str, sop: &str, echo: &str, pixel: u8) -> std::path::PathBuf {
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
        (0x0008, 0x0018, "UI", sop),
        (0x0008, 0x0060, "CS", "MR"),
        (0x0010, 0x0010, "PN", "Echo"),
        (0x0010, 0x0020, "LO", "P-echo"),
        (0x0020, 0x000D, "UI", "2.25.1393.study"),
        (0x0020, 0x000E, "UI", "2.25.1393.series"),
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
        vec![pixel],
    ));
    let path = root.join(name);
    ritk_io::write_dicom_object(&model, &path).expect("write echo instance");
    path
}

fn write_other(root: &Path) {
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
        (0x0008, 0x0018, "UI", "2.25.1393.other.sop"),
        (0x0008, 0x0060, "CS", "CT"),
        (0x0010, 0x0020, "LO", "P-other"),
        (0x0020, 0x000D, "UI", "2.25.1393.other.study"),
        (0x0020, 0x000E, "UI", "2.25.1393.other.series"),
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

#[test]
fn adding_a_study_keeps_the_selected_echo_and_the_other_echo_still_loads() {
    let echoes = tempfile::tempdir().expect("echo study");
    let echo1 = write_echo(echoes.path(), "echo1.dcm", "2.25.1393.sop.1", "1", 10);
    let echo2 = write_echo(echoes.path(), "echo2.dcm", "2.25.1393.sop.2", "2", 200);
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
    assert_eq!(selected.data.as_slice(), direct_second.data.as_slice());
    let first_loaded = crate::dicom::loader::load_volume_from_series_info(
        &browser.choice(first).expect("first echo").acquisition,
    )
    .expect("load the other echo");
    let direct_first = crate::dicom::loader::load_volume_from_path(&echo1).expect("echo 1 file");
    assert_eq!(first_loaded.data.as_slice(), direct_first.data.as_slice());
    assert_ne!(selected.data.as_slice(), first_loaded.data.as_slice());
}
