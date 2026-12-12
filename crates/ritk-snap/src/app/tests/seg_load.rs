//! Segmentation DICOM-SEG loading tests (external fixtures).

use super::*;
use ritk_annotation::LabelId;
use std::path::PathBuf;

// Independent pydicom extraction of shared functional groups and ordered
// IPPs. The overlap fixture omits 161 empty planes between its first two
// transmitted positions. Its dense target spans -99.480003..105.519997.
fn axial(shape: [usize; 3], origin: [f64; 3], dz: f64, pixel: f64) -> LoadedVolume {
    let mut image = test_volume(shape);
    image.origin = origin;
    image.spacing = [dz, pixel, pixel];
    image.direction = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
    image
}

#[test]
fn load_external_dcmqi_dicom_seg_into_snap_app() {
    let mut app = SnapApp::default();
    app.loaded = Some(axial(
        [3, 512, 512],
        [-235.2, -226.8, -128.69],
        1.0,
        0.810547,
    ));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("dicom_seg")
        .join("dcmqi")
        .join("liver.dcm");
    assert!(
        path.is_file(),
        "external SEG fixture missing: {}",
        path.display()
    );
    app.load_segmentation_dicom_seg_file(&path);
    let editor = app
        .label_editor
        .as_ref()
        .expect("label editor loaded from external SEG");
    let map = editor.current_map();
    assert_eq!(map.shape.0, [3, 512, 512]);
    assert!(map.present_labels().contains(&LabelId(1)));
    assert!(
        map.count_label(1) > 0,
        "external SEG must populate label 1 voxels"
    );
    assert_eq!(
        map.table.get_label(1).map(|e| e.name.as_str()),
        Some("Liver")
    );
    assert_eq!(
        app.status_message,
        format!("Loaded DICOM-SEG from {}", path.display())
    );
}

#[test]
fn load_external_dcmqi_partial_overlap_dicom_seg_into_snap_app() {
    let mut app = SnapApp::default();
    app.loaded = Some(axial(
        [3, 512, 512],
        [-235.199997, -226.800003, -128.690002],
        1.0,
        0.810547,
    ));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("dicom_seg")
        .join("dcmqi")
        .join("partial_overlaps.dcm");
    assert!(
        path.is_file(),
        "external SEG fixture missing: {}",
        path.display()
    );
    app.load_segmentation_dicom_seg_file(&path);
    let editor = app
        .label_editor
        .as_ref()
        .expect("label editor loaded from external dcmqi partial-overlap SEG");
    let map = editor.current_map();
    assert_eq!(map.shape.0, [3, 512, 512]);
    let present = map.present_labels();
    for label in [1u32, 2, 3, 4, 5] {
        assert!(
            present.contains(&LabelId(label)),
            "label {label} must be present"
        );
        assert!(map.count_label(label) > 0, "label {label} must have voxels");
    }
    assert_eq!(
        app.status_message,
        format!("Loaded DICOM-SEG from {}", path.display())
    );
}

#[test]
fn load_external_highdicom_overlap_dicom_seg_into_snap_app() {
    let mut app = SnapApp::default();
    app.loaded = Some(axial(
        [165, 16, 16],
        [-125.0, -128.100006, -99.480003],
        1.25,
        0.488281,
    ));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("dicom_seg")
        .join("highdicom")
        .join("seg_image_ct_binary_overlap.dcm");
    assert!(
        path.is_file(),
        "external SEG fixture missing: {}",
        path.display()
    );
    app.load_segmentation_dicom_seg_file(&path);
    let editor = app
        .label_editor
        .as_ref()
        .expect("label editor loaded from external highdicom SEG");
    let map = editor.current_map();
    assert_eq!(map.shape.0, [165, 16, 16]);
    assert!(map.as_slice()[256..162 * 256].iter().all(|&v| v == 0));
    assert!(map.as_slice()[..256].iter().any(|&v| v != 0));
    assert!(map.as_slice()[162 * 256..].iter().any(|&v| v != 0));
    assert!(map.present_labels().contains(&LabelId(1)));
    assert!(map.present_labels().contains(&LabelId(2)));
    assert!(
        map.count_label(1) > 0,
        "segment 1 voxels must populate the viewer state"
    );
    assert!(
        map.count_label(2) > 0,
        "segment 2 voxels must populate the viewer state"
    );
    assert_eq!(
        map.table.get_label(1).map(|e| e.name.as_str()),
        Some("first segment")
    );
    assert_eq!(
        map.table.get_label(2).map(|e| e.name.as_str()),
        Some("second segment")
    );
    assert_eq!(
        app.status_message,
        format!("Loaded DICOM-SEG from {}", path.display())
    );
}

#[test]
fn load_external_highdicom_binary_dicom_seg_into_snap_app() {
    let mut app = SnapApp::default();
    app.loaded = Some(axial(
        [3, 16, 16],
        [-125.0, -128.100006, 103.019997],
        1.25,
        0.488281,
    ));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("dicom_seg")
        .join("highdicom")
        .join("seg_image_ct_binary.dcm");
    assert!(
        path.is_file(),
        "external SEG fixture missing: {}",
        path.display()
    );
    app.load_segmentation_dicom_seg_file(&path);
    let editor = app
        .label_editor
        .as_ref()
        .expect("label editor loaded from external highdicom binary SEG");
    let map = editor.current_map();
    assert_eq!(map.shape.0, [3, 16, 16]);
    assert!(map.present_labels().contains(&LabelId(1)));
    assert!(
        map.count_label(1) > 0,
        "segment voxels must populate the viewer state"
    );
    assert_eq!(
        map.table.get_label(1).map(|e| e.name.as_str()),
        Some("first segment")
    );
    assert_eq!(
        app.status_message,
        format!("Loaded DICOM-SEG from {}", path.display())
    );
}

#[test]
fn load_external_rsna_dido_liver_dicom_seg_into_snap_app() {
    let mut app = SnapApp::default();
    app.loaded = Some(axial(
        [34, 512, 512],
        [-192.9, -179.5, -183.0],
        5.0,
        0.742188,
    ));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("dicom_seg")
        .join("rsna_dido")
        .join("xTtzBC6F6p_rpexuszCnb_01_liver.dcm");
    assert!(
        path.is_file(),
        "external SEG fixture missing: {}",
        path.display()
    );
    app.load_segmentation_dicom_seg_file(&path);
    let editor = app
        .label_editor
        .as_ref()
        .expect("label editor loaded from external rsna dido SEG");
    let map = editor.current_map();
    assert_eq!(map.shape.0, [34, 512, 512]);
    assert!(map.present_labels().contains(&LabelId(1)));
    assert!(
        map.count_label(1) > 0,
        "segment voxels must populate the viewer state"
    );
    assert_eq!(
        map.table.get_label(1).map(|e| e.name.as_str()),
        Some("liver")
    );
    assert_eq!(
        app.status_message,
        format!("Loaded DICOM-SEG from {}", path.display())
    );
}
