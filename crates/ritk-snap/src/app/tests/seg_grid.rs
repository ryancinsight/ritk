//! Exercise file admission with a live label editor and undo history.
use super::{test_volume, SnapApp};
use std::path::Path;

const SHAPE: [usize; 3] = [3, 4, 8];
const AXIAL: [f64; 9] = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
const ORIGIN: [f64; 3] = [-8., 6., 10.];
const SPACING: [f64; 3] = [2.5, 2., 0.5];

fn prepared() -> SnapApp {
    let mut app = SnapApp::default();
    let mut volume = test_volume(SHAPE);
    volume.direction = AXIAL;
    volume.origin = ORIGIN;
    volume.spacing = SPACING;
    app.load_volume(volume, String::new());
    let editor = app.label_editor.as_mut().expect("editor");
    assert_eq!(editor.paint_voxel([0, 2, 4]).expect("paint"), 1);
    app
}

fn assert_unchanged(app: &SnapApp) {
    let editor = app.label_editor.as_ref().expect("original editor");
    assert!(editor.can_undo());
    assert_eq!(editor.current_map().label_at([0, 2, 4]).0, 1);
    assert_eq!(editor.current_map().count_label(1), 1);
    assert!(
        app.status_message.contains("geometry"),
        "{}",
        app.status_message
    );
}

fn labels() -> Vec<u32> {
    let mut data = vec![0; SHAPE.iter().product()];
    data[7] = 1;
    data[40] = 1;
    data
}

fn write_mask(
    path: &Path,
    origin: [f32; 3],
    spacing: [f32; 3],
    direction: [f32; 9],
) -> anyhow::Result<()> {
    let mut data = labels();
    data[39] = 16_777_217;
    ritk_io::write_nifti_labels(path, &data, SHAPE, origin, spacing, direction)
}

#[test]
fn same_shape_mirrored_nifti_preserves_edits() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("mirror.nii.gz");
    let mut app = tracing::info_span!("arrange").in_scope(prepared);
    // Equal physical extent, opposite X and Y directions.
    write_mask(
        &path,
        [-4.5, 12., 10.],
        [2.5, 2., 0.5],
        [0., 0., -1., 0., -1., 0., 1., 0., 0.],
    )?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
    tracing::info_span!("assert").in_scope(|| assert_unchanged(&app));
    Ok(())
}

#[test]
fn matching_nifti_retains_large_integer_ids() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("same.nii.gz");
    let mut app = tracing::info_span!("arrange").in_scope(prepared);
    write_mask(
        &path,
        [-8., 6., 10.],
        [2.5, 2., 0.5],
        [0., 0., 1., 0., 1., 0., 1., 0., 0.],
    )?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_ref().expect("editor");
    assert!(!editor.can_undo());
    assert_eq!(editor.current_map().label_at([1, 0, 7]).0, 16_777_217);
    Ok(())
}
