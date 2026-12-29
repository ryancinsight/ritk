//! Exercise file admission with a live label editor and undo history.
use super::{
    seg_reference::{encode, stack, FRAME},
    test_volume, SnapApp,
};
use crate::tools::interaction::ImagePoint;
use crate::tools::kind::ToolKind;
use ritk_annotation::LabelImage;
use ritk_dicom::dataset::VR;
use std::path::Path;

const SHAPE: [usize; 3] = [3, 4, 8];
const AXIAL: [f64; 9] = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
const ORIGIN: [f64; 3] = [-8., 6., 10.];
const SPACING: [f64; 3] = [2.5, 2., 0.5];

fn prepared() -> SnapApp {
    let mut volume = test_volume(SHAPE);
    volume.direction = AXIAL;
    volume.origin = ORIGIN;
    volume.spacing = SPACING;
    with_stroke(volume)
}

fn with_stroke(volume: crate::LoadedVolume) -> SnapApp {
    let mut app = SnapApp::default();
    app.load_volume(volume, String::new());
    // A read-only session has no dense labels. Place one real brush stroke
    // at the centre of column 4, row 2 on the first physical plane.
    app.set_slice_for_axis(0, 0);
    app.active_tool = ToolKind::LabelPaint;
    app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    app.apply_label_at_pointer(0, Some(ImagePoint::new(4.5, 2.5)));
    let editor = app
        .label_editor
        .as_ref()
        .expect("editor after first stroke");
    assert!(editor.can_undo());
    assert_eq!(editor.current_map().label_at([0, 2, 4]).0, 1);
    assert_eq!(editor.current_map().count_label(1), 1);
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

fn dicom() -> anyhow::Result<ritk_io::DicomSegmentation> {
    let map = LabelImage::from_data(SHAPE, labels(), crate::label::default_label_table())
        .map_err(anyhow::Error::msg)?;
    ritk_io::label_map_to_dicom_seg(
        &map,
        ORIGIN,
        SPACING,
        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        ritk_io::SegEncoding::Binary,
    )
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

fn load_sparse_nifti() -> anyhow::Result<(SnapApp, Vec<u32>)> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("sparse.nii.gz");
    let mut app = tracing::info_span!("arrange").in_scope(prepared);
    let mut data = vec![0; SHAPE.iter().product()];
    data[1] = 7;
    data[10] = 2;
    ritk_io::write_nifti_labels(
        &path,
        &data,
        SHAPE,
        [-8., 6., 10.],
        [2.5, 2., 0.5],
        [0., 0., 1., 0., 1., 0., 1., 0., 0.],
    )?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
    Ok((app, data))
}

#[test]
fn sparse_nifti_labels_are_visible_and_editable() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (mut app, data) = load_sparse_nifti()?;
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_mut().expect("imported editor");
    assert_eq!(editor.current_map().as_slice(), data);
    assert_eq!(editor.current_map().table.len(), 2);
    assert_eq!(editor.active_label_id(), 2);
    for (id, color) in [(2, [154, 155, 150, 180]), (7, [55, 124, 44, 180])] {
        let entry = editor
            .current_map()
            .table
            .get_label(id)
            .expect("foreground");
        assert_eq!(entry.name, format!("Label {id}"));
        assert_eq!(entry.color.0, color);
        assert_eq!(entry.visible, ritk_annotation::Visibility::Visible);
    }
    editor.set_active_label(7).expect("select imported ID");
    assert_eq!(editor.paint_voxel([0, 1, 2]), Ok(1));
    assert_eq!(editor.current_map().label_at([0, 1, 2]), 7);
    assert!(editor.undo());
    assert_eq!(editor.current_map().as_slice(), data);
    assert!(!editor.can_undo());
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
    // 2^24 + 1 falls between consecutive binary32 values. Require the
    // NIfTI UINT32 code so a lossy fixture cannot masquerade as this test.
    let document = ritk_nifti::NiftiDocument::read(&path)?;
    let header = document.header();
    assert_eq!((header.datatype_code, header.bits_per_sample), (768, 32));
    tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_ref().expect("editor");
    assert!(!editor.can_undo());
    assert_eq!(editor.current_map().label_at([1, 0, 7]).0, 16_777_217);
    assert_eq!(
        editor
            .current_map()
            .table
            .get_label(16_777_217)
            .expect("large ID")
            .name,
        "Label 16777217"
    );
    Ok(())
}

#[test]
fn same_shape_displaced_seg_preserves_edits() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("shifted.dcm");
    for case in 0..6 {
        let mut app = tracing::info_span!("arrange", case)
            .in_scope(|| stack(SHAPE, ORIGIN, SPACING, |_| Some(FRAME)).map(with_stroke))?;
        let mut seg = dicom()?;
        match case {
            0 => seg.image_position_per_frame[1] = Some([-7.5, 6., 12.5]),
            1 => seg.pixel_spacing = Some([0.5, 2.]),
            2 => seg.image_orientation = Some([-1., 0., 0., 0., -1., 0.]),
            3 => seg.image_position_per_frame[1] = None,
            4 => seg.image_position_per_frame[1] = seg.image_position_per_frame[0],
            _ => seg.image_position_per_frame[1] = Some([-8., 6., 13.75]),
        }
        encode(&path, &seg, Some((VR::UI, FRAME)))?;
        tracing::info_span!("act").in_scope(|| app.load_segmentation_dicom_seg_file(&path));
        tracing::info_span!("assert").in_scope(|| assert_unchanged(&app));
    }
    Ok(())
}

#[test]
fn out_of_order_seg_uses_patient_locations() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("reverse.dcm");
    let mut app = tracing::info_span!("arrange")
        .in_scope(|| stack(SHAPE, ORIGIN, SPACING, |_| Some(FRAME)).map(with_stroke))?;
    let mut seg = dicom()?;
    seg.image_position_per_frame.reverse();
    seg.pixel_data.reverse();
    encode(&path, &seg, Some((VR::UI, FRAME)))?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_dicom_seg_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_ref().expect("editor");
    assert_eq!(editor.current_map().as_slice(), labels());
    assert!(!editor.can_undo());
    Ok(())
}

// Build a qform-only NIfTI-1 by editing the normative fixed-width header.
// The LPS target has axial +X,+Y,+Z. Its RAS rotation is 180 degrees
// about Z, expressed as quaternion (0,0,0,1) with qfac=1.
#[test]
fn qform_and_unsigned_codes_are_checked_together() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("qform.nii");
    write_mask(
        &path,
        [-8., 6., 10.],
        [2.5, 2., 0.5],
        [0., 0., 1., 0., 1., 0., 1., 0., 0.],
    )?;
    let mut header = std::fs::read(&path)?;
    header[252..254].copy_from_slice(&1_i16.to_le_bytes());
    header[254..256].copy_from_slice(&0_i16.to_le_bytes());
    header[76..80].copy_from_slice(&1_f32.to_le_bytes());
    for (field, v) in header[256..280]
        .chunks_exact_mut(4)
        .zip([0_f32, 0., 1., 8., -6., 10.])
    {
        field.copy_from_slice(&v.to_le_bytes());
    }
    for case in 0..4 {
        let mut app = tracing::info_span!("arrange", case).in_scope(prepared);
        let mut bytes = header.clone();
        match case {
            0 => {}
            1 => bytes[268..272].copy_from_slice(&7.5_f32.to_le_bytes()),
            2 => bytes[80..84].copy_from_slice(&0.75_f32.to_le_bytes()),
            _ => bytes[252..254].copy_from_slice(&0_i16.to_le_bytes()),
        }
        std::fs::write(&path, bytes)?;
        tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
        let _assert = tracing::info_span!("assert").entered();
        if case == 0 {
            let editor = app.label_editor.as_ref().expect("editor");
            assert_eq!(
                editor.current_map().label_at([1, 0, 7]).0,
                16_777_217,
                "{}",
                app.status_message
            );
            assert!(!editor.can_undo());
        } else {
            assert_unchanged(&app);
        }
    }
    Ok(())
}

#[test]
fn stored_float_labels_round_at_ties_without_intensity_rescaling() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("floating.nii");
    let mut app = tracing::info_span!("arrange").in_scope(prepared);
    write_mask(
        &path,
        [-8., 6., 10.],
        [2.5, 2., 0.5],
        [0., 0., 1., 0., 1., 0., 1., 0., 0.],
    )?;
    let mut bytes = std::fs::read(&path)?;
    bytes[70..72].copy_from_slice(&16_i16.to_le_bytes());
    bytes[112..116].copy_from_slice(&3_f32.to_le_bytes());
    bytes[352..].fill(0);
    for (field, v) in bytes[352..].chunks_exact_mut(4).zip([
        -1.,
        0.5_f32.next_down(),
        0.5,
        0.5_f32.next_up(),
        1.5,
    ]) {
        field.copy_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, bytes)?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_nifti_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_ref().expect("editor");
    assert_eq!(&editor.current_map().as_slice()[..5], &[0, 0, 1, 1, 2]);
    Ok(())
}

#[test]
fn seg_grid_identity_precedes_equal_geometry() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("private-name.dcm");
    let seg = dicom()?;
    let valid = Some((VR::UI, FRAME));
    let wrong = "2.25.15120002";
    for (source, target) in [
        ([Some(FRAME); 3], Some((VR::UI, wrong))),
        ([Some(FRAME); 3], None),
        ([Some(FRAME); 3], Some((VR::LO, FRAME))),
        ([Some(FRAME); 3], Some((VR::UI, "2.25.01512"))),
        (
            [Some(FRAME); 3],
            Some((VR::UI, "2.25.15120001\\2.25.15120002")),
        ),
        ([Some(FRAME), Some(wrong), Some(FRAME)], valid),
        ([Some(FRAME), None, Some(FRAME)], valid),
        ([None; 3], valid),
        ([None; 3], None),
    ] {
        let mut app = tracing::info_span!("arrange").in_scope(|| -> anyhow::Result<_> {
            encode(&path, &seg, target)?;
            Ok(with_stroke(stack(SHAPE, ORIGIN, SPACING, |i| source[i])?))
        })?;
        let revision = app.visual_revision;
        tracing::info_span!("act").in_scope(|| app.load_segmentation_dicom_seg_file(&path));
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(app.visual_revision, revision, "{}", app.status_message);
        assert!(
            app.status_message.contains("frame of reference"),
            "{}",
            app.status_message
        );
        for private in [FRAME, wrong, "private-name"] {
            assert!(!app.status_message.contains(private));
        }
        let editor = app.label_editor.as_mut().expect("retained edits");
        assert_eq!(editor.active_label_id(), 1);
        assert_eq!(editor.current_map().count_label(1), 1);
        assert!(editor.undo());
        assert_eq!(editor.current_map().count_label(1), 0);
        assert!(editor.redo());
        assert_eq!(editor.current_map().label_at([0, 2, 4]), 1);
    }
    Ok(())
}

#[test]
fn seg_grid_duplicate_frame_cannot_shadow_a_different_identifier() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("ambiguous.dcm");
    let mut app = tracing::info_span!("arrange")
        .in_scope(|| stack(SHAPE, ORIGIN, SPACING, |_| Some(FRAME)).map(with_stroke))?;
    encode(&path, &dicom()?, Some((VR::UI, FRAME)))?;
    // Insert a conflicting UI immediately before the matching one, so
    // keeping just the last occurrence would falsely admit the mask.
    let mut bytes = std::fs::read(&path)?;
    let at = bytes
        .windows(6)
        .position(|w| w == b"\x20\x00\x52\x00UI")
        .expect("explicit frame tag");
    bytes.splice(at..at, b"\x20\x00\x52\x00UI\x06\x002.25.9".iter().copied());
    std::fs::write(&path, bytes)?;
    let revision = app.visual_revision;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_dicom_seg_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(app.visual_revision, revision);
    assert_eq!(
        app.label_editor
            .as_ref()
            .expect("editor")
            .current_map()
            .count_label(1),
        1
    );
    Ok(())
}

#[test]
fn seg_grid_decoder_does_not_echo_file_controlled_text() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let path = root.path().join("private-name.dcm");
    let mut app = tracing::info_span!("arrange")
        .in_scope(|| stack(SHAPE, ORIGIN, SPACING, |_| Some(FRAME)).map(with_stroke))?;
    encode(&path, &dicom()?, Some((VR::UI, FRAME)))?;
    let mut file = ritk_dicom::dataset::DicomFile::open(&path)?;
    file.put_value(ritk_io::DicomTag::new(0x0062, 1), VR::CS, "PRIVATE_MARKER");
    file.write_to_file(&path)?;
    tracing::info_span!("act").in_scope(|| app.load_segmentation_dicom_seg_file(&path));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        app.status_message,
        "DICOM-SEG load failed: invalid or unsupported DICOM SEG"
    );
    Ok(())
}
