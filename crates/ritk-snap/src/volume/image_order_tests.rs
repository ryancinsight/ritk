use super::{image_browse_order, plan_image_browse, visit_browse_plane};
use crate::presentation::PresentationFrame;
use crate::render::{NamedColorMap, WindowLevel};
use crate::{AcquiredPlanes, LoadedVolume};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use ritk_io::format::dicom::{DicomReadMetadata, DicomSliceMetadata, ImageSortMode};
use std::sync::Arc;

/// Depth runs along patient +z. Row and column fill x and y.
const DEPTH_ALONG_Z: [f64; 9] = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];

fn positioned_slice(instance: i32, z_mm: f64, window_center: f64) -> DicomSliceMetadata {
    let mut slice = DicomSliceMetadata::default();
    slice.instance_number = Some(instance);
    slice.image_position_patient = Some([
        Length::from_unit::<Millimeter>(0.0),
        Length::from_unit::<Millimeter>(0.0),
        Length::from_unit::<Millimeter>(z_mm),
    ]);
    slice.image_orientation_patient = Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    slice.window_center = Some(slice.value_unit.sample(window_center));
    slice.window_width = Some(slice.value_unit.sample(400.0));
    slice
}

fn canonical_stack() -> LoadedVolume {
    LoadedVolume {
        data: Arc::new(vec![10.0, 20.0, 30.0]),
        shape: [3, 1, 1],
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: DEPTH_ALONG_Z,
        metadata: Some(Box::new(DicomReadMetadata {
            slices: vec![
                positioned_slice(2, 0.0, 100.0),
                positioned_slice(3, 1.0, 200.0),
                positioned_slice(1, 2.0, 300.0),
            ],
            ..DicomReadMetadata::default()
        })),
        acquired_planes: AcquiredPlanes::SourceInstances,
        source: None,
        modality: None,
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: None,
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: ritk_io::StoredPaddingMask::new(3),
    }
}

fn axial_frame(volume: &LoadedVolume, map: &[usize]) -> Vec<u8> {
    let plane = super::physical_plane(map, 0, 0);
    PresentationFrame::from_slice(
        volume,
        0,
        plane,
        WindowLevel::new(0.0, 1.0),
        NamedColorMap::Grayscale,
    )
    .expect("axial frame")
    .rgba()
    .to_vec()
}

fn coronal_frame(volume: &LoadedVolume) -> Vec<u8> {
    PresentationFrame::from_slice(
        volume,
        1,
        0,
        WindowLevel::new(0.0, 1.0),
        NamedColorMap::Grayscale,
    )
    .expect("coronal frame")
    .rgba()
    .to_vec()
}

#[test]
fn instance_order_maps_browse_indices_and_leaves_geometry() {
    let volume = canonical_stack();
    let coronal = coronal_frame(&volume);
    let geometry = (
        volume.data.clone(),
        volume.origin,
        volume.spacing,
        volume.direction,
        volume.padding.clone(),
    );
    let map = image_browse_order(&volume, ImageSortMode::InstanceNumber).expect("source stack");
    assert_eq!(map, vec![2, 0, 1]);
    let visits = (0..3)
        .map(|browse| visit_browse_plane(&volume, &map, browse).expect("visit"))
        .collect::<Vec<_>>();
    assert_eq!(
        visits
            .iter()
            .map(|visit| visit.intensity)
            .collect::<Vec<_>>(),
        vec![30.0, 10.0, 20.0]
    );
    assert_eq!(
        visits
            .iter()
            .map(|visit| visit.patient_mm[2])
            .collect::<Vec<_>>(),
        vec![2.0, 0.0, 1.0]
    );
    assert_eq!(
        visits
            .iter()
            .map(|visit| visit.window_center)
            .collect::<Vec<_>>(),
        vec![Some(300.0), Some(100.0), Some(200.0)]
    );
    assert_eq!(volume.data.as_slice(), geometry.0.as_slice());
    assert_eq!(volume.origin, geometry.1);
    assert_eq!(volume.spacing, geometry.2);
    assert_eq!(volume.direction, geometry.3);
    assert_eq!(volume.padding, geometry.4);
    let instances = volume
        .metadata
        .as_ref()
        .expect("metadata")
        .slices
        .iter()
        .map(|slice| slice.instance_number)
        .collect::<Vec<_>>();
    assert_eq!(instances, vec![Some(2), Some(3), Some(1)]);
    assert_eq!(coronal_frame(&volume), coronal);
}

#[test]
fn legacy_clock_browsing_preserves_acquired_planes_and_original_metadata() {
    use ritk_io::{DicomObjectNode, DicomTag};

    let mut volume = canonical_stack();
    let metadata = volume.metadata.as_mut().expect("source metadata");
    for (slice, (content, acquisition)) in metadata.slices.iter_mut().zip([
        ("invalid", Some("120001")),
        ("12:00:00.000001", Some("010000")),
        ("00:00", None),
    ]) {
        slice.preservation.object.insert(DicomObjectNode::text(
            DicomTag::new(0x0008, 0x0033),
            "TM",
            content,
        ));
        if let Some(acquisition) = acquisition {
            slice.preservation.object.insert(DicomObjectNode::text(
                DicomTag::new(0x0008, 0x0032),
                "TM",
                acquisition,
            ));
        }
    }

    let original = volume.data.clone();
    let geometry = (volume.origin, volume.spacing, volume.direction);
    let padding = volume.padding.clone();
    let coronal = coronal_frame(&volume);
    let map = image_browse_order(&volume, ImageSortMode::AcquisitionTime).expect("source stack");
    assert_eq!(map, [2, 1, 0]);
    for (browse, (intensity, z, window)) in [
        (30.0, 2.0, Some(300.0)),
        (20.0, 1.0, Some(200.0)),
        (10.0, 0.0, Some(100.0)),
    ]
    .into_iter()
    .enumerate()
    {
        let visit = visit_browse_plane(&volume, &map, browse).expect("visit");
        assert_eq!(
            (visit.intensity, visit.patient_mm[2], visit.window_center),
            (intensity, z, window)
        );
    }
    assert!(Arc::ptr_eq(&original, &volume.data));
    assert_eq!((volume.origin, volume.spacing, volume.direction), geometry);
    assert_eq!(volume.padding, padding);
    assert_eq!(coronal_frame(&volume), coronal);
    let slice = &volume.metadata.as_ref().expect("source metadata").slices[1];
    assert_eq!(
        slice
            .preservation
            .object
            .get(DicomTag::new(0x0008, 0x0033))
            .and_then(|node| node.value.as_text()),
        Some("12:00:00.000001")
    );
}

#[test]
fn a_rejected_panel_does_not_sort_earlier_panels() {
    let primary = canonical_stack();
    let first = canonical_stack();
    let mut rejected = canonical_stack();
    rejected.acquired_planes = AcquiredPlanes::Unqualified;
    let maps = [Vec::new(), Vec::new(), Vec::new()];
    let frames = [
        axial_frame(&primary, &maps[0]),
        axial_frame(&first, &maps[1]),
        axial_frame(&rejected, &maps[2]),
    ];
    let mode = ImageSortMode::Position;
    let planned = plan_image_browse(
        &[Some(&primary), Some(&first), Some(&rejected)],
        ImageSortMode::InstanceNumber,
    );
    assert!(planned.is_err());
    assert!(maps.iter().all(Vec::is_empty));
    assert_eq!(mode, ImageSortMode::Position);
    assert_eq!(axial_frame(&primary, &maps[0]), frames[0]);
    assert_eq!(axial_frame(&first, &maps[1]), frames[1]);
    assert_eq!(axial_frame(&rejected, &maps[2]), frames[2]);
    assert_eq!(primary.data.as_slice(), &[10.0, 20.0, 30.0]);
    assert_eq!(first.data.as_slice(), &[10.0, 20.0, 30.0]);
}

/// Headless regression at the app's real volume-install seam. The Windows and
/// browser sessions both install a successfully prepared primary here.
#[test]
fn replacing_sorted_series_does_not_reuse_the_previous_physical_order() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (mut app, next) = tracing::info_span!("arrange").in_scope(|| {
        let old = canonical_stack();
        let mut app = crate::app::SnapApp::default();
        app.load_volume(old, "First study".to_owned());
        let order = image_browse_order(
            app.loaded.as_ref().expect("old volume"),
            ImageSortMode::InstanceNumber,
        )
        .expect("sort first study");
        app.install_image_order(order);

        let mut next = canonical_stack();
        next.shape[0] = 2;
        next.data = Arc::new(vec![40.0, 60.0]);
        next.padding = ritk_io::StoredPaddingMask::new(2);
        next.origin[2] = 10.0;
        next.metadata
            .as_mut()
            .expect("second study metadata")
            .slices = vec![
            positioned_slice(1, 10.0, 40.0),
            positioned_slice(2, 11.0, 60.0),
        ];
        (app, next)
    });
    let original_order = app.image_order().to_vec();
    let (center, first, restored_center) = tracing::info_span!("act").in_scope(|| {
        app.load_volume(next, "Second study".to_owned());
        let visit = |app: &crate::app::SnapApp| {
            let (index, _) = app.axis_slice_info(0);
            visit_browse_plane(
                app.loaded.as_ref().expect("replacement volume"),
                app.image_order(),
                index,
            )
        };
        let center = visit(&app);
        app.set_slice_for_axis(0, 0);
        let first = visit(&app);
        let restored_center = app
            .reset_file_window()
            .then(|| app.viewer_state.window.expect("file window").center);
        (center, first, restored_center)
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(original_order, [2, 0, 1]);
        let center = center.expect("new volume center plane is renderable");
        assert_eq!(
            (center.intensity, center.patient_mm[2], center.window_center),
            (60.0, 11.0, Some(60.0))
        );
        let first = first.expect("new volume first plane is renderable");
        assert_eq!(
            (first.intensity, first.patient_mm[2], first.window_center),
            (40.0, 10.0, Some(40.0))
        );
        assert_eq!(restored_center, Some(40.0));
    });
}

#[test]
fn sorted_brush_writes_the_displayed_physical_plane() {
    use crate::tools::{interaction::ImagePoint, kind::ToolKind};
    let _trace = crate::tests::trace();
    let mut app = tracing::info_span!("arrange").in_scope(|| {
        let mut app = crate::app::SnapApp::default();
        let volume = canonical_stack();
        let order = image_browse_order(&volume, ImageSortMode::InstanceNumber)
            .expect("one instance per plane");
        app.load_volume(volume, String::new());
        app.install_image_order(order);
        app.set_slice_for_axis(0, 0);
        app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
        app
    });
    // Slice instances [2, 3, 1] put physical plane 2 first. A second
    // application would select 1. The orthogonal views use row 0 directly.
    for (axis, expected) in [(0, [0, 0, 1]), (1, [1, 0, 0]), (2, [1, 0, 0])] {
        let act = tracing::info_span!("act", axis).entered();
        let point = Some(ImagePoint::new(0.5, 0.5));
        app.active_tool = ToolKind::LabelPaint;
        app.apply_label_at_pointer(axis, point);
        let painted = app
            .label_editor
            .as_ref()
            .expect("paint creates a label editor")
            .current_map()
            .clone();
        app.active_tool = ToolKind::LabelErase;
        app.apply_label_at_pointer(axis, point);
        drop(act);
        let _assert = tracing::info_span!("assert", axis).entered();
        assert_eq!(painted.as_slice(), expected);
        let editor = app.label_editor.as_mut().expect("erase retains the editor");
        assert_eq!(editor.current_map().as_slice(), [0; 3]);
        assert!(editor.undo());
        assert_eq!(editor.current_map().as_slice(), painted.as_slice());
        assert!(editor.redo());
        assert_eq!(editor.current_map().as_slice(), [0; 3]);
    }
}
