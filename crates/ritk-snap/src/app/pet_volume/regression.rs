//! Independent values on physical planes deliberately unrelated to the browse slot.
use super::SnapApp;
use crate::tools::interaction::{Annotation, AnnotationLocation, RoiShape};
use ritk_io::{DicomReadMetadata, EnhancedPetSelection, EnhancedPetVolume};
use ritk_spatial::{Direction, Point, Spacing};
use std::sync::Arc;

fn fixture() -> SnapApp {
    let mut v = crate::app::tests::test_volume([3, 4, 4]);
    v.spacing = [3., 2., 0.75];
    let phases = (0..4)
        .map(|phase| {
            let mut data: Vec<f32> = (0..48)
                .map(|i| {
                    if phase == 0 {
                        i as f32
                    } else {
                        100. - 2. * i as f32
                    }
                })
                .collect();
            if phase == 2 {
                data[47] = f32::NAN;
            }
            EnhancedPetVolume {
                dimensions: vec![],
                data: Arc::new(data),
                suv_bw: None,
                slice_provenance: None,
                shape: v.shape,
                origin: Point::new([if phase == 3 { 1. } else { 0. }, 0., 0.]),
                spacing: Spacing::new(v.spacing),
                direction: Direction::identity(),
            }
        })
        .collect();
    v.metadata = Some(Box::new(DicomReadMetadata {
        enhanced_pet_selection: EnhancedPetSelection::new(phases),
        ..Default::default()
    }));
    v.select_enhanced_pet_volume(0).expect("first phase");
    let mut app = SnapApp::default();
    app.load_volume(v, String::new());
    app.install_image_order(vec![2, 0, 1]);
    app.set_slice_for_axis(0, 0);
    for (plane, slice, region, spacing) in [
        (0, 0, RoiShape::Rect([0., 0.], [2., 2.]), [2., 0.75]),
        (1, 2, RoiShape::Ellipse([1., 2.], [1., 2.]), [3., 0.75]),
        (2, 3, RoiShape::Rect([1., 2.], [3., 4.]), [3., 2.]),
    ] {
        let location = AnnotationLocation { plane, slice };
        let stats = region
            .measure(app.loaded.as_ref().expect("loaded"), location, spacing)
            .expect("population");
        app.annotations.push(region.measured(location, stats));
    }
    app.annotations.push(Annotation::HuPoint {
        location: Some(AnnotationLocation { plane: 2, slice: 1 }),
        pos: [1.5, 2.5],
        value: 25.,
    });
    app.annotations.push(Annotation::Length {
        location: Some(AnnotationLocation { plane: 0, slice: 2 }),
        plane: 0,
        p1: [0., 0.],
        p2: [1., 0.],
        length_mm: 2.,
    });
    app
}

#[test]
fn retained_regions_use_their_own_plane_and_round_trip() {
    let _trace = crate::tests::trace();
    let mut app = fixture();
    let original = app.annotations.clone();
    let revision = app.visual_revision;
    let cursor = app.viewer_state.slice_index;
    assert!(app.select_enhanced_pet_phase(1));
    assert_eq!(app.visual_revision, revision + 1);
    assert_eq!(app.viewer_state.slice_index, cursor);
    assert_eq!(app.displayed_plane(0), 2);
    // Flat indices [0,1,4,5], [8..11,24..27], [27,31,43,47].
    for (i, samples) in [
        vec![100., 98., 92., 90.],
        vec![84., 82., 80., 78., 52., 50., 48., 46.],
        vec![46., 38., 14., 6.],
    ]
    .iter()
    .enumerate()
    {
        let a = &app.annotations[i];
        assert_eq!(a.location(), original[i].location());
        assert_eq!(RoiShape::retained(a), RoiShape::retained(&original[i]));
        let expected = samples.iter().sum::<f64>() / samples.len() as f64;
        let sd = (samples.iter().map(|x| (x - expected).powi(2)).sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        let crate::tools::interaction::RoiIntensity {
            mean,
            standard_deviation: std_dev,
            min,
            max,
            excluded,
            area_mm2,
            ..
        } = app.phase_reading(i, a).expect("active projection");
        assert_eq!(
            (mean, min, max, excluded),
            (
                expected as f32,
                samples[samples.len() - 1] as f32,
                samples[0] as f32,
                0
            )
        );
        assert!((f64::from(std_dev) - sd).abs() < 0.00001);
        assert!((area_mm2 - [6., 4.5 * std::f32::consts::PI, 24.][i]).abs() < 0.00001);
    }
    assert!(matches!(
        app.annotations[3],
        Annotation::HuPoint { value: 50., .. }
    ));
    assert_eq!(app.annotations[4], original[4]);
    assert!(app.select_enhanced_pet_phase(0));
    assert_eq!(app.annotations, original);
    assert!(!app.select_enhanced_pet_phase(3));
    assert_eq!(app.annotations, original);
    app.annotations.clear();
    assert!(app.select_enhanced_pet_phase(3));
    assert!(app.annotations.is_empty());
}

#[test]
fn later_invalid_region_and_unanchored_legacy_records_cannot_publish_partial_changes() {
    let _trace = crate::tests::trace();
    let mut app = fixture();
    assert!(app.select_enhanced_pet_phase(0));
    let active = app
        .phase_reading(0, &app.annotations[0])
        .expect("phase zero");
    let data = Arc::clone(&app.loaded.as_ref().expect("original").data);
    let revision = app.visual_revision;
    app.pointer_suv = Some(12.);
    for index in [2, 99, 1] {
        if index == 1
            && let Annotation::RoiRect { location, .. } = &mut app.annotations[2]
        {
            *location = None;
        }
        let original = app.annotations.clone();
        assert!(!app.select_enhanced_pet_phase(index));
        assert_eq!(app.annotations, original);
        assert_eq!(app.visual_revision, revision);
        assert_eq!(app.phase_reading(0, &app.annotations[0]), Some(active));
        assert_eq!(app.pointer_suv, Some(12.));
        assert_eq!(
            app.enhanced_pet_selection()
                .expect("selection")
                .selected_index(),
            0
        );
        assert!(Arc::ptr_eq(
            &app.loaded.as_ref().expect("unchanged").data,
            &data
        ));
    }
}

#[test]
fn repeated_switches_reuse_both_buffers_and_keep_acquired_tables() {
    let _trace = crate::tests::trace();
    let mut app = fixture();
    let tables = app.voi_tables.as_ptr();
    assert!(app.select_enhanced_pet_phase(1));
    assert!(app.select_enhanced_pet_phase(0));
    let current = app.phase_readings.active.as_ptr();
    let pending = app.phase_readings.pending.as_ptr();
    let points = app.phase_readings.points.as_ptr();
    for _ in 0..8 {
        assert!(app.select_enhanced_pet_phase(1));
        assert_eq!(app.phase_readings.active.as_ptr(), pending);
        assert!(app.select_enhanced_pet_phase(0));
        assert_eq!(app.phase_readings.active.as_ptr(), current);
        assert_eq!(app.phase_readings.points.as_ptr(), points);
        assert_eq!(app.voi_tables.as_ptr(), tables);
    }
}
