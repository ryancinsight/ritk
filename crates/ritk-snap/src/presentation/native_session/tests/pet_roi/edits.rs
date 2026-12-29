//! Recompute on actual pointer edits, including overlap changes in the derived pane.
use super::*;
use crate::render::fusion::quantitative::SuvbwRegion;
use crate::tools::interaction::Annotation;

fn drag(
    session: &mut NativeViewerSession,
    panel: usize,
    from: [f64; 2],
    to: [f64; 2],
) -> Result<()> {
    let viewport = session.viewports[panel];
    let point = |p| -> Result<_> {
        let [x, y] = viewport.mapping().project_coordinates(p);
        Ok((
            screen_coordinate(x, "edit x")?,
            screen_coordinate(y, "edit y")?,
        ))
    };
    let (x, y) = point(from)?;
    let (end_x, end_y) = point(to)?;
    let button = MouseButton::Left;
    session.handle_events(&[
        WindowEvent::PointerDown { x, y, button },
        WindowEvent::PointerMove { x: end_x, y: end_y },
        WindowEvent::PointerUp {
            x: end_x,
            y: end_y,
            button,
        },
    ])?;
    session.refresh_frame()?;
    Ok(())
}

fn check(session: &NativeViewerSession, raw: [f64; 2], count: usize) -> Result<()> {
    let app = &session.compare_panels[0].app;
    let region = &app.annotations[0];
    let (Annotation::RoiRect {
        mean,
        std_dev,
        min,
        max,
        excluded,
        ..
    }
    | Annotation::RoiEllipse {
        mean,
        std_dev,
        min,
        max,
        excluded,
        ..
    }) = region
    else {
        panic!("missing region")
    };
    let expected = [
        (raw[0] + raw[1]) / 2.,
        (raw[1] - raw[0]) / 2.,
        raw[0],
        raw[1],
    ];
    assert_eq!([*mean, *std_dev, *min, *max].map(f64::from), expected);
    assert_eq!(*excluded, 0);
    let s = SuvbwRegion::population(app.loaded.as_ref().expect("PET"), region, None)?
        .expect("calibration");
    assert_eq!((s.count, s.excluded), (count, 0));
    for (observed, activity) in [s.mean, s.standard_deviation, s.min, s.max]
        .into_iter()
        .zip(expected)
    {
        assert!((observed - activity / 5000.).abs() < 1e-12);
    }
    let labels = readout(session, 1)?;
    assert_eq!(labels.len(), 3, "{raw:?} {region:?} labels={labels:?}");
    assert_eq!(
        labels[1],
        format!("Primary SUVbw mean {:.3} g/mL", expected[0] / 5000.)
    );
    assert_eq!(
        labels[2],
        format!("Primary SUVbw max {:.3} n={count}/{count}", raw[1] / 5000.)
    );
    Ok(())
}

#[test]
fn calibrated_edits_follow_the_selected_column_and_restore_both_populations() -> Result<()> {
    let _trace = crate::tests::trace();
    for tool in [ToolKind::RoiRect, ToolKind::RoiEllipse] {
        let root = tempfile::tempdir()?;
        write_pet_study(root.path())?;
        let mut session = pet_comparison(root.path(), PRIMARY, PET)?;
        draw(&mut session, 1, tool, [[0.15, 0.15], [0.85, 1.85]])?;
        check(&session, [0., 5000.], 2)?;
        session.compare_panels[0].app.select_tool(ToolKind::Pan);
        drag(&mut session, 1, [0.5, 1.], [1.5, 1.])?;
        check(&session, [4000., 7500.], 2)?;
        let moved = session.compare_panels[0].app.annotations.clone();
        drag(&mut session, 1, [1.85, 1.85], [1.85, 0.85])?;
        check(&session, [7500., 7500.], 1)?;
        assert!(session.compare_panels[0].app.undo_region());
        session.refresh_frame()?;
        assert_eq!(session.compare_panels[0].app.annotations, moved);
        check(&session, [4000., 7500.], 2)?;
    }
    Ok(())
}

#[test]
fn fused_region_revisits_partial_coverage_on_move_and_undo() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    write_pet_study(root.path())?;
    let mut session = pet_comparison(root.path(), PRIMARY, PET)?;
    let original = draw(&mut session, 2, ToolKind::RoiRect, FULL)?;
    session.compare_panels[1].app.select_tool(ToolKind::Pan);
    drag(&mut session, 2, [1., 1.], [2., 1.])?;
    assert_eq!(
        &readout(&session, 2)?[1..],
        ["Fused SUVbw mean 1.150 g/mL", "Fused SUVbw max 1.500 n=2/4"]
    );
    assert!(session.compare_panels[1].app.undo_region());
    session.refresh_frame()?;
    assert_eq!(readout(&session, 2)?, original);
    Ok(())
}

#[test]
fn a_gate_without_a_map_never_inherits_classic_calibration() -> Result<()> {
    use ritk_io::{EnhancedPetSelection, EnhancedPetVolume};
    use ritk_spatial::{Direction, Point, Spacing};
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    write_pet_study(root.path())?;
    let mut session = pet_comparison(root.path(), PRIMARY, PET)?;
    let before = draw(&mut session, 1, ToolKind::RoiRect, FULL)?;
    assert_eq!(before[1], "Primary SUVbw mean 0.825 g/mL");
    let app = &mut session.compare_panels[0].app;
    let v = app.loaded.as_mut().expect("qualified PET");
    let phase = EnhancedPetVolume {
        dimensions: Vec::new(),
        data: Arc::clone(&v.data),
        suv_bw: None,
        slice_provenance: None,
        shape: v.shape,
        origin: Point::new(v.origin),
        spacing: Spacing::new(v.spacing),
        direction: Direction::identity(),
    };
    // Deliberately keep the valid classic metadata and the same source Arc.
    v.metadata.as_mut().expect("source").enhanced_pet_selection =
        EnhancedPetSelection::new(vec![phase]);
    session.refresh_frame()?;
    let labels = readout(&session, 1)?;
    assert_eq!(labels[0], before[0]);
    assert_eq!(&labels[1..], ["Primary SUVbw unavailable"]);
    Ok(())
}
