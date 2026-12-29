//! Part 10 PET and CT → native pointer capture → composed measurement text.
use super::super::window_controls::Menu;
use super::super::{
    fusion::tests::{pet_comparison, write_pet_study},
    layout::{append_measurement_overlay, screen_coordinate, OverlayCommands},
};
use super::measurement_overlay::draw_texts;
use super::support::control_center;
use super::*;
use crate::synthetic::fusion::PRIMARY;
use crate::tools::kind::ToolKind;
use anyhow::Result;
use metis_platform::{native::MouseButton, Rect};
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};
use std::path::Path;

mod edits;
mod enhanced;
mod grid;
mod measured;
mod narrow;
mod padding;

const PET: &str = "2.25.110021.3";
const FULL: [[f64; 2]; 2] = [[0.15, 0.15], [1.85, 1.85]];
const WIDE: [[f64; 2]; 2] = [[0.15, 0.15], [3.85, 1.85]];

fn edit_series(root: &Path, edit: impl Fn(&mut DicomFile)) -> Result<()> {
    for instance in 1..=3 {
        let path = root.join(format!("pet-{instance}.dcm"));
        let mut file = DicomFile::open(&path)?;
        edit(&mut file);
        file.write_to_file(path)?;
    }
    Ok(())
}

fn draw(
    session: &mut NativeViewerSession,
    panel: usize,
    tool: ToolKind,
    corners: [[f64; 2]; 2],
) -> Result<Vec<String>> {
    let viewport = session.viewports[panel];
    let point = |p| -> Result<_> {
        let [x, y] = viewport.mapping().project_coordinates(p);
        Ok((
            screen_coordinate(x, "ROI x")?,
            screen_coordinate(y, "ROI y")?,
        ))
    };
    let button = MouseButton::Left;
    if session.active_panel != panel {
        let (x, y) = viewport.center();
        session.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
    }
    let (x, y) = point(corners[0])?;
    let (end_x, end_y) = point(corners[1])?;
    for (open, action) in [
        (None, WindowAction::OpenMenu(Menu::Tools)),
        (Some(Menu::Tools), WindowAction::SelectTool(tool)),
    ] {
        let (x, y) = control_center(session, open, action);
        session.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
    }
    assert_eq!(session.active_app().active_tool, tool);
    let count = session.active_app().annotations.len();
    session.handle_events(&[
        WindowEvent::PointerDown { x, y, button },
        WindowEvent::PointerMove { x: end_x, y: end_y },
        WindowEvent::PointerUp {
            x: end_x,
            y: end_y,
            button,
        },
    ])?;
    assert_eq!(
        session.active_app().annotations.len(),
        count + 1,
        "{}",
        session.active_app().status_message
    );
    readout(session, panel)
}

fn readout(session: &NativeViewerSession, panel: usize) -> Result<Vec<String>> {
    let (app, view) = if panel == 0 {
        (&session.app, &session.views[0])
    } else {
        let pane = &session.compare_panels[panel - 1];
        (&pane.app, pane.rendered_view())
    };
    let mut overlay = OverlayCommands::with_capacity(96)?;
    append_measurement_overlay(
        &mut overlay,
        std::slice::from_ref(view),
        std::slice::from_ref(&session.viewports[panel]),
        &app.annotations,
        app.pointer.selected_annotation,
        None,
        None,
        |location| app.length_scale(location),
        None,
        Rect::new(
            0,
            0,
            i32::try_from(session.framebuffer.width())?,
            i32::try_from(session.framebuffer.height())?,
        ),
        &[],
    )?;
    Ok(draw_texts(overlay.into_display_list().commands()))
}

#[test]
fn native_pet_and_partial_fusion_read_calibrated_samples_and_keep_primary_values() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        write_pet_study(root.path())?;
        pet_comparison(root.path(), PRIMARY, PET)
    })?;
    let act = tracing::info_span!("act").entered();
    let primary = draw(&mut session, 1, ToolKind::RoiEllipse, FULL)?;
    let fused = draw(&mut session, 2, ToolKind::RoiRect, WIDE)?;
    let pane = &mut session.compare_panels[1];
    let before = pane.rendered_view().frame().clone();
    pane.app.invert_display = true;
    session.refresh_frame()?;
    let inverted = readout(&session, 2)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    // ADMIN 350 MBq / 70 kg = 5000 Bq/mL per SUVbw. Thus [5000,7500,0,4000]
    // gives [1,1.5,0,0.8], with four more uncovered CT pixels in the rectangle.
    assert!(primary[0].starts_with("Mean 4125.0 "), "{primary:?}");
    assert_eq!(
        &primary[1..],
        [
            "Primary SUVbw mean 0.825 g/mL",
            "Primary SUVbw max 1.500 n=4/4"
        ]
    );
    assert!(fused[0].starts_with("Mean 59.0 SD 13.7 "), "{fused:?}");
    assert_eq!(
        &fused[1..],
        ["Fused SUVbw mean 0.825 g/mL", "Fused SUVbw max 1.500 n=4/8"]
    );
    assert_ne!(session.compare_panels[1].rendered_view().frame(), &before);
    assert_eq!(inverted, fused);
    narrow::assert_resized(&mut session, &[(1, &primary), (2, &fused)])
}

#[test]
fn moved_region_excludes_padding_and_unsupported_pixels_and_loses_stale_sources() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        write_pet_study(root.path())?;
        edit_series(root.path(), |file| {
            file.put_value(DicomTag::new(0x28, 0x120), VR::US, 7500_u16);
        })?;
        pet_comparison(root.path(), PRIMARY, PET)
    })?;
    let act = tracing::info_span!("act").entered();
    let full = draw(&mut session, 2, ToolKind::RoiRect, FULL)?;
    let zero = draw(&mut session, 2, ToolKind::RoiRect, [[0.2, 1.2], [0.8, 1.8]])?;
    let outside = draw(&mut session, 2, ToolKind::RoiRect, [[2.1, 0.2], [3.8, 1.8]])?;
    let volume = session.compare_panels[1]
        .app
        .loaded
        .as_mut()
        .expect("CT remains loaded");
    volume.data = Arc::new(volume.data.as_ref().clone());
    session.refresh_frame()?;
    let replaced = readout(&session, 2)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        &full[1..],
        ["Fused SUVbw mean 0.600 g/mL", "Fused SUVbw max 1.000 n=3/4"]
    );
    assert_eq!(
        &zero[4..],
        ["Fused SUVbw mean 0.000 g/mL", "Fused SUVbw max 0.000 n=1/1"]
    );
    assert_eq!(
        outside.last().map(String::as_str),
        Some("Fused SUVbw unavailable")
    );
    assert_eq!(
        replaced
            .iter()
            .filter(|text| text.contains("SUVbw"))
            .collect::<Vec<_>>(),
        ["Fused SUVbw unavailable"; 3]
    );
    Ok(())
}

#[test]
fn missing_weight_never_promotes_activity_to_suvbw() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        write_pet_study(root.path())?;
        edit_series(root.path(), |file| {
            file.remove_element(DicomTag::new(0x10, 0x1030));
        })?;
        pet_comparison(root.path(), PRIMARY, PET)
    })?;
    let act = tracing::info_span!("act").entered();
    let source = draw(&mut session, 1, ToolKind::RoiRect, FULL)?;
    let fused = draw(&mut session, 2, ToolKind::RoiEllipse, FULL)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(source[0].starts_with("Mean 4125.0 "), "{source:?}");
    assert_eq!(&source[1..], ["Primary SUVbw unavailable"]);
    assert!(fused[0].starts_with("Mean 53.0 "), "{fused:?}");
    assert_eq!(&fused[1..], ["Fused SUVbw unavailable"]);
    narrow::assert_resized(&mut session, &[(1, &source), (2, &fused)])
}

#[test]
fn primary_and_fused_sources_keep_distinct_physical_samples_and_calibration() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        const OTHER: &str = "2.25.110021.4";
        write_pet_study(root.path())?;
        // A second acquisition has half the activity, shifted one column.
        // Only its first column (2500, 0) overlaps, under primary column 1.
        for instance in 1..=3 {
            let mut file = DicomFile::open(root.path().join(format!("pet-{instance}.dcm")))?;
            file.put_value(DicomTag::new(0x20, 0x0e), VR::UI, OTHER);
            file.put_value(
                DicomTag::new(8, 0x18),
                VR::UI,
                format!("{OTHER}.{instance}"),
            );
            file.put_value(
                DicomTag::new(0x20, 0x32),
                VR::DS,
                format!(r"{}\20.5\30", 8 + instance * 2),
            );
            file.put_value(DicomTag::new(0x28, 0x1053), VR::DS, "0.5");
            file.write_to_file(root.path().join(format!("other-{instance}.dcm")))?;
        }
        pet_comparison(root.path(), PET, OTHER)
    })?;
    let labels =
        tracing::info_span!("act").in_scope(|| draw(&mut session, 2, ToolKind::RoiRect, FULL))?;
    let _assert = tracing::info_span!("assert").entered();
    assert!(labels[0].starts_with("Mean 4125.0 "), "{labels:?}");
    narrow::assert_resized(&mut session, &[(2, &labels)])?;
    assert_eq!(
        &labels[1..],
        [
            "Primary SUVbw mean 0.825 g/mL",
            "Primary SUVbw max 1.500 n=4/4",
            "Fused SUVbw mean 0.250 g/mL",
            "Fused SUVbw max 0.500 n=2/4",
        ]
    );
    Ok(())
}

#[test]
fn enhanced_pet_phases_refresh_raw_and_calibrated_values_at_the_same_voxel() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let [_, selected] = ritk_io::write_dynamic_gated_pet_concatenation(root.path());
        let mut app = SnapApp::default();
        prepare_initial_study(&mut app, &selected, None, true)?;
        NativeViewerSession::new_with_browser(
            app,
            Arc::new(NativeViewerObservation::default()),
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
            false,
            None,
            None,
        )
    })?;
    let act = tracing::info_span!("act").entered();
    let mut labels = vec![draw(
        &mut session,
        0,
        ToolKind::RoiRect,
        [[0.2, 0.2], [0.8, 0.8]],
    )?];
    for step in [1, 1, 1, -3] {
        assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(step))?);
        session.refresh_frame()?;
        labels.push(readout(&session, 0)?);
    }
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    // The cardiac gates share raw samples and differ in real-world mapping.
    // The temporal step changes both raw activity and mapping.
    for (texts, (raw, suv)) in labels.iter().zip([(2, 1), (2, 5), (3, 3), (3, 7), (2, 1)]) {
        assert!(
            texts[0].starts_with(&format!("Mean {raw}.0 SD 0.0 ")),
            "{texts:?}"
        );
        assert_eq!(
            &texts[1..],
            [
                format!("Primary SUVbw mean {suv}.000 g/mL"),
                format!("Primary SUVbw max {suv}.000 n=1/1"),
            ]
        );
    }
    Ok(())
}

#[test]
fn primary_pet_over_ct_measures_only_centres_inside_the_ellipse() -> Result<()> {
    use crate::render::fusion::quantitative::SuvbwRegion;
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        write_pet_study(root.path())?;
        pet_comparison(root.path(), PET, PRIMARY)
    })?;
    // The bounding box reaches both rows, while the ellipse includes the
    // two centres in row zero alone. Their measured values are 1 and 1.5.
    let labels = tracing::info_span!("act").in_scope(|| {
        draw(
            &mut session,
            2,
            ToolKind::RoiEllipse,
            [[0.1, 0.1], [1.9, 1.15]],
        )
    })?;
    let _assert = tracing::info_span!("assert").entered();
    let pane = &session.compare_panels[1];
    let entry = pane
        .rendered_view()
        .pet_regions
        .get(0, &pane.app.annotations[0])
        .expect("drawn ellipse");
    let (
        Some(SuvbwRegion::Measured {
            mean,
            maximum,
            count,
            selected,
        }),
        None,
    ) = (entry.primary, entry.fused)
    else {
        panic!("only the primary acquisition is PET");
    };
    // SI mass densities are in kg per cubic meter.
    assert_eq!((mean.into_base(), maximum.into_base()), (1250., 1500.));
    assert_eq!((count, selected), (2, 2));
    let summary = SuvbwRegion::population(
        pane.app.loaded.as_ref().expect("primary PET"),
        &pane.app.annotations[0],
        None,
    )?
    .expect("ellipse population");
    // Division by the ADMIN normalisation and the two-sample population
    // moments are exactly representable binary fractions in this fixture.
    assert_eq!((summary.count, summary.excluded), (2, 0));
    assert_eq!((summary.min, summary.max), (1.0, 1.5));
    assert_eq!((summary.mean, summary.standard_deviation), (1.25, 0.25));
    assert!(
        labels[0].starts_with("Mean 6250.0 SD 1250.0 "),
        "{labels:?}"
    );
    assert_eq!(
        &labels[1..],
        [
            "Primary SUVbw mean 1.250 g/mL",
            "Primary SUVbw max 1.500 n=2/2",
        ]
    );
    Ok(())
}
