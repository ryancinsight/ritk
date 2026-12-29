//! Exercise the retained window through host events, including both directions
//! of the asymmetric, cropped acquisition. All bytes are in reading order.
use super::*;
use metis_platform::native::MouseButton;

const P1: [u8; 8] = [82, 88, 94, 100, 58, 64, 70, 76];
const P2: [u8; 8] = [68, 102, 136, 170, 158, 192, 226, 34];
const HALF: [u8; 8] = [86, 106, 94, 100, 119, 139, 70, 76];

fn key(session: &mut NativeViewerSession, virtual_key: u32, repeated: bool) -> Result<()> {
    session.handle_events(&[WindowEvent::KeyDown {
        virtual_key,
        repeated,
        modifiers: ModifierState::NONE,
    }])?;
    Ok(())
}

fn pixels(session: &NativeViewerSession, expected: [u8; 8]) {
    check(session.views[0].frame(), P1);
    check(session.compare_panels[0].view.frame(), P2);
    check(session.compare_panels[1].view.frame(), expected);
}

#[test]
fn native_fusion_key_walks_exact_quarters_without_changing_sources() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        write(dir.path())?;
        let mut session = comparison(dir.path(), SECONDARY)?;
        session.open_fusion()?;
        session.refresh_frame()?;
        Ok(session)
    })?;
    key(&mut session, 0x46, false)?;
    pixels(&session, HALF);
    key(&mut session, 9, false)?;
    key(&mut session, 9, false)?;
    assert_eq!(session.active_panel, 2);
    // P2[0] gives 89, 123, 179, 213 on the four covered cells. For
    // example round((82+3*89)/4) = 87. The other four never change.
    for (percent, expected) in [
        (75, [87, 114, 94, 100, 149, 176, 70, 76]),
        (100, [89, 123, 94, 100, 179, 213, 70, 76]),
        (0, P1),
        (25, [84, 97, 94, 100, 88, 101, 70, 76]),
        (50, HALF),
    ] {
        tracing::info_span!("act", percent).in_scope(|| key(&mut session, 0x46, false))?;
        key(&mut session, 0x46, true)?;
        let _assert = tracing::info_span!("assert", percent).entered();
        pixels(&session, expected);
        assert!(session
            .series_panel_label(2)?
            .contains(&format!("Fusion {percent}%")));
    }
    Ok(())
}

fn click(session: &mut NativeViewerSession, x: i32, y: i32) -> Result<()> {
    let button = MouseButton::Left;
    session.handle_events(&[
        WindowEvent::PointerDown { x, y, button },
        WindowEvent::PointerUp { x, y, button },
    ])?;
    Ok(())
}

// At default client size View starts at x=62. The comparison menu has
// eight grid commands, four image sorts and three anatomical planes.
pub(super) fn select(session: &mut NativeViewerSession, item: i32) -> Result<()> {
    click(session, 86, 15)?;
    click(session, 125, 44 + 28 * 15)?;
    session
        .window_chrome
        .open_menu()
        .context("View must open a fusion submenu")?;
    click(session, 125, 44 + 28 * item)
}

#[test]
fn native_fusion_menu_opens_both_orders_without_restarting() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    for (item, expected) in [
        (0, HALF),
        // P2[1] at x=14 intersects P1[2], columns 2/3 -> 0/1.
        (1, [68, 102, 133, 153, 158, 192, 166, 73]),
    ] {
        let mut session = comparison(dir.path(), SECONDARY)?;
        session.refresh_frame()?;
        tracing::info_span!("act", item).in_scope(|| select(&mut session, item))?;
        let _assert = tracing::info_span!("assert", item).entered();
        assert_eq!(session.viewports.len(), 3);
        assert_eq!(session.active_panel, 2);
        pixels(&session, expected);
    }
    Ok(())
}

#[test]
fn native_fusion_reverses_the_pair_but_refuses_to_drop_an_annotation() -> Result<()> {
    use crate::tools::interaction::{Annotation, AnnotationLocation};
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.refresh_frame()?;
    select(&mut session, 0)?;
    tracing::info_span!("act").in_scope(|| select(&mut session, 1))?;
    let reversed = [68, 102, 133, 153, 158, 192, 166, 73];
    pixels(&session, reversed);
    session
        .active_app_mut()
        .annotations
        .push(Annotation::Angle {
            location: Some(AnnotationLocation { plane: 0, slice: 1 }),
            p1: [0., 0.],
            p2: [0., 1.],
            p3: [1., 1.],
            angle_deg: 90.,
        });
    tracing::info_span!("act").in_scope(|| select(&mut session, 0))?;
    let _assert = tracing::info_span!("assert").entered();
    pixels(&session, reversed);
    assert_eq!(session.active_app().annotations.len(), 1);
    assert!(session
        .active_app()
        .status_message
        .contains("original grid"));
    assert!(Arc::ptr_eq(
        data(session.active_app()),
        data(&session.compare_panels[0].app)
    ));
    Ok(())
}

#[test]
fn native_fusion_uses_secondary_voi_before_threshold_and_palette() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        write(dir.path())?;
        modality::pet_series(dir.path())?;
        let mut session = comparison(dir.path(), "2.25.110021.3")?;
        session.refresh_frame()?;
        select(&mut session, 0)?;
        Ok(session)
    })?;
    let original = session.compare_panels[0].view.frame().rgba().to_vec();
    tracing::info_span!("act").in_scope(|| select(&mut session, 6))?;
    // Only the first two columns overlap. Hot spans three 85-code ramps.
    let hot = [
        [0, 0, 0, 255],
        [255, 51, 0, 255],
        [94, 94, 94, 255],
        [100, 100, 100, 255],
        [255, 129, 0, 255],
        [255, 255, 63, 255],
        [70, 70, 70, 255],
        [76, 76, 76, 255],
    ];
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(
            session.compare_panels[1].view.frame().rgba(),
            hot.as_flattened()
        );
    });
    // Select Grayscale by name. ADMIN activity 0, 4000,
    // 5000, 7500 Bq/mL maps to 0, 102, 128, 191 with C=5000 W=10001.
    select(&mut session, 7)?;
    let row = crate::render::NamedColorMap::ALL
        .iter()
        .position(|&map| map == crate::render::NamedColorMap::Grayscale)
        .context("Missing grayscale palette")?;
    click(&mut session, 125, 44 + 28 * i32::try_from(row)?)?;
    for (item, expected) in [
        (8, [0, 102, 94, 100, 128, 191, 70, 76]),
        (10, [82, 88, 94, 100, 128, 191, 70, 76]),
        (11, P1),
        (8, [0, 102, 94, 100, 128, 191, 70, 76]),
        // Raise center by a quarter width, then restore the file VOI.
        (15, [0, 38, 94, 100, 64, 128, 70, 76]),
        (16, [0, 102, 94, 100, 128, 191, 70, 76]),
        // Half the original width around C=5000.
        (12, [0, 77, 94, 100, 128, 255, 70, 76]),
        (13, [0, 102, 94, 100, 128, 191, 70, 76]),
    ] {
        tracing::info_span!("act", item).in_scope(|| select(&mut session, item))?;
        let _assert = tracing::info_span!("assert", item).entered();
        check(session.compare_panels[1].view.frame(), expected);
        assert!(session.series_panel_label(2)?.contains("Fusion 100%"));
        check(session.views[0].frame(), P1);
        assert_eq!(session.compare_panels[0].view.frame().rgba(), original);
    }
    Ok(())
}

#[test]
fn native_fusion_reuses_closed_slot_without_overwriting_hidden_series() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.refresh_frame()?;
    select(&mut session, 0)?;
    let grid = PanelGrid::new(2, 1).context("pair layout")?;
    session.set_workspace_layout(WorkspaceLayout::Panels(grid))?;
    session.refresh_frame()?;
    select(&mut session, 1)?;
    assert_eq!(session.viewports.len(), 2);
    assert!(Arc::ptr_eq(
        data(&session.app),
        data(&session.compare_panels[1].app)
    ));
    let grid = PanelGrid::new(3, 1).context("triple layout")?;
    session.set_workspace_layout(WorkspaceLayout::Panels(grid))?;
    assert!(session.close_panel(2)?);
    session.refresh_frame()?;
    tracing::info_span!("act").in_scope(|| select(&mut session, 1))?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(session.viewports.len(), 3);
    pixels(&session, [68, 102, 133, 153, 158, 192, 166, 73]);
    Ok(())
}

#[test]
fn native_fusion_identifies_measurement_grid_after_source_close_and_maximize() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.refresh_frame()?;
    let first = session.primary_series_index.context("P1 catalog row")? + 1;
    let second = session.compare_panels[0]
        .series_index
        .context("P2 catalog row")?
        + 1;
    select(&mut session, 0)?;
    let original = session.series_panel_label(2)?;
    tracing::info_span!("act").in_scope(|| select(&mut session, 1))?;
    let reversed = session.series_panel_label(2)?;
    assert!(session.close_panel(0)?);
    assert!(session.toggle_panel_maximize(1)?);
    session.refresh_frame()?;
    let _assert = tracing::info_span!("assert").entered();
    let roles = format!("S{first}/S{second}");
    assert!(
        original.contains(&format!("S{second}/S{first}")),
        "{original}"
    );
    assert!(reversed.contains(&roles), "{reversed}");
    assert!(session.series_panel_label(0)?.contains(&roles));
    Ok(())
}

#[test]
fn native_fusion_uses_focus_at_the_key_in_a_single_host_batch() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.open_fusion()?;
    session.refresh_frame()?;
    let down = |virtual_key, modifiers| WindowEvent::KeyDown {
        virtual_key,
        modifiers,
        repeated: false,
    };
    let tab = || down(9, ModifierState::NONE);
    let f = || down(0x46, ModifierState::NONE);
    tracing::info_span!("act").in_scope(|| session.handle_events(&[tab(), tab(), f()]))?;
    let _assert = tracing::info_span!("assert").entered();
    let three_quarters = [87, 114, 94, 100, 149, 176, 70, 76];
    pixels(&session, three_quarters);
    session.handle_events(&[down(0x46, ModifierState::META), tab(), f()])?;
    assert_eq!(session.active_panel, 0);
    pixels(&session, three_quarters);
    let (x, y) = session.viewports[2].center();
    let button = MouseButton::Left;
    session.handle_events(&[
        WindowEvent::PointerDown { x, y, button },
        WindowEvent::PointerUp { x, y, button },
        f(),
    ])?;
    assert_eq!(session.active_panel, 2);
    pixels(&session, [89, 123, 94, 100, 179, 213, 70, 76]);
    Ok(())
}

#[test]
fn native_fusion_from_picker_preserves_ct_and_mr_before_and_after_adjustment() -> Result<()> {
    use crate::dicom::loader::tests::fixtures::{
        write_oriented_study_with_windows, PositionedSlices,
    };
    const MR: &str = "2.25.189101";
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let arrange = tracing::info_span!("arrange").entered();
    for (uid, modality, start, step) in [(PRIMARY, "CT", 5u8, 3u8), (MR, "MR", 1, 1)] {
        let samples: [u8; 24] =
            std::array::from_fn(|index| start + step * u8::try_from(index).expect("24 samples"));
        write_oriented_study_with_windows(
            &dir.path().join(uid),
            modality,
            uid,
            &samples,
            (Some([1.5, 0.5]), true),
            PositionedSlices {
                origins: [10, 12, 14].map(|x| [x, 20, 30]),
                orientation: r"0\1\0\0\0\1",
                frame: Some("2.25.181590"),
            },
            [Some((108., 256.)); 3],
        )?;
    }
    let mut session = startup::create_session(
        Some(dir.path()),
        Some(PRIMARY),
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        false,
        None,
        Arc::new(NativeViewerObservation::default()),
    )?;
    session.refresh_frame()?;
    let ct_row = session.primary_series_index.context("CT catalog entry")?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    for code in [0x73, 0x20, 0x28, 0x20, 0x0d] {
        key(&mut session, code, false)?;
    }
    session.wait_for_series_loads();
    session.refresh_frame()?;
    // Choose the overlay based on the actual catalog order.
    let order = i32::from(session.primary_series_index != Some(ct_row));
    select(&mut session, order)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        session.viewports.len(),
        3,
        "{}",
        session.active_app().status_message
    );
    assert_eq!(
        session
            .active_app()
            .loaded
            .as_ref()
            .and_then(|v| v.modality.as_deref()),
        Some("CT")
    );
    // Width 256 and center 108 map the fixture to 2*stored. Both
    // stacks share all eight pixel centers on the middle plane.
    let mr = [26, 28, 30, 32, 18, 20, 22, 24];
    check(
        session.compare_panels[1].view.frame(),
        [54, 58, 62, 66, 38, 42, 46, 50],
    );
    select(&mut session, 6)?;
    check(session.compare_panels[1].view.frame(), mr);
    let inputs = [
        session.views[0].frame(),
        session.compare_panels[0].view.frame(),
    ];
    check(inputs[ct_row], P1);
    check(inputs[1 - ct_row], mr);
    Ok(())
}
