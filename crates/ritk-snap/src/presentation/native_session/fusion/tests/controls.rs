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
fn select(session: &mut NativeViewerSession, item: i32) -> Result<()> {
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
