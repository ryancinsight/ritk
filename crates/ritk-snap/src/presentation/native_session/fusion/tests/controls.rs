//! Exercise the retained window through host events, including both directions
//! of the asymmetric, cropped acquisition. All bytes are in reading order.
use super::*;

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
