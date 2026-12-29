//! Resize real three-pane comparisons and verify the text in the composed frame.
use super::*;
use crate::presentation::native_session::{
    layout::overlay_display::{append_colorbar_overlay, histogram_bounds},
    session::volume_affine,
};
use metis_platform::{typeface::draw_text, Color, Framebuffer};
use metis_ui_lang::PlacementObstacle;

fn composed(session: &NativeViewerSession, index: usize) -> Result<DisplayList> {
    let pane = &session.compare_panels[index - 1];
    let app = &pane.app;
    let viewport = &session.viewports[index];
    let mut overlay = OverlayCommands::with_capacity(384)?;
    let (center, width) = app.browser_window_level_values();
    append_colorbar_overlay(
        &mut overlay,
        viewport,
        app.colormap,
        session.dpi,
        center,
        width,
    )?;
    let mut reserved = Vec::new();
    if index == session.active_panel
        && let Some(histogram) = &app.cached_histogram
        && let Some(rect) = histogram_bounds(viewport, histogram)?
    {
        reserved.push(PlacementObstacle::Rect(rect));
    }
    append_measurement_overlay(
        &mut overlay,
        std::slice::from_ref(pane.rendered_view()),
        std::slice::from_ref(viewport),
        &app.annotations,
        app.pointer.selected_annotation,
        None,
        volume_affine(app),
        |location| app.length_scale(location),
        None,
        Rect::new(
            0,
            0,
            i32::try_from(session.framebuffer.width())?,
            i32::try_from(session.framebuffer.height())?,
        ),
        &reserved,
    )?;
    Ok(overlay.into_display_list())
}

fn assert_visible(
    list: &DisplayList,
    panel: Rect,
    full: &[String],
    actual: &Framebuffer,
    background: &Framebuffer,
) {
    let runs = list
        .commands()
        .iter()
        .filter_map(|command| match command {
            DisplayCommand::DrawText { x, y, style, text }
                if style.color == Color::rgb(255, 255, 0) =>
            {
                Some((*x, *y, *style, text.as_ref()))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let lines = runs.iter().map(|run| run.3).collect::<Vec<_>>();
    assert_eq!(lines.join(" "), full.join(" "), "pane {panel:?}");

    // Repaint only the expected text onto the actual, unannotated pane. A
    // command alone cannot establish that chrome didn't clip or cover a label.
    let mut expected = background.clone();
    for (x, y, style, text) in runs {
        draw_text(&mut expected, x, y, text, style);
        let rect = style.extent(x, y, text).expect("a visible run");
        assert!(rect.x >= panel.x && rect.x + rect.width <= panel.x + panel.width);
        assert!(rect.y >= panel.y && rect.y + rect.height <= panel.y + panel.height);
        let mut painted = false;
        for py in rect.y..rect.y + rect.height {
            for px in rect.x..rect.x + rect.width {
                let pixel = expected.get_pixel(px, py);
                if pixel != background.get_pixel(px, py) {
                    assert_eq!(actual.get_pixel(px, py), pixel, "{text} at {px},{py}");
                    painted = true;
                }
            }
        }
        assert!(painted, "{text}");
    }
}

pub(super) fn assert_resized(
    session: &mut NativeViewerSession,
    panels: &[(usize, &[String])],
) -> Result<()> {
    let original = (session.framebuffer.width(), session.framebuffer.height());
    for (width, height) in [(900, 640), (960, 680), original] {
        session.handle_events(&[WindowEvent::Resized { width, height }])?;
        // Three columns share the width after the sidebar and two gutters.
        assert_eq!(session.viewports[2].panel_width(), (width - 276 - 8) / 3);
        // Capture the real resize result and commands together. Clearing
        // annotations for the background also releases PET sampling data.
        let actual = session.framebuffer.clone();
        let lists = panels
            .iter()
            .map(|&(index, _)| composed(session, index))
            .collect::<Result<Vec<_>>>()?;
        let shapes = session
            .compare_panels
            .iter_mut()
            .map(|pane| std::mem::take(&mut pane.app.annotations))
            .collect::<Vec<_>>();
        session.refresh_frame()?;
        for (pane, saved) in session.compare_panels.iter_mut().zip(shapes) {
            pane.app.annotations = saved;
        }
        for (&(index, full), list) in panels.iter().zip(&lists) {
            assert_visible(
                list,
                session.viewports[index].panel_rect()?,
                full,
                &actual,
                &session.framebuffer,
            );
        }
        session.refresh_frame()?;
    }
    Ok(())
}
