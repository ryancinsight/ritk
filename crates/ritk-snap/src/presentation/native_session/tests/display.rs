use super::super::layout::application_overlay;
use super::support::session;
use metis_platform::typeface::GlyphWeight;
use metis_platform::{Color, Framebuffer, Rect};
use metis_ui_lang::DisplayCommand;

#[test]
fn orthogonal_overlay_uses_embedded_typeface_and_composites_exact_rgba() {
    let (session, _root) = session();
    assert_eq!(
        (session.framebuffer.width(), session.framebuffer.height()),
        (1_280, 800)
    );

    let overlay = application_overlay(&session.views, &session.viewports, false, 30.0, None)
        .expect("compose the RITK overlay commands")
        .into_display_list();
    assert_eq!(overlay.commands().len(), 12);

    let expected_fills = session
        .viewports
        .iter()
        .flat_map(|viewport| {
            let panel = viewport.panel_rect().expect("bounded native panel");
            [
                Rect::new(panel.x, panel.y, panel.width, 20),
                Rect::new(panel.x, panel.y + panel.height - 20, panel.width, 20),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(expected_fills.len(), 6);
    let mut fill_index = 0;
    for (view_index, view) in session.views.iter().enumerate() {
        let command_index = view_index * 4;
        for (command, expected_rect) in overlay.commands()[command_index..command_index + 2]
            .iter()
            .zip(&expected_fills[fill_index..fill_index + 2])
        {
            match command {
                DisplayCommand::FillRect { rect, color, .. } => {
                    assert_eq!(rect, expected_rect);
                    assert_eq!(color, &Color::rgba(0, 0, 0, 224));
                }
                other => panic!("expected a panel bar fill, got {other:?}"),
            }
        }
        fill_index += 2;

        let expected_title = format!("AsterSlice  {}", view.plane_name);
        let expected_footer = format!(
            "Slice {}/{}  {}x{}  W:{:.0} C:{:.0}",
            view.slice_index.saturating_add(1),
            view.slice_count,
            view.frame.width(),
            view.frame.height(),
            view.window_level.width,
            view.window_level.center
        );
        for (command, expected_text, expected_size) in [
            (
                &overlay.commands()[command_index + 2],
                expected_title,
                16_u32,
            ),
            (
                &overlay.commands()[command_index + 3],
                expected_footer,
                13_u32,
            ),
        ] {
            match command {
                DisplayCommand::DrawText { text, style, .. } => {
                    assert_eq!(text.as_ref(), expected_text);
                    assert_eq!(style.color, Color::rgba(255, 255, 160, 255));
                    assert_eq!(style.size.pixels(), f64::from(expected_size));
                    assert_eq!(style.weight, GlyphWeight::Regular);
                }
                other => panic!("expected a styled text command, got {other:?}"),
            }
        }
    }
    assert_eq!(fill_index, expected_fills.len());

    let mut framebuffer = Framebuffer::new(1_280, 800).expect("bounded test framebuffer");
    framebuffer.clear(Color::rgb(37, 53, 71));
    overlay.render_to(&mut framebuffer);
    // Rounded source-over gives (37,53,71) * (255-224) / 255 = (4,6,9).
    let first_viewport = session
        .viewports
        .first()
        .expect("three orthogonal viewport slots");
    let first_panel = first_viewport.panel_rect().expect("bounded native panel");
    let sample_x = first_panel.x + 1;
    let sample_y = first_panel.y + 1;
    assert_eq!(
        framebuffer.get_pixel(sample_x, sample_y),
        Color::rgb(4, 6, 9)
    );
}

#[test]
fn native_overlay_displays_the_pet_slice_provenance() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let (mut session, _root) = tracing::info_span!("arrange").in_scope(session);
    session.views[0].slice_label = Some("Interpolated PET slice");
    let overlay = tracing::info_span!("act").in_scope(|| {
        application_overlay(&session.views, &session.viewports, false, 30.0, None)
            .expect("compose native viewer labels")
            .into_display_list()
    });
    let _assert = tracing::info_span!("assert").entered();
    assert!(matches!(
        &overlay.commands()[2],
        DisplayCommand::DrawText { text, .. } if text.ends_with("Interpolated PET slice")
    ));
    assert!(matches!(
        &overlay.commands()[6],
        DisplayCommand::DrawText { text, .. } if text.ends_with(session.views[1].plane_name)
    ));
}

#[test]
fn jpeg2000_warning_survives_status_changes_and_clears_on_next_load() {
    let (mut session, _root) = session();
    let mut volume = session.app.loaded.as_ref().expect("study").clone();
    for conflict in [true, false] {
        volume
            .metadata
            .as_mut()
            .expect("metadata")
            .slices
            .last_mut()
            .expect("slice")
            .jpeg2000_sign_conflict = conflict;
        session.app.load_volume(volume.clone(), String::new());
        assert_eq!(
            session
                .series_panel_label(0)
                .expect("label")
                .starts_with("J2K sign conflict"),
            conflict
        );
        session.app.status_message = "Window changed".into();
        session.refresh_frame().expect("render study");
        let list = application_overlay(&session.views, &session.viewports, false, 30.0, None)
            .expect("overlay")
            .into_display_list();
        for title in list.commands().iter().skip(2).step_by(4).take(3) {
            assert_eq!(
                matches!(title,DisplayCommand::DrawText { text, .. } if text.starts_with("J2K sign conflict")),
                conflict
            );
        }
    }
}

#[test]
fn jpeg2000_warning_is_scoped_to_the_affected_comparison_panel() -> anyhow::Result<()> {
    use super::super::layout::{PanelGrid, WorkspaceLayout};
    let (mut session, _root) = session();
    let mut volume = session.app.loaded.as_ref().expect("study").clone();
    volume.metadata.as_mut().expect("metadata").slices[0].jpeg2000_sign_conflict = true;
    session.set_workspace_layout(WorkspaceLayout::Panels(PanelGrid::new(2, 1).expect("grid")))?;
    session.compare_panels[0].replace(volume, 0, "compare".into())?;
    assert!(!session.series_panel_label(0)?.contains("J2K sign conflict"));
    assert!(session
        .series_panel_label(1)?
        .starts_with("J2K sign conflict"));
    Ok(())
}
