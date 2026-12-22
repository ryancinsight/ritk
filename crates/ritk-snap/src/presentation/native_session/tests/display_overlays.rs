//! Native histogram window panel and per-pane colorbar overlays.

use super::super::layout::overlay_display::{append_colorbar_overlay, histogram_bounds};
use super::super::layout::{application_overlay, screen_coordinate, OverlayCommands};
use super::support::session;
use iris::color::{ColorMap, Normalized};
use metis_ui_lang::{DisplayCommand, PlacementObstacle};

#[test]
fn cached_histogram_counts_every_finite_voxel() {
    let (session, _root) = session();
    let histogram = session
        .app
        .cached_histogram
        .as_ref()
        .expect("histogram cached on study load");
    assert_eq!(histogram.bins, 256);
    let volume = session.app.loaded.as_ref().expect("study loaded");
    let finite = volume.data.iter().filter(|v| v.is_finite()).count();
    assert_eq!(
        histogram.counts.iter().sum::<u64>(),
        u64::try_from(finite).expect("voxel count fits"),
        "histogram bins must partition the finite voxels"
    );
}

#[test]
fn colorbar_endpoints_show_exact_colormap_colors() {
    let (mut session, _root) = session();
    session
        .refresh_frame()
        .expect("frame with display overlays");
    let viewport = session.viewports[0];
    let panel = viewport.panel_rect().expect("pane rect");
    let strip_x = panel.x + panel.width
        - 15 // 12 logical pixels, a two-pixel gap and a one-pixel inset at 96 DPI
        - super::super::layout::overlay_display::COLORBAR_WIDTH;
    let image_top = super::super::layout::screen_coordinate(viewport.image.y, "colorbar top")
        .expect("colorbar top fits");
    let image_height =
        super::super::layout::screen_coordinate(viewport.image.height, "colorbar height")
            .expect("colorbar height fits");
    let map = session.app.colormap;
    let expected = |t: u8| {
        let [red, green, blue, _] = map.sample(Normalized::from_u8(t)).to_rgba8();
        u32::from_be_bytes([255, red, green, blue])
    };
    let width = usize::try_from(session.framebuffer.width()).expect("framebuffer width fits");
    let pixel_at = |x: i32, y: i32| {
        session.framebuffer.pixels()
            [usize::try_from(y).expect("row fits") * width + usize::try_from(x).expect("col fits")]
    };
    assert_eq!(
        pixel_at(strip_x + 7, image_top),
        expected(255),
        "colorbar top must sample the colormap maximum"
    );
    assert_eq!(
        pixel_at(strip_x + 7, image_top + image_height - 1),
        expected(0),
        "colorbar bottom must sample the colormap minimum"
    );
}

#[test]
fn histogram_strip_shows_window_mark_and_bars() {
    let (mut session, _root) = session();
    session
        .refresh_frame()
        .expect("frame with display overlays");
    let viewport = session.viewports[0];
    let panel = viewport.panel_rect().expect("pane rect");
    let strip_top =
        panel.y + panel.height - super::super::layout::overlay_display::HISTOGRAM_STRIP_HEIGHT;
    // Strip background is untouched where no bar, band or label reaches.
    let width = usize::try_from(session.framebuffer.width()).expect("framebuffer width fits");
    let pixel_at = |x: i32, y: i32| {
        session.framebuffer.pixels()
            [usize::try_from(y).expect("row fits") * width + usize::try_from(x).expect("col fits")]
    };
    let packed = |channels: [u8; 4]| {
        u32::from_be_bytes([channels[3], channels[0], channels[1], channels[2]])
    };
    assert_eq!(
        pixel_at(panel.x, strip_top + 2),
        packed([20, 20, 20, 255]),
        "histogram strip corner must show the panel background"
    );
    // The opaque centre line marks the window centre over the band.
    let histogram = session
        .app
        .cached_histogram
        .as_ref()
        .expect("histogram cached on study load");
    let (center, width_value) = session.app.browser_window_level_values();
    let canvas_left = panel.x + 8;
    let canvas_right = panel.x + panel.width
        - super::super::slice_scrollbar::RIGHT_GUTTER
        - super::super::layout::overlay_display::COLORBAR_WIDTH
        - 8;
    let center_x = super::super::layout::screen_coordinate(
        f64::from(crate::render::histogram::wl_to_x(
            center,
            histogram.min(),
            histogram.max(),
            super::super::layout::overlay_display::canvas_coord(canvas_left),
            super::super::layout::overlay_display::canvas_coord(canvas_right),
        )),
        "window centre",
    )
    .expect("window centre fits");
    assert_eq!(
        pixel_at(center_x, strip_top + 5),
        packed([255, 190, 60, 255]),
        "histogram centre line must mark the window centre"
    );
    // One bar outside the window band renders the exact bar grey.
    let (band_left, band_right) = super::super::layout::overlay_display::window_band_x(
        center,
        width_value,
        histogram.min(),
        histogram.max(),
        super::super::layout::overlay_display::canvas_coord(canvas_left),
        super::super::layout::overlay_display::canvas_coord(canvas_right),
    );
    let canvas_span = f64::from(canvas_right - canvas_left);
    let bins = f64::from(u32::try_from(histogram.bins).expect("bin count fits"));
    let bars_bottom =
        strip_top + super::super::layout::overlay_display::HISTOGRAM_STRIP_HEIGHT - 20;
    let mut marked = false;
    for (bin, &count) in histogram.counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let bin_f = f64::from(u32::try_from(bin).expect("bin fits"));
        let x0 = super::super::layout::screen_coordinate(
            f64::from(canvas_left) + bin_f * canvas_span / bins,
            "histogram bar",
        )
        .expect("bar fits");
        let x0_f = f64::from(x0);
        if x0_f < f64::from(band_left) || x0_f > f64::from(band_right) {
            assert_eq!(
                pixel_at(x0, bars_bottom - 5),
                packed([160, 160, 160, 255]),
                "bar outside the window band must show the exact bar grey"
            );
            marked = true;
            break;
        }
    }
    assert!(marked, "fixture histogram needs a bar outside the window");
}

#[test]
fn colorbar_labels_clear_orientation_and_scale_ruler_lanes() {
    let (session, _root) = session();
    let clinical = super::super::session::clinical_overlay(&session.app, false)
        .expect("study clinical overlays");
    let viewport = &session.viewports[0];
    let clinical_overlay = application_overlay(
        &session.views,
        std::slice::from_ref(viewport),
        false,
        30.0,
        Some(&clinical),
    )
    .expect("compose the clinical overlays");
    let frame = viewport.panel_rect().expect("clinical panel bounds");
    let obstacles = clinical_overlay
        .placement_obstacles(frame, &[])
        .expect("collect clinical obstacles");
    let clinical_commands = clinical_overlay.into_display_list();
    let (center, width) = session.app.browser_window_level_values();
    let mut colorbar = OverlayCommands::with_capacity(70).expect("colorbar storage");
    append_colorbar_overlay(
        &mut colorbar,
        viewport,
        session.app.colormap,
        session.dpi,
        center,
        width,
    )
    .expect("compose a separate colorbar overlay");
    let colorbar = colorbar.into_display_list();

    let text = |command: &DisplayCommand| match command {
        DisplayCommand::DrawText { x, y, style, text } => style.extent(*x, *y, text),
        _ => None,
    };
    let labels: Vec<_> = colorbar.commands().iter().filter_map(text).collect();
    assert_eq!(labels.len(), 3);
    let style = colorbar
        .commands()
        .iter()
        .find_map(|command| match command {
            DisplayCommand::DrawText { style, .. } => Some(*style),
            _ => None,
        })
        .expect("colorbar label style");
    let histogram = histogram_bounds(
        viewport,
        session.app.cached_histogram.as_ref().expect("histogram"),
    )
    .expect("histogram geometry")
    .expect("visible histogram");
    let extent = style.extent(0, 0, "5.0 mm").expect("measurement extent");
    let mut measurement = OverlayCommands::with_capacity(1).expect("measurement label");
    measurement
        .push_text_inside(
            "5.0 mm".into(),
            style,
            (histogram.x - extent.x, histogram.y - extent.y),
            frame,
            frame,
            &[PlacementObstacle::Rect(histogram)],
        )
        .expect("place label clear of histogram");
    let measurement = measurement.into_display_list();
    let [label] = measurement.commands() else {
        panic!("one measurement label must be placed");
    };
    assert!(text(label).expect("placed label").y + extent.height <= histogram.y);
    let bars = clinical_commands
        .commands()
        .iter()
        .filter_map(|command| match command {
            DisplayCommand::FillRect { rect, .. } if rect.height == 3 => Some(*rect),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [bar] = bars.as_slice() else {
        panic!("the target pane must draw exactly one scale ruler");
    };
    let (millimetres, ruler_text) = clinical_commands
        .commands()
        .iter()
        .find_map(|command| {
            let DisplayCommand::DrawText { text: label, .. } = command else {
                return None;
            };
            Some((
                label.strip_suffix(" mm")?.parse::<f64>().ok()?,
                text(command)?,
            ))
        })
        .expect("ruler length in millimetres");
    let frame = &session.views[0].frame;
    let width_px = millimetres / frame.display_spacing().values()[1] * viewport.image.width
        / f64::from(frame.width());
    assert!(millimetres > 0.0);
    assert_eq!(
        bar.width,
        screen_coordinate(width_px, "ruler width").expect("width fits")
    );
    assert!(ruler_text.x < bar.x + bar.width && bar.x < ruler_text.x + ruler_text.width);
    assert!(ruler_text.y + ruler_text.height <= bar.y);

    let ramp = colorbar
        .commands()
        .iter()
        .filter_map(|command| match command {
            DisplayCommand::FillRect { rect, .. } => Some(*rect),
            _ => None,
        });
    for label in labels.into_iter().chain(ramp) {
        for occupied in clinical_commands
            .commands()
            .iter()
            .filter_map(text)
            .chain([*bar])
        {
            assert!(obstacles.contains(&PlacementObstacle::Rect(occupied)));
            assert!(
                label.x + label.width <= occupied.x
                    || occupied.x + occupied.width <= label.x
                    || label.y + label.height <= occupied.y
                    || occupied.y + occupied.height <= label.y,
                "colorbar value and clinical overlay overlap at {label:?} and {occupied:?}"
            );
        }
    }
}

#[test]
fn histogram_scale_native_endpoint_labels_and_line() -> anyhow::Result<()> {
    use super::super::layout::overlay_display::append_histogram_overlay;
    let _trace = crate::tests::trace();
    let (mut host, _root) = tracing::info_span!("arrange").in_scope(session);
    host.refresh_frame()?;
    let viewport = &host.viewports[0];
    let panel = viewport.panel_rect()?;
    for (lo, hi) in [
        (0.0, 0.003),
        (0.0, 1e-9),
        (0.0, 2.4),
        (1.0, 1.0_f32.next_up()),
        (-1e-9, 0.0),
    ] {
        let data = crate::render::histogram::compute_histogram(&[lo, hi], lo, hi, 2);
        let mut overlay = OverlayCommands::with_capacity(7)?;
        tracing::info_span!("act", lo, hi).in_scope(|| {
            append_histogram_overlay(&mut overlay, viewport, &data, (hi + lo) / 2.0, hi - lo)
        })?;
        let _check = tracing::info_span!("assert", lo, hi).entered();
        let list = overlay.into_display_list();
        let labels: Vec<_> = list
            .commands()
            .iter()
            .filter_map(|command| {
                if let DisplayCommand::DrawText { text, .. } = command {
                    Some(text.parse::<f32>())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(labels, [Ok(lo), Ok(hi)]);
        if lo == 0.0 {
            // Equal insets on both sides put the centre at the histogram midpoint.
            let expected = screen_coordinate(
                f64::from(panel.x)
                    + f64::from(
                        panel.width
                            - super::super::slice_scrollbar::RIGHT_GUTTER
                            - super::super::layout::overlay_display::COLORBAR_WIDTH,
                    ) / 2.0,
                "midpoint",
            )?;
            assert!(list.commands().iter().any(|command| matches!(command,
                DisplayCommand::DrawLine { start, end, .. } if start.0 == expected && end.0 == expected
            )));
        }
    }
    Ok(())
}

#[test]
fn histogram_maximum_marker_clears_slice_track() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (mut viewer, _root) = tracing::info_span!("arrange").in_scope(session);
    let peak = viewer
        .app
        .cached_histogram
        .as_ref()
        .expect("loaded histogram")
        .max();
    let act = tracing::info_span!("act").entered();
    viewer
        .app
        .assign_user_window(crate::render::FileWindow::try_new(peak, 2.).expect("window"));
    viewer.refresh_frame()?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    let viewport = &viewer.viewports[0];
    let track = viewport.scrollbar.expect("stack").geometry.track();
    let widget = histogram_bounds(
        viewport,
        viewer
            .app
            .cached_histogram
            .as_ref()
            .expect("loaded histogram"),
    )?
    .expect("histogram");
    assert!(widget.x + widget.width <= track.x);
    let x = widget.x + widget.width - 8;
    assert_eq!(
        viewer.framebuffer.get_pixel(x, widget.y + 5),
        metis_platform::Color::rgb(255, 190, 60)
    );
    Ok(())
}

#[test]
fn full_height_ramp_preserves_title_and_footer() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (host, _root) = tracing::info_span!("arrange").in_scope(session);
    let mut viewport = host.viewports[0];
    let panel = viewport.panel_rect()?;
    viewport.image.y = f64::from(panel.y);
    viewport.image.height = f64::from(panel.height);
    let mut overlay = OverlayCommands::with_capacity(70)?;
    tracing::info_span!("act").in_scope(|| {
        append_colorbar_overlay(&mut overlay, &viewport, host.app.colormap, host.dpi, 0., 1.)
    })?;
    let _check = tracing::info_span!("assert").entered();
    let list = overlay.into_display_list();
    let border = list
        .commands()
        .iter()
        .find_map(|c| match c {
            DisplayCommand::DrawBorder { rect, .. } => Some(rect),
            _ => None,
        })
        .expect("ramp outline");
    let bar = super::super::layout::OVERLAY_BAR_HEIGHT;
    assert_eq!(border.y, panel.y + bar);
    assert_eq!(border.y + border.height, panel.y + panel.height - bar);
    Ok(())
}

#[test]
fn compact_ramp_draws_both_endpoints_without_overpainting() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (host, _root) = tracing::info_span!("arrange").in_scope(session);
    let mut viewport = host.viewports[0];
    let bar = super::super::layout::OVERLAY_BAR_HEIGHT;
    for rows in [1, 2, 31, 32, 63, 64, 65] {
        viewport.panel_height = u32::try_from(2 * (bar + 1) + rows)?;
        let panel = viewport.panel_rect()?;
        viewport.image.y = f64::from(panel.y);
        viewport.image.height = f64::from(panel.height);
        let mut overlay = OverlayCommands::with_capacity(70)?;
        let map = host.app.colormap;
        tracing::info_span!("act", rows)
            .in_scope(|| append_colorbar_overlay(&mut overlay, &viewport, map, host.dpi, 0., 1.))?;
        let _check = tracing::info_span!("assert", rows).entered();
        let list = overlay.into_display_list();
        let fills = list
            .commands()
            .iter()
            .filter_map(|c| match c {
                DisplayCommand::FillRect { rect, color, .. } => Some((*rect, *color)),
                _ => None,
            })
            .collect::<Vec<_>>();
        if rows < 2 {
            assert!(fills.is_empty());
            continue;
        }
        assert_eq!(fills.len(), usize::try_from(rows.min(64))?);
        let mut y = panel.y + bar + 1;
        for (rect, _) in &fills {
            assert_eq!(rect.y, y);
            assert!(rect.height > 0);
            y += rect.height;
        }
        assert_eq!(y, panel.y + panel.height - bar - 1);
        for (index, t) in [(0, 255), (fills.len() - 1, 0)] {
            let [r, g, b, _] = map.sample(Normalized::from_u8(t)).to_rgba8();
            assert_eq!(fills[index].1, metis_platform::Color::rgb(r, g, b));
        }
    }
    Ok(())
}
