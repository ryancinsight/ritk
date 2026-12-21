use super::*;
use crate::render::WindowLevel;
use crate::ui::ViewTransform;

const SURFACE_WIDTH: u32 = 80;
const SURFACE_HEIGHT: u32 = 60;
const PANEL_WIDTH: u32 = (SURFACE_WIDTH - VIEW_GAP_PIXELS) / 2;
const PANEL_HEIGHT: u32 = (SURFACE_HEIGHT - VIEW_GAP_PIXELS) / 2;

fn view(axis: usize, color: [u8; 4]) -> RenderedView {
    RenderedView {
        axis,
        plane_name: ["Axial", "Coronal", "Sagittal"][axis],
        slice_label: None,
        jpeg2000_sign_conflict: false,
        slice_index: 0,
        physical_plane: 0,
        slice_count: 1,
        window_level: WindowLevel::new(0.0, 1.0),
        voi_table: false,
        registered: false,
        frame: PresentationFrame::from_rgba(1, 1, &color).expect("one-pixel presentation frame"),
        source_size: [1, 1],
        transform: ViewTransform::default(),
    }
}

fn views() -> [RenderedView; 3] {
    [
        view(0, [255, 0, 0, 255]),
        view(1, [0, 255, 0, 255]),
        view(2, [0, 0, 255, 255]),
    ]
}

fn navigation() -> PaneNavigation {
    PaneNavigation {
        zoom: 1.0,
        pan_offset: ViewportOffset::new(0.0, 0.0),
    }
}

fn compose(
    views: &[RenderedView; 3],
    fourth_frame: &PresentationFrame,
    surface_size: [u32; 2],
) -> FourPanelComposition {
    compose_four_panel(
        views,
        fourth_frame,
        surface_size,
        ViewportArea::full(surface_size[0], surface_size[1]),
        navigation(),
        navigation(),
    )
    .expect("valid four-panel composition")
}

fn panel_bounds(viewport: &NativeViewport) -> PanelBounds {
    PanelBounds {
        x: viewport.panel_x,
        y: viewport.panel_y,
        width: viewport.panel_width,
        height: viewport.panel_height,
    }
}

fn panels(composition: &FourPanelComposition) -> [PanelBounds; 4] {
    [
        panel_bounds(&composition.viewports[0]),
        panel_bounds(&composition.viewports[1]),
        panel_bounds(&composition.viewports[2]),
        composition.fourth_panel,
    ]
}

fn assert_layout(surface_size: [u32; 2], actual: [PanelBounds; 4]) {
    let [width, height] = surface_size;
    let available_width = width - VIEW_GAP_PIXELS;
    let available_height = height - VIEW_GAP_PIXELS;
    let left_width = available_width / 2 + available_width % 2;
    let right_width = available_width / 2;
    let top_height = available_height / 2 + available_height % 2;
    let bottom_height = available_height / 2;
    let expected = [
        PanelBounds {
            x: 0,
            y: 0,
            width: left_width,
            height: top_height,
        },
        PanelBounds {
            x: left_width + VIEW_GAP_PIXELS,
            y: 0,
            width: right_width,
            height: top_height,
        },
        PanelBounds {
            x: 0,
            y: top_height + VIEW_GAP_PIXELS,
            width: left_width,
            height: bottom_height,
        },
        PanelBounds {
            x: left_width + VIEW_GAP_PIXELS,
            y: top_height + VIEW_GAP_PIXELS,
            width: right_width,
            height: bottom_height,
        },
    ];
    assert_eq!(actual, expected);
    for panel in actual {
        assert!(panel.x + panel.width <= width);
        assert!(panel.y + panel.height <= height);
    }
    for first in 0..actual.len() {
        for second in first + 1..actual.len() {
            let a = actual[first];
            let b = actual[second];
            assert!(
                a.x + a.width <= b.x
                    || b.x + b.width <= a.x
                    || a.y + a.height <= b.y
                    || b.y + b.height <= a.y,
                "panels {a:?} and {b:?} overlap"
            );
        }
    }
    assert_eq!(
        actual[1].x - (actual[0].x + actual[0].width),
        VIEW_GAP_PIXELS
    );
    assert_eq!(
        actual[3].x - (actual[2].x + actual[2].width),
        VIEW_GAP_PIXELS
    );
    assert_eq!(
        actual[2].y - (actual[0].y + actual[0].height),
        VIEW_GAP_PIXELS
    );
    assert_eq!(
        actual[3].y - (actual[1].y + actual[1].height),
        VIEW_GAP_PIXELS
    );
}

fn panel_contains(panel: PanelBounds, x: u32, y: u32) -> bool {
    x >= panel.x && x < panel.x + panel.width && y >= panel.y && y < panel.y + panel.height
}

#[test]
fn four_panel_composition_places_each_frame_inside_its_bounds() {
    let views = views();
    let fourth =
        PresentationFrame::from_rgba(1, 1, &[255, 255, 255, 255]).expect("one-pixel fourth frame");
    for surface_size in [[SURFACE_WIDTH, SURFACE_HEIGHT], [73, 107], [119, 83]] {
        let composition = compose(&views, &fourth, surface_size);
        let panels = panels(&composition);
        assert_layout(surface_size, panels);
        for (view, viewport) in views.iter().zip(composition.viewports) {
            let (x, y) = viewport.center();
            let rgba = view.frame.rgba();
            assert_eq!(
                composition.framebuffer.get_pixel(x, y),
                Color::rgba(rgba[0], rgba[1], rgba[2], rgba[3])
            );
        }
        let [width, height] = surface_size;
        for y in 0..height {
            for x in 0..width {
                if !panels.iter().any(|panel| panel_contains(*panel, x, y)) {
                    assert_eq!(
                        composition.framebuffer.get_pixel(
                            i32::try_from(x).expect("test x fits host coordinate"),
                            i32::try_from(y).expect("test y fits host coordinate"),
                        ),
                        Color::BLACK
                    );
                }
            }
        }
    }
}

#[test]
fn fourth_panel_preserves_every_rgba_pixel_of_the_physical_frame() {
    let views = views();
    let mut rgba = Vec::with_capacity(
        usize::try_from(PANEL_WIDTH * PANEL_HEIGHT * 4).expect("fixture byte count fits usize"),
    );
    for y in 0..PANEL_HEIGHT {
        for x in 0..PANEL_WIDTH {
            rgba.extend_from_slice(&[
                u8::try_from(x).expect("fixture x fits u8"),
                u8::try_from(y).expect("fixture y fits u8"),
                u8::try_from(x + y).expect("fixture coordinate sum fits u8"),
                255,
            ]);
        }
    }
    let fourth = PresentationFrame::from_rgba(PANEL_WIDTH, PANEL_HEIGHT, &rgba)
        .expect("patterned physical frame");
    let composition = compose(&views, &fourth, [SURFACE_WIDTH, SURFACE_HEIGHT]);
    assert_eq!(
        composition.fourth_panel,
        PanelBounds {
            x: 42,
            y: 32,
            width: PANEL_WIDTH,
            height: PANEL_HEIGHT,
        }
    );
    for y in 0..PANEL_HEIGHT {
        for x in 0..PANEL_WIDTH {
            let offset = usize::try_from((y * PANEL_WIDTH + x) * 4)
                .expect("fixture pixel offset fits usize");
            let expected = Color::rgba(
                rgba[offset],
                rgba[offset + 1],
                rgba[offset + 2],
                rgba[offset + 3],
            );
            assert_eq!(
                composition.framebuffer.get_pixel(
                    i32::try_from(composition.fourth_panel.x + x)
                        .expect("test x fits host coordinate"),
                    i32::try_from(composition.fourth_panel.y + y)
                        .expect("test y fits host coordinate"),
                ),
                expected,
                "fourth-panel pixel at ({x}, {y})"
            );
        }
    }
}

#[test]
fn four_panel_composition_rejects_zero_and_unpartitionable_surfaces() {
    let views = views();
    let fourth =
        PresentationFrame::from_rgba(1, 1, &[255, 255, 255, 255]).expect("one-pixel fourth frame");
    for (surface_size, expected) in [
        (
            [0, 60],
            "native surface dimensions must be nonzero while rendering",
        ),
        (
            [80, 0],
            "native surface dimensions must be nonzero while rendering",
        ),
        (
            [3, 60],
            "native four-panel viewport is narrower than its separator",
        ),
        (
            [80, 3],
            "native four-panel viewport is shorter than its separator",
        ),
        (
            [5, 60],
            "native four-panel layout cannot allocate four panels",
        ),
        (
            [80, 5],
            "native four-panel layout cannot allocate four panels",
        ),
    ] {
        assert_eq!(
            compose_four_panel(
                &views,
                &fourth,
                surface_size,
                ViewportArea::full(surface_size[0], surface_size[1]),
                navigation(),
                navigation(),
            )
            .err()
            .map(|error| error.to_string())
            .as_deref(),
            Some(expected)
        );
    }
}

// Frozen predecessor from the qualified 36e6854 / 29c2cc2 merge tree.
// Test-only reference and same-process benchmark; never used in production.
fn predecessor_blit(
    framebuffer: &mut Framebuffer,
    frame: &crate::presentation::PresentationFrame,
    image: ScreenRect,
    panel: ScreenRect,
    surface_width: u32,
    surface_height: u32,
) -> Result<()> {
    let frame_width = f64::from(frame.width());
    let frame_height = f64::from(frame.height());
    let texel_x = image.width / frame_width;
    let texel_y = image.height / frame_height;
    let frame_width_usize = usize::try_from(frame.width())?;
    let frame_height_usize = usize::try_from(frame.height())?;
    for y in 0..surface_height {
        let screen_y = f64::from(y) + 0.5;
        // The x coordinate is checked in the inner loop; this y-only guard
        // avoids source calculations for rows outside a grid panel.
        if screen_y < panel.y || screen_y >= panel.y + panel.height {
            continue;
        }
        let source_y = ((screen_y - image.y) / texel_y).floor();
        if source_y < 0.0 || source_y >= frame_height {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "source coordinate is checked against the bounded frame height"
        )]
        let source_y = source_y as usize;
        for x in 0..surface_width {
            let screen_x = f64::from(x) + 0.5;
            if !panel.contains(screen_x, screen_y) {
                continue;
            }
            let source_x = ((screen_x - image.x) / texel_x).floor();
            if source_x < 0.0 || source_x >= frame_width {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "source coordinate is checked against the bounded frame width"
            )]
            let source_x = source_x as usize;
            let offset = source_y
                .checked_mul(frame_width_usize)
                .and_then(|row| row.checked_add(source_x))
                .and_then(|pixel| pixel.checked_mul(4))
                .ok_or_else(|| anyhow!("native viewer frame offset overflows"))?;
            let pixel = frame
                .rgba()
                .get(offset..offset + 4)
                .ok_or_else(|| anyhow!("native viewer frame storage is truncated"))?;
            let x = i32::try_from(x)?;
            let y = i32::try_from(y)?;
            framebuffer.set_pixel(x, y, Color::rgba(pixel[0], pixel[1], pixel[2], pixel[3]));
        }
    }
    debug_assert_eq!(
        frame_height_usize.checked_mul(frame_width_usize),
        Some(frame.rgba().len() / 4)
    );
    Ok(())
}

fn patterned_frame() -> PresentationFrame {
    let rgba: Vec<u8> = (0..=255u8)
        .flat_map(|y| (0..=255u8).flat_map(move |x| [x, y, x ^ y, x.wrapping_add(y)]))
        .collect();
    PresentationFrame::from_rgba(256, 256, &rgba).expect("patterned source")
}

#[test]
fn clipped_blit_matches_predecessor_at_fractional_and_offscreen_edges() -> Result<()> {
    let frame = patterned_frame();
    let size = [101, 79];
    for (x, y, width, height) in [
        (0., 0., 101., 79.),
        (12.5, 3.5, 63., 42.),
        (12.500000000000002, 3.4999999999999996, 63., 42.),
        (-17.25, -19.5, 54., 67.),
        (92.75, 70.25, 60., 55.),
        (120., 100., 1., 1.),
        (25., 30., 0., 0.),
    ] {
        let panel = ScreenRect {
            x,
            y,
            width,
            height,
        };
        for image in [
            ScreenRect {
                x,
                y,
                width: 36.25,
                height: 63.5,
            },
            ScreenRect {
                x: x - 18.5,
                y: y + 7.25,
                width: 129.5,
                height: 99.25,
            },
        ] {
            let mut before = Framebuffer::new(size[0], size[1]).expect("reference framebuffer");
            let mut after = Framebuffer::new(size[0], size[1]).expect("candidate framebuffer");
            before.clear(Color::BLACK);
            after.clear(Color::BLACK);
            predecessor_blit(&mut before, &frame, image, panel, size[0], size[1])?;
            blit_rgba_frame(&mut after, &frame, image, panel, size[0], size[1])?;
            assert_eq!(
                before.pixels(),
                after.pixels(),
                "panel {panel:?}, image {image:?}"
            );
        }
    }
    Ok(())
}

type Blitter =
    fn(&mut Framebuffer, &PresentationFrame, ScreenRect, ScreenRect, u32, u32) -> Result<()>;

#[test]
#[ignore = "release-only same-runner timing; run explicitly"]
fn clipped_blit_release_comparison() -> Result<()> {
    use std::fmt::Write as _;

    let mut report = String::from("width,height,columns,rows,baseline_ns,candidate_ns\n");
    let frame = patterned_frame();
    for (width, height, columns, rows) in [(1280, 800, 2, 2), (1920, 1080, 5, 4)] {
        let mut before = Framebuffer::new(width, height).expect("reference framebuffer");
        let mut after = Framebuffer::new(width, height).expect("candidate framebuffer");
        let run = |blit: Blitter, target: &mut Framebuffer| -> Result<u128> {
            target.clear(Color::BLACK);
            let start = std::time::Instant::now();
            for row in 0..rows {
                for column in 0..columns {
                    let panel = ScreenRect {
                        x: f64::from(column * (width / columns)),
                        y: f64::from(row * (height / rows)),
                        width: f64::from(width / columns),
                        height: f64::from(height / rows),
                    };
                    let image = ScreenRect {
                        x: panel.x + 10.25,
                        y: panel.y - 4.5,
                        width: panel.width * 0.8,
                        height: panel.height * 1.1,
                    };
                    blit(target, &frame, image, panel, width, height)?;
                }
            }
            let elapsed = start.elapsed().as_nanos();
            std::hint::black_box(target.pixels());
            Ok(elapsed)
        };
        // Warm both paths, then alternate order to reduce cache/order bias.
        run(predecessor_blit, &mut before)?;
        run(blit_rgba_frame, &mut after)?;
        let mut baseline = [0; 9];
        let mut candidate = [0; 9];
        for index in 0..baseline.len() {
            if index % 2 == 0 {
                baseline[index] = run(predecessor_blit, &mut before)?;
                candidate[index] = run(blit_rgba_frame, &mut after)?;
            } else {
                candidate[index] = run(blit_rgba_frame, &mut after)?;
                baseline[index] = run(predecessor_blit, &mut before)?;
            }
            assert_eq!(before.pixels(), after.pixels());
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        writeln!(
            report,
            "{width},{height},{columns},{rows},{},{}",
            baseline[4], candidate[4]
        )?;
    }
    std::fs::write(std::env::var("RITK_BLIT_COMPARISON")?, report)?;
    Ok(())
}

// Frozen panel-clipped baseline from main 931c590, rather than the older
// full-surface predecessor. This isolates the incremental optimization.
fn panel_clipped_blit(
    framebuffer: &mut Framebuffer,
    frame: &crate::presentation::PresentationFrame,
    image: ScreenRect,
    panel: ScreenRect,
    surface_width: u32,
    surface_height: u32,
) -> Result<()> {
    let frame_width = f64::from(frame.width());
    let frame_height = f64::from(frame.height());
    let texel_x = image.width / frame_width;
    let texel_y = image.height / frame_height;
    let frame_width_usize = usize::try_from(frame.width())?;
    let frame_height_usize = usize::try_from(frame.height())?;
    let columns = panel_pixel_range(panel.x, panel.width, surface_width);
    for y in panel_pixel_range(panel.y, panel.height, surface_height) {
        let screen_y = f64::from(y) + 0.5;
        // Preserve the predecessor's bounds checks for malformed geometry.
        if screen_y < panel.y || screen_y >= panel.y + panel.height {
            continue;
        }
        let source_y = ((screen_y - image.y) / texel_y).floor();
        if source_y < 0.0 || source_y >= frame_height {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "source coordinate is checked against the bounded frame height"
        )]
        let source_y = source_y as usize;
        for x in columns.clone() {
            let screen_x = f64::from(x) + 0.5;
            if !panel.contains(screen_x, screen_y) {
                continue;
            }
            let source_x = ((screen_x - image.x) / texel_x).floor();
            if source_x < 0.0 || source_x >= frame_width {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "source coordinate is checked against the bounded frame width"
            )]
            let source_x = source_x as usize;
            let offset = source_y
                .checked_mul(frame_width_usize)
                .and_then(|row| row.checked_add(source_x))
                .and_then(|pixel| pixel.checked_mul(4))
                .ok_or_else(|| anyhow!("native viewer frame offset overflows"))?;
            let pixel = frame
                .rgba()
                .get(offset..offset + 4)
                .ok_or_else(|| anyhow!("native viewer frame storage is truncated"))?;
            let x = i32::try_from(x)?;
            let y = i32::try_from(y)?;
            framebuffer.set_pixel(x, y, Color::rgba(pixel[0], pixel[1], pixel[2], pixel[3]));
        }
    }
    debug_assert_eq!(
        frame_height_usize.checked_mul(frame_width_usize),
        Some(frame.rgba().len() / 4)
    );
    Ok(())
}

#[test]
fn image_span_blit_matches_panel_clipped_baseline() -> Result<()> {
    let frame = patterned_frame();
    let [width, height] = [101, 79];
    for panel in [
        ScreenRect {
            x: 0.,
            y: 0.,
            width: 101.,
            height: 79.,
        },
        ScreenRect {
            x: 12.5,
            y: -3.5,
            width: 63.,
            height: 42.,
        },
        ScreenRect {
            x: -20.25,
            y: 7.5,
            width: 200.,
            height: 90.,
        },
    ] {
        for x in [
            -150.,
            -20.25,
            0.5,
            12.5,
            12.500000000000002,
            80.5,
            101.5,
            200.,
        ] {
            for image_width in [0., -2., 0.125, 1., 15.5, 36.25, 63., 512., f64::NAN] {
                let image = ScreenRect {
                    x,
                    y: -4.5,
                    width: image_width,
                    height: 77.25,
                };
                let mut before = Framebuffer::new(width, height).expect("baseline framebuffer");
                let mut after = Framebuffer::new(width, height).expect("candidate framebuffer");
                before.clear(Color::BLACK);
                after.clear(Color::BLACK);
                panel_clipped_blit(&mut before, &frame, image, panel, width, height)?;
                blit_rgba_frame(&mut after, &frame, image, panel, width, height)?;
                assert_eq!(
                    before.pixels(),
                    after.pixels(),
                    "panel {panel:?}, image {image:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn image_span_blit_release_comparison() -> Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let frame = patterned_frame();
    let [width, height] = [1920, 1080];
    let mut before = Framebuffer::new(width, height).expect("baseline framebuffer");
    let mut after = Framebuffer::new(width, height).expect("candidate framebuffer");
    let panel = ScreenRect {
        x: 0.,
        y: 0.,
        width: 1920.,
        height: 1080.,
    };
    let mut report = String::from("case,baseline_ns,candidate_ns\n");
    for (name, x, image_width) in [
        ("letterbox", 800.25, 320.),
        ("moderate", 192.25, 1536.),
        ("fills", -0.25, 1921.),
        ("offscreen", 1921., 320.),
    ] {
        let image = ScreenRect {
            x,
            y: -0.25,
            width: image_width,
            height: 1081.,
        };
        let run = |blit: Blitter, target: &mut Framebuffer| -> Result<u128> {
            target.clear(Color::BLACK);
            let start = Instant::now();
            blit(target, &frame, image, panel, width, height)?;
            let elapsed = start.elapsed().as_nanos();
            black_box(target.pixels());
            Ok(elapsed)
        };
        run(panel_clipped_blit, &mut before)?;
        run(blit_rgba_frame, &mut after)?;
        let mut baseline = [0; 11];
        let mut candidate = [0; 11];
        for i in 0..11 {
            if i % 2 == 0 {
                baseline[i] = run(panel_clipped_blit, &mut before)?;
                candidate[i] = run(blit_rgba_frame, &mut after)?;
            } else {
                candidate[i] = run(blit_rgba_frame, &mut after)?;
                baseline[i] = run(panel_clipped_blit, &mut before)?;
            }
            assert_eq!(before.pixels(), after.pixels());
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        writeln!(report, "{name},{},{}", baseline[5], candidate[5])?;
    }
    std::fs::write(std::env::var("RITK_IMAGE_SPAN_COMPARISON")?, report)?;
    Ok(())
}
