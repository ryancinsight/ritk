use super::*;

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
