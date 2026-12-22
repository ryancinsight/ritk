//! Exact axial MIP equivalence and same-runner locality comparison.

use super::{tests_vr_transfer::volume, *};
use crate::render::VoiLutFunction;
use std::sync::Arc;

#[test]
fn registered_mip_tile_matches_strided() {
    let wl = WindowLevel::new(127.5, 255.0);
    for shape in [[1, 16, 16], [3, 1, 2], [3, 16, 16], [5, 17, 19]] {
        let mut input = volume(shape);
        let plane = shape[1] * shape[2];
        let data = Arc::make_mut(&mut input.data);
        for z in 0..shape[0] {
            data[z * plane] = f32::NAN;
            data[z * plane + 1] = if z % 2 == 0 { -0.0 } else { 0.0 };
            if plane > 2 {
                data[z * plane + 2] = f32::NEG_INFINITY;
                data[z * plane + 3] = f32::INFINITY;
            }
        }
        let mut expected = vec![0; plane * 4];
        let mut actual = expected.clone();
        for padded in [false, true] {
            if padded {
                input.padding = ritk_io::StoredPaddingMask::new(input.data.len());
                for z in 0..shape[0] {
                    input.padding.try_mark(z * plane).expect("valid padding");
                }
            }
            for voi_function in [
                VoiLutFunction::Linear,
                VoiLutFunction::LinearExact,
                VoiLutFunction::Sigmoid,
            ] {
                for invert in [false, true] {
                    let presentation = GrayscalePresentation {
                        voi_function,
                        invert,
                    };
                    for map in NamedColorMap::ALL.iter().copied() {
                        render_mip_pixels_strided(&input, presentation, wl, map, &mut expected);
                        render_mip_pixels(&input, presentation, wl, map, &mut actual);
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_mip_tile_release_comparison() -> anyhow::Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let wl = WindowLevel::new(127.5, 255.0);
    let presentation = GrayscalePresentation::default();
    let map = NamedColorMap::Grayscale;
    let mut report = String::from("depth,rows,cols,strided_ns,tiled_ns,scratch_bytes\n");
    for shape in [[3, 1, 2], [64, 128, 128], [64, 512, 512], [256, 512, 512]] {
        let input = volume(shape);
        let mut before = vec![0; shape[1] * shape[2] * 4];
        let mut after = before.clone();
        let mut old = [0; 7];
        let mut new = [0; 7];
        render_mip_pixels_strided(&input, presentation, wl, map, &mut before);
        render_mip_pixels(&input, presentation, wl, map, &mut after);
        assert_eq!(before, after);
        for i in 0..7 {
            for tiled in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                if tiled {
                    render_mip_pixels(&input, presentation, wl, map, &mut after);
                    black_box(&after);
                    new[i] = start.elapsed().as_nanos();
                } else {
                    render_mip_pixels_strided(&input, presentation, wl, map, &mut before);
                    black_box(&before);
                    old[i] = start.elapsed().as_nanos();
                }
            }
            assert_eq!(before, after);
        }
        old.sort_unstable();
        new.sort_unstable();
        let bytes = if shape[1] * shape[2] >= MIP_TILE {
            std::mem::size_of::<[f32; MIP_TILE]>()
        } else {
            0
        };
        writeln!(
            report,
            "{},{},{},{},{},{}",
            shape[0], shape[1], shape[2], old[3], new[3], bytes
        )?;
    }
    std::fs::write(std::env::var("RITK_MIP_TILE_COMPARISON")?, report)?;
    Ok(())
}
