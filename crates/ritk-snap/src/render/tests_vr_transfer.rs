//! Compare byte-table VR against the original per-voxel color evaluation.

use super::*;
use crate::render::VoiLutFunction;
use arrayvec::ArrayString;
use std::sync::Arc;

pub(super) fn volume(shape: [usize; 3]) -> crate::LoadedVolume {
    crate::LoadedVolume {
        data: Arc::new(
            (0..shape.iter().product::<usize>())
                .map(|i| {
                    let value = i.wrapping_mul(73).wrapping_add(i / 19) % 256;
                    f32::from(u8::try_from(value).expect("byte-range fixture"))
                })
                .collect(),
        ),
        shape,
        channels: 1,
        spacing: [2.0, 1.5, 0.75],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: Some(ArrayString::from("CT").expect("bounded modality")),
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: None,
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: ritk_io::StoredPaddingMask::new(0),
    }
}

// Keep the original arithmetic and visitation order independent of the table.
fn direct(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
    rgba: &mut [u8],
) {
    let [depth, rows, cols] = volume.shape;
    for row in 0..rows {
        for col in 0..cols {
            let mut accum = [0.0_f32; 3];
            let mut accum_alpha = 0.0_f32;
            for z in 0..depth {
                if volume.is_padding_at([z, row, col]) {
                    continue;
                }
                let value = volume.pixel_at(z, row, col);
                let norm = Normalized::from_u8(presentation.apply(wl, f64::from(value)));
                let [red, green, blue, _] = colormap.sample(norm).to_rgba8();
                let sample_alpha = alpha * norm.get();
                let visibility = 1.0 - accum_alpha;
                accum[0] += visibility * (f32::from(red) / 255.0) * sample_alpha;
                accum[1] += visibility * (f32::from(green) / 255.0) * sample_alpha;
                accum[2] += visibility * (f32::from(blue) / 255.0) * sample_alpha;
                accum_alpha += visibility * sample_alpha;
                if accum_alpha >= 0.99 {
                    break;
                }
            }
            let index = (row * cols + col) * 4;
            for (dst, value) in
                rgba[index..index + 4]
                    .iter_mut()
                    .zip([accum[0], accum[1], accum[2], accum_alpha])
            {
                *dst = channel_to_byte(value);
            }
        }
    }
}

#[test]
fn registered_vr_transfer_table_matches_direct_compositing() {
    let wl = WindowLevel::new(127.5, 255.0);
    for shape in [[3, 1, 2], [3, 16, 16], [80, 17, 19]] {
        let mut volume = volume(shape);
        Arc::make_mut(&mut volume.data)[0] = f32::NAN;
        let mut expected = vec![0; shape[1] * shape[2] * 4];
        let mut actual = expected.clone();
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
                    for alpha in [0.03, 0.06, 0.12] {
                        direct(&volume, presentation, wl, map, alpha, &mut expected);
                        render_vr_pixels(&volume, presentation, wl, map, alpha, &mut actual);
                        assert_eq!(
                            actual, expected,
                            "{shape:?} {map:?} {alpha} {voi_function:?} {invert}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_vr_transfer_release_comparison() -> anyhow::Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let wl = WindowLevel::new(127.5, 255.0);
    let presentation = GrayscalePresentation {
        voi_function: VoiLutFunction::LinearExact,
        invert: false,
    };
    let mut csv = String::from("depth,rows,cols,map,alpha,direct_ns,table_ns,table_bytes\n");
    for shape in [[3, 1, 2], [64, 128, 128], [64, 512, 512]] {
        let volume = volume(shape);
        let mut expected = vec![0; shape[1] * shape[2] * 4];
        let mut actual = expected.clone();
        for map in [NamedColorMap::Grayscale, NamedColorMap::Viridis] {
            for alpha in [0.03, 0.12] {
                direct(&volume, presentation, wl, map, alpha, &mut expected);
                render_vr_pixels(&volume, presentation, wl, map, alpha, &mut actual);
                assert_eq!(actual, expected);
                let mut baseline = [0; 7];
                let mut candidate = [0; 7];
                for i in 0..7 {
                    let mut run = |is_table: bool| {
                        let start = Instant::now();
                        if is_table {
                            render_vr_pixels(&volume, presentation, wl, map, alpha, &mut actual);
                            black_box(&actual);
                        } else {
                            direct(&volume, presentation, wl, map, alpha, &mut expected);
                            black_box(&expected);
                        }
                        start.elapsed().as_nanos()
                    };
                    if i % 2 == 0 {
                        baseline[i] = run(false);
                        candidate[i] = run(true);
                    } else {
                        candidate[i] = run(true);
                        baseline[i] = run(false);
                    }
                    assert_eq!(actual, expected);
                }
                baseline.sort_unstable();
                candidate.sort_unstable();
                let bytes = if shape[1] * shape[2] >= 256 {
                    std::mem::size_of::<[([f32; 3], f32); 256]>()
                } else {
                    0
                };
                writeln!(
                    csv,
                    "{},{},{},{:?},{},{},{},{}",
                    shape[0], shape[1], shape[2], map, alpha, baseline[3], candidate[3], bytes
                )?;
            }
        }
    }
    std::fs::write(std::env::var("RITK_VR_TRANSFER_COMPARISON")?, csv)?;
    Ok(())
}
