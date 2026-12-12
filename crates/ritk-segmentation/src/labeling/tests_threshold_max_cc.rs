use super::ThresholdMaximumConnectedComponentsFilter;
use coeus_core::SequentialBackend;
use ritk_image::test_support as ts;
use ritk_image::Image;
use ritk_tensor_ops::extract_vec_infallible;

type B = SequentialBackend;

fn make(data: Vec<f32>, dims: [usize; 3]) -> Image<f32, B, 3> {
    ts::make_image::<f32, B, 3>(data, dims)
}

fn textured(dims: [usize; 3]) -> Vec<f32> {
    let n: usize = dims.iter().product();
    (0..n)
        .map(|i| ((i as f32 * 0.7).sin() * 80.0 + 100.0).round())
        .collect()
}

/// The output is binary, taking only the inside/outside values.
#[test]
fn tmcc_output_is_binary() {
    let dims = [1usize, 8, 8];
    let img = make(textured(dims), dims);
    let out = ThresholdMaximumConnectedComponentsFilter::default().apply(&img);
    let (ov, _) = extract_vec_infallible(&out);
    assert!(
        ov.iter().all(|&v| v == 1.0 || v == 0.0),
        "output must be the inside/outside values"
    );
}

/// Custom inside/outside values are honoured.
#[test]
fn tmcc_custom_label_values() {
    let dims = [1usize, 6, 6];
    let img = make(textured(dims), dims);
    let f = ThresholdMaximumConnectedComponentsFilter {
        inside_value: 5.0,
        outside_value: 2.0,
        ..Default::default()
    };
    let out = f.apply(&img);
    let (ov, _) = extract_vec_infallible(&out);
    assert!(ov.iter().all(|&v| v == 5.0 || v == 2.0));
}

/// The filter is deterministic and preserves geometry.
#[test]
fn tmcc_deterministic_and_preserves_geometry() {
    let dims = [1usize, 7, 9];
    let img = make(textured(dims), dims);
    let f = ThresholdMaximumConnectedComponentsFilter::new(3);
    let (a, _) = extract_vec_infallible(&f.apply(&img));
    let (b, _) = extract_vec_infallible(&f.apply(&img));
    assert_eq!(a, b, "filter must be deterministic");
    let out = f.apply(&img);
    assert_eq!(out.shape(), dims);
    assert_eq!(out.spacing()[0], img.spacing()[0]);
}

/// 1×32×32 slice: four bright 8×8 blobs (`bg + 150`) joined by a dim bridge
/// (`bg + 60`) on a uniform background `bg`. The component-maximising band
/// separates the four blobs from the bridge and the background.
fn blobs_on_bridge(bg: f32) -> Vec<f32> {
    let (h, w) = (32usize, 32usize);
    let mut v = vec![bg; h * w];
    for y in 0..h {
        for x in 0..w {
            if (14..18).contains(&y) || (14..18).contains(&x) {
                v[y * w + x] = bg + 60.0;
            }
        }
    }
    for (y0, x0) in [(2usize, 2usize), (2, 22), (22, 2), (22, 22)] {
        for y in y0..y0 + 8 {
            for x in x0..x0 + 8 {
                v[y * w + x] = bg + 150.0;
            }
        }
    }
    for y in 2..30 {
        // Join each blob to the bridge so all foreground above `bg` is one
        // component until the threshold rises above the bridge level.
        for x in [6usize, 26] {
            if v[y * w + x] == bg {
                v[y * w + x] = bg + 60.0;
            }
        }
    }
    v
}

/// Regression for #1474: ITK starts the search at the bracket midpoint
/// `lo + (hi − lo)/2` (`itkThresholdMaximumConnectedComponentsImageFilter.hxx`,
/// `GenerateData`). With the half-range `(hi − lo)/2`, an image whose minimum
/// exceeds half its range starts below the minimum and returns an
/// all-foreground mask. The result must not depend on an intensity offset.
#[test]
fn tmcc_is_invariant_to_intensity_offset() {
    let dims = [1usize, 32, 32];
    let reference = {
        let img = make(blobs_on_bridge(0.0), dims);
        extract_vec_infallible(&ThresholdMaximumConnectedComponentsFilter::default().apply(&img)).0
    };
    let fg = reference.iter().filter(|&&v| v == 1.0).count();
    assert_eq!(fg, 4 * 64, "the four blobs are the maximising mask");
    for bg in [1000.0f32, -1024.0, 5000.0] {
        let img = make(blobs_on_bridge(bg), dims);
        let (out, _) = extract_vec_infallible(
            &ThresholdMaximumConnectedComponentsFilter::default().apply(&img),
        );
        let out_fg = out.iter().filter(|&&v| v == 1.0).count();
        assert!(
            out == reference,
            "background offset {bg} changed the mask ({out_fg} foreground voxels, expected {fg})"
        );
    }
}
