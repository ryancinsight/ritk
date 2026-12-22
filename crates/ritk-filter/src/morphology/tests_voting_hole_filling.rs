use super::*;
use ritk_image::test_support as ts;

type B = coeus_core::SequentialBackend;

fn filt() -> VotingBinaryHoleFillingImageFilter {
    VotingBinaryHoleFillingImageFilter::new([1, 1, 1], 1, 1.0, 0.0)
}

/// A single-voxel hole surrounded by foreground is filled (z=1: 8 in-plane fg →
/// 24 clamped fg ≥ threshold 14).
#[test]
fn fills_surrounded_hole() {
    let mut v = vec![1.0f32; 25];
    v[2 * 5 + 2] = 0.0; // hole at (y=2, x=2)
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    let out = filt().apply(&img);
    assert_eq!(
        out.data_slice()
            .expect("invariant: contiguous host storage")
            .to_vec()[2 * 5 + 2],
        1.0
    );
}

/// A lone background voxel with too few foreground neighbours is not filled.
#[test]
fn sparse_background_not_filled() {
    // Only 3 foreground voxels near (2,2): 3·3(z) = 9 < threshold 14.
    let mut v = vec![0.0f32; 25];
    let at = |y: usize, x: usize| y * 5 + x; // z=0 plane, [1, 5, 5]
    v[at(1, 1)] = 1.0;
    v[at(1, 2)] = 1.0;
    v[at(2, 1)] = 1.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    let out = filt().apply(&img);
    assert_eq!(
        out.data_slice()
            .expect("invariant: contiguous host storage")
            .to_vec()[2 * 5 + 2],
        0.0
    );
}

/// Foreground is never removed (even an isolated foreground voxel survives).
#[test]
fn foreground_always_survives() {
    let mut v = vec![0.0f32; 25];
    v[2 * 5 + 2] = 1.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    let out = filt().apply(&img);
    assert_eq!(
        out.data_slice()
            .expect("invariant: contiguous host storage")
            .to_vec()[2 * 5 + 2],
        1.0
    );
}

/// Corner background voxel fills under clamp (replicate) boundary: in-bounds fg
/// neighbours give a clamped count of 15 ≥ 14 (a zero boundary would give 9).
#[test]
fn corner_fills_under_clamp_boundary() {
    let mut v = vec![1.0f32; 16];
    v[0] = 0.0; // corner (0,0)
    let img = ts::make_image::<f32, B, 3>(v, [1, 4, 4]);
    let out = filt().apply(&img);
    assert_eq!(
        out.data_slice()
            .expect("invariant: contiguous host storage")
            .to_vec()[0],
        1.0
    );
}

/// Iterative filling reaches the same fixed point as a converged single pass and
/// is idempotent once stable; `max_iterations = 0` is the identity.
#[test]
fn iterative_converges_and_zero_iters_is_identity() {
    let mut v = vec![1.0f32; 25];
    v[2 * 5 + 2] = 0.0;
    let img = ts::make_image::<f32, B, 3>(v.clone(), [1, 5, 5]);
    let once = filt()
        .apply(&img)
        .data_slice()
        .expect("invariant: contiguous host storage")
        .to_vec();
    let iter = filt()
        .apply_iterative(&img, 10)
        .data_slice()
        .expect("invariant: contiguous host storage")
        .to_vec();
    assert_eq!(once, iter, "single converged pass == iterative fixed point");
    let zero = filt()
        .apply_iterative(&img, 0)
        .data_slice()
        .expect("invariant: contiguous host storage")
        .to_vec();
    assert_eq!(zero, v, "zero iterations is the identity");
}

fn host_vals(img: &Image<f32, B, 3>) -> Vec<f32> {
    img.data_slice()
        .expect("invariant: contiguous host storage")
        .to_vec()
}

/// Under `Foreground::BINARY_MASK` a `255` mask votes: its enclosed hole fills
/// and the output is the binary `1`. The raw `== fg` comparison never counted a
/// `255` voxel, so the default `Exactly(1.0)` (ITK / SimpleITK parity) still
/// maps the whole mask to background (#1623).
#[test]
fn binary_mask_predicate_lets_a_255_mask_fill() {
    let mut v = vec![255.0f32; 25];
    v[2 * 5 + 2] = 0.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    assert_eq!(host_vals(&filt().apply(&img)), vec![0.0; 25]);

    let filter =
        VotingBinaryHoleFillingImageFilter::new([1, 1, 1], 1, Foreground::BINARY_MASK, 0.0);
    let out = host_vals(&filter.apply(&img));
    assert_eq!(out, vec![1.0; 25]);
    let native = filter
        .apply_native(&img, &B::default())
        .expect("host-addressable image");
    assert_eq!(host_vals(&native), out);
    let native_iter = filter
        .apply_iterative_native(&img, 3, &B::default())
        .expect("host-addressable image");
    assert_eq!(host_vals(&native_iter), out);
}

/// Passes after the first recognise the first pass's binary output
/// (`Foreground::output_predicate`): with `Above(2.0)` the first pass writes
/// `1`, which `Above(2.0)` itself would read as background on pass two.
#[test]
fn iterative_passes_recognise_their_own_output() {
    let mut v = vec![5.0f32; 25];
    v[2 * 5 + 2] = 0.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    let filter = VotingBinaryHoleFillingImageFilter::new([1, 1, 1], 1, Foreground::Above(2.0), 0.0);
    let once = host_vals(&filter.apply(&img));
    assert_eq!(once, vec![1.0; 25]);
    assert_eq!(host_vals(&filter.apply_iterative(&img, 3)), once);
    let native = filter
        .apply_iterative_native(&img, 3, &B::default())
        .expect("host-addressable image");
    assert_eq!(host_vals(&native), once);
}
