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
/// and the output is the binary `1`. The default `Exactly(1.0)` (ITK /
/// SimpleITK parity) counts no `255` voxel, so the hole stays `0`, and ITK's
/// `else` branch writes `ForegroundValue` (`1`) for every `255` voxel because
/// none equals `BackgroundValue`. Before #1651 ritk wrote the whole mask as
/// background, which `HoleFillCandidates::NonForeground` still does (#1623).
#[test]
fn binary_mask_predicate_lets_a_255_mask_fill() {
    let mut v = vec![255.0f32; 25];
    v[2 * 5 + 2] = 0.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 5, 5]);
    let mut itk = vec![1.0f32; 25];
    itk[2 * 5 + 2] = 0.0;
    assert_eq!(host_vals(&filt().apply(&img)), itk);
    let legacy = filt().with_candidates(HoleFillCandidates::NonForeground);
    assert_eq!(host_vals(&legacy.apply(&img)), vec![0.0; 25]);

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

/// `[3, 3, 3]` volume for the ITK oracle (#1651): planes `z = 0` and `z = 1`
/// are foreground `1` except the hole at `(1, 1, 1)`; plane `z = 2` is
/// background `0` except the label `2` at `(2, 1, 1)`.
fn labelled_volume() -> (Vec<f32>, usize, usize) {
    let at = |z: usize, y: usize, x: usize| (z * 3 + y) * 3 + x;
    let mut v = vec![0.0f32; 27];
    v[..18].fill(1.0);
    v[at(1, 1, 1)] = 0.0;
    v[at(2, 1, 1)] = 2.0;
    (v, at(1, 1, 1), at(2, 1, 1))
}

/// ITK oracle on a 3-D volume holding a non-binary value, derived by hand from
/// `itkVotingBinaryHoleFillingImageFilter.hxx` (`ThreadedGenerateData`), with
/// `r = 1`, `W = 27`, birth threshold `(27 − 1) / 2 + 1 = 14`, zero-flux
/// (clamp) boundary and `== ForegroundValue` counting:
///
/// - hole `(1, 1, 1)`: its window is the whole volume; `9 + 8 = 17` voxels
///   equal `1` (`17 ≥ 14`), so it becomes `1`.
/// - every background voxel of `z = 2`: the window rows are `z ∈ {1, 2, 2}`, so
///   at most the 8 foreground voxels of `z = 1` count (`≤ 8 < 14`): stays `0`.
/// - label `2` at `(2, 1, 1)`: not `BackgroundValue`, so ITK's `else` branch
///   writes `ForegroundValue`: `1`. It is not passed through as `2`.
///
/// `HoleFillCandidates::NonForeground` (ritk before #1651) votes on the label
/// instead (count `8 < 14`) and writes background `0`.
#[test]
fn itk_rule_fills_only_background_and_writes_other_labels_as_foreground() {
    let (v, hole, label) = labelled_volume();
    let img = ts::make_image::<f32, B, 3>(v, [3, 3, 3]);

    let mut itk = vec![0.0f32; 27];
    itk[..18].fill(1.0);
    itk[label] = 1.0;
    let out = host_vals(&filt().apply(&img));
    assert_eq!(out, itk);
    assert_eq!(out[hole], 1.0);
    let native = filt()
        .apply_native(&img, &B::default())
        .expect("host-addressable image");
    assert_eq!(host_vals(&native), itk);

    let mut legacy = vec![0.0f32; 27];
    legacy[..18].fill(1.0);
    let old = filt().with_candidates(HoleFillCandidates::NonForeground);
    assert_eq!(host_vals(&old.apply(&img)), legacy);
    assert_eq!(
        host_vals(&old.apply_native(&img, &B::default()).expect("host image")),
        legacy
    );
}

/// ITK's iterative filter stops after the first pass that fills no background
/// voxel (`VotingBinaryIterativeHoleFillingImageFilter::GenerateData` breaks on
/// `GetNumberOfPixelsChanged() == 0`, which counts births only). On a `z = 1`
/// plane of label `2` around a background centre, pass one writes every `2` as
/// `1` but the centre counts no `1` voxel, so nothing is born and the centre
/// stays `0`, although a second pass would fill it (`8 · 3 = 24 ≥ 14`).
#[test]
fn iterative_stops_after_a_pass_that_fills_nothing() {
    let mut v = vec![2.0f32; 9];
    v[4] = 0.0;
    let img = ts::make_image::<f32, B, 3>(v, [1, 3, 3]);
    let mut itk = vec![1.0f32; 9];
    itk[4] = 0.0;
    assert_eq!(host_vals(&filt().apply_iterative(&img, 5)), itk);
    let native = filt()
        .apply_iterative_native(&img, 5, &B::default())
        .expect("host-addressable image");
    assert_eq!(host_vals(&native), itk);

    let old = filt().with_candidates(HoleFillCandidates::NonForeground);
    assert_eq!(host_vals(&old.apply_iterative(&img, 5)), vec![0.0; 9]);
}
