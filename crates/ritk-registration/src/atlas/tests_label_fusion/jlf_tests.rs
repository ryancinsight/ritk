//! Joint label fusion (JLF) tests.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::super::jlf::Workspace;
use super::super::*;

/// One-voxel patches of unnormalized intensities, which can be solved by hand.
fn raw_voxels() -> LabelFusionConfig {
    LabelFusionConfig {
        patch_radius: 0,
        normalization: PatchNormalization::None,
        ..LabelFusionConfig::default()
    }
}

// ── JLF – positive tests ─────────────────────────────────────────────

/// 3 equidistant atlases (all intensity 1.0, target 2.0), all label 5.
///
/// Analytical derivation (patch_radius = 0, single-voxel patches):
/// |Aᵢ − T| = 1 for all i, so M is all ones, plus α = 0.1 on the diagonal.
/// By symmetry w₁ = w₂ = w₃ = w. Row sum: 3.1w = 1 → w = 1/3.1.
/// Normalized: wᵢ = 1/3.
/// All labels = 5 → fused = 5, confidence = 1.0.
#[test]
fn jlf_equidistant_same_labels() {
    let dims = [2, 2, 2];
    let n = 8;
    let a1 = vec![1.0f32; n];
    let a2 = vec![1.0f32; n];
    let a3 = vec![1.0f32; n];
    let target = vec![2.0f32; n];
    let l1 = vec![5u32; n];
    let l2 = vec![5u32; n];
    let l3 = vec![5u32; n];
    let atlas_images: Vec<&[f32]> = vec![&a1, &a2, &a3];
    let atlas_labels: Vec<&[u32]> = vec![&l1, &l2, &l3];

    let config = raw_voxels();
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    for i in 0..n {
        assert_eq!(result.labels[i], 5, "voxel {}", i);
        assert!(
            (result.confidence[i] - 1.0).abs() < 1e-4,
            "voxel {} confidence {} != 1.0",
            i,
            result.confidence[i]
        );
    }
}

/// 3 equidistant atlases, 2 with label 1, 1 with label 2.
///
/// Same M derivation as above: equal weights wᵢ = 1/3.
/// Vote for label 1: w₁ + w₂ = 2/3.
/// Vote for label 2: w₃ = 1/3.
/// Fused = 1, confidence = 2/3.
#[test]
fn jlf_equidistant_majority() {
    let dims = [2, 2, 2];
    let n = 8;
    let a1 = vec![1.0f32; n];
    let a2 = vec![1.0f32; n];
    let a3 = vec![1.0f32; n];
    let target = vec![2.0f32; n];
    let l1 = vec![1u32; n];
    let l2 = vec![1u32; n];
    let l3 = vec![2u32; n];
    let atlas_images: Vec<&[f32]> = vec![&a1, &a2, &a3];
    let atlas_labels: Vec<&[u32]> = vec![&l1, &l2, &l3];

    let config = raw_voxels();
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    let expected_conf = 2.0f64 / 3.0;
    for i in 0..n {
        assert_eq!(result.labels[i], 1, "voxel {}", i);
        assert!(
            (result.confidence[i] as f64 - expected_conf).abs() < 1e-4,
            "voxel {} confidence {} != {}",
            i,
            result.confidence[i],
            expected_conf
        );
    }
}

/// 2 equidistant atlases with different labels: equal weights → tie →
/// smallest label wins.
///
/// A1 = 1.0, A2 = 3.0, T = 2.0. |A₁ − T| = |A₂ − T| = 1.
/// M + αI = [[1.1,1],[1,1.1]] → w₁ = w₂, normalized to [0.5, 0.5].
/// L1 = 1, L2 = 2, both weight 0.5 → tie → label 1 wins.
/// Confidence = 0.5.
#[test]
fn jlf_equidistant_tie_smallest_label() {
    let dims = [2, 2, 2];
    let n = 8;
    let a1 = vec![1.0f32; n];
    let a2 = vec![3.0f32; n];
    let target = vec![2.0f32; n];
    let l1 = vec![1u32; n];
    let l2 = vec![2u32; n];
    let atlas_images: Vec<&[f32]> = vec![&a1, &a2];
    let atlas_labels: Vec<&[u32]> = vec![&l1, &l2];

    let config = raw_voxels();
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    for i in 0..n {
        assert_eq!(
            result.labels[i], 1,
            "smallest label wins tie at voxel {}",
            i
        );
        assert!(
            (result.confidence[i] - 0.5).abs() < 1e-4,
            "voxel {} confidence {} != 0.5",
            i,
            result.confidence[i]
        );
    }
}

/// Atlases identical to target: M is all zeros and only αI is left, so the
/// weights are equal.
/// All labels = 3 → fused = 3, confidence = 1.0.
#[test]
fn jlf_zero_distance_gives_equal_weights() {
    let dims = [2, 2, 2];
    let n = 8;
    let a = vec![5.0f32; n];
    let target = vec![5.0f32; n];
    let l = vec![3u32; n];
    let atlas_images: Vec<&[f32]> = vec![&a, &a, &a];
    let atlas_labels: Vec<&[u32]> = vec![&l, &l, &l];

    let config = raw_voxels();
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    for i in 0..n {
        assert_eq!(result.labels[i], 3, "voxel {}", i);
        assert!(
            (result.confidence[i] - 1.0).abs() < 1e-4,
            "voxel {} confidence {} != 1.0",
            i,
            result.confidence[i]
        );
    }
}

// ── JLF – boundary tests ─────────────────────────────────────────────

/// Single atlas: a 1×1 system, whose weight normalizes to 1.0.
/// Fused labels equal the atlas labels, confidence = 1.0.
#[test]
fn jlf_single_atlas() {
    let dims = [2, 2, 2];
    let n = 8;
    let a = vec![1.0f32; n];
    let target = vec![2.0f32; n];
    let mut l = vec![0u32; n];
    for (i, v) in l.iter_mut().enumerate() {
        *v = i as u32 + 100;
    }
    let atlas_images: Vec<&[f32]> = vec![&a];
    let atlas_labels: Vec<&[u32]> = vec![&l];

    let config = raw_voxels();
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    for i in 0..n {
        assert_eq!(result.labels[i], i as u32 + 100, "voxel {}", i);
        assert!(
            (result.confidence[i] - 1.0).abs() < 1e-4,
            "voxel {} confidence {} != 1.0",
            i,
            result.confidence[i]
        );
    }
}

/// Patch radius > 0 on a uniform image gives the same result as radius 0
/// (the joint errors scale, but equidistant atlases keep equal weights).
#[test]
fn jlf_nonzero_patch_radius_equidistant() {
    let dims = [4, 4, 4];
    let n = 64;
    let a1 = vec![1.0f32; n];
    let a2 = vec![1.0f32; n];
    let target = vec![2.0f32; n];
    let l1 = vec![1u32; n];
    let l2 = vec![1u32; n];
    let atlas_images: Vec<&[f32]> = vec![&a1, &a2];
    let atlas_labels: Vec<&[u32]> = vec![&l1, &l2];

    let config = LabelFusionConfig {
        patch_radius: 1,
        ..raw_voxels()
    };
    let result = joint_label_fusion(&target, &atlas_images, &atlas_labels, dims, &config)
        .expect("infallible: validated precondition");

    for i in 0..n {
        assert_eq!(result.labels[i], 1, "voxel {}", i);
        // Equal weights → confidence = 1.0 (all same label).
        assert!(
            (result.confidence[i] - 1.0).abs() < 1e-4,
            "voxel {} confidence {}",
            i,
            result.confidence[i]
        );
    }
}

// ── JLF – joint errors ───────────────────────────────────────────────

/// Weights of the three atlases for one patch of absolute errors.
fn weights(errors: [[f64; 5]; 3], config: &LabelFusionConfig) -> [f64; 3] {
    let mut workspace = Workspace::new(3, 0);
    workspace.errors.extend(errors.as_flattened());
    workspace.weigh_atlases(config);
    [
        workspace.weights[0],
        workspace.weights[1],
        workspace.weights[2],
    ]
}

/// The two cases of #1178. A1 and A2 err by 2 in two voxels each; A3 errs by
/// 1.25 everywhere, the smallest sum of squares.
///
/// With |P| − 1 = 4 and β = 1: M₁₁ = M₂₂ = 2, M₃₃ = 1.953125, M₁₃ = M₂₃ = 1.25,
/// and M₁₂ is 2 if the errors share their voxels and 0 if they do not. By
/// Cramer's rule w₁ = w₂ ∝ M₃₃ + α − M₁₃ and w₃ ∝ M₁₁ + M₁₂ + α − 2M₁₃:
/// 0.803125 : 1.6 when shared, and 0.803125 : −0.4, clamped to 0, when not.
#[test]
fn jlf_rewards_atlases_whose_errors_do_not_coincide() {
    let config = LabelFusionConfig {
        error_exponent: 1.0,
        ..LabelFusionConfig::default()
    };
    let first = [2.0, 2.0, 0.0, 0.0, 0.0];
    let elsewhere = [0.0, 0.0, 0.0, 2.0, 2.0];
    let everywhere = [1.25; 5];

    let shared = weights([first, first, everywhere], &config);
    let sum = 2.0 * 0.803_125 + 1.6;
    for (got, want) in shared.iter().zip([0.803_125, 0.803_125, 1.6]) {
        assert!((got - want / sum).abs() < 1e-12, "{shared:?}");
    }
    let apart = weights([first, elsewhere, everywhere], &config);
    for (got, want) in apart.iter().zip([0.5, 0.5, 0.0]) {
        assert!((got - want).abs() < 1e-12, "{apart:?}");
    }
}

/// An atlas that matches its patch exactly used to zero the conditioning term,
/// which left the matrix singular and every weight equal.
///
/// Raw errors 0, 2, 2 at one voxel, β = 2, α = 0.1: M₁₁ = 0.1, M₁ⱼ = 0 and
/// M₂₂ = 16.1, M₂₃ = 16, so w ∝ [10, 1/32.1, 1/32.1].
#[test]
fn jlf_perfect_atlas_outweighs_the_others() {
    let (target, exact, off) = ([5.0f32], [5.0f32], [7.0f32]);
    let result = joint_label_fusion(
        &target,
        &[&exact, &off, &off],
        &[&[1], &[2], &[2]],
        [1, 1, 1],
        &raw_voxels(),
    )
    .expect("valid input");
    assert_eq!(result.labels, [1]);
    let want = 10.0 / (10.0 + 2.0 / 32.1);
    assert!((f64::from(result.confidence[0]) - want).abs() < 1e-6);
}

/// Normalized patches do not see a change of brightness or contrast.
#[test]
fn jlf_ignores_a_linear_intensity_change() {
    let dims = [3, 3, 3];
    let target: Vec<f32> = (0..27u8).map(|i| f32::from(i * 7 % 23)).collect();
    let rescaled: Vec<f32> = target.iter().map(|v| 4.0 * v + 100.0).collect();
    let reversed: Vec<f32> = target.iter().rev().copied().collect();
    let result = joint_label_fusion(
        &target,
        &[&rescaled, &reversed, &reversed],
        &[&[1; 27], &[2; 27], &[2; 27]],
        dims,
        &LabelFusionConfig::default(),
    )
    .expect("valid input");
    assert_eq!(result.labels[13], 1, "the rescaled copy is the exact match");
}

/// Four atlases on a 3×4×5 grid against an independent NumPy evaluation.
#[test]
fn jlf_matches_a_reference_implementation() {
    let dims = [3, 4, 5];
    let target: Vec<f32> = (0..60u16).map(|i| f32::from(i * 37 % 101)).collect();
    let image = |k: u16, m: u16, shift: f32| -> Vec<f32> {
        (0..60u16)
            .map(|i| target[usize::from(i)] + f32::from(i * k % m) - shift)
            .collect()
    };
    let images = [
        image(7, 11, 5.0),
        image(5, 13, 6.0),
        image(3, 17, 2.0),
        image(11, 29, 14.0),
    ];
    let maps = [0u32, 1, 2, 3]
        .map(|a| -> Vec<u32> { (0..60u32).map(|i| (i * (a + 2) + a) % 4 + 1).collect() });
    let normalized = LabelFusionConfig {
        patch_radius: 1,
        ..LabelFusionConfig::default()
    };
    let raw = LabelFusionConfig {
        patch_radius: 1,
        alpha: 3.0,
        error_exponent: 1.5,
        normalization: PatchNormalization::None,
    };
    for (config, labels, confidence, total) in [
        (
            normalized,
            "331313131313131313131313131313131313131313131313131313131343",
            [0.250_825, 1.0, 0.255_421, 1.0, 0.255_799, 1.0],
            30.307_91,
        ),
        (
            raw,
            "214311431343131323131113131313131313131311131313134313131313",
            [0.830_962, 1.0, 0.518_874, 1.0, 0.515_921, 1.0],
            44.131_51,
        ),
    ] {
        let result = joint_label_fusion(
            &target,
            &images.each_ref().map(Vec::as_slice),
            &maps.each_ref().map(Vec::as_slice),
            dims,
            &config,
        )
        .expect("valid input");
        let got: String = result.labels.iter().map(u32::to_string).collect();
        assert_eq!(got, labels, "{config:?}");
        for (voxel, want) in [0, 7, 22, 31, 46, 59].into_iter().zip(confidence) {
            let got = f64::from(result.confidence[voxel]);
            assert!((got - want).abs() < 2e-6, "voxel {voxel}: {got} != {want}");
        }
        let sum: f64 = result.confidence.iter().map(|&c| f64::from(c)).sum();
        assert!((sum - total).abs() < 5e-5, "{sum} != {total}");
    }
}

// ── JLF – negative tests ─────────────────────────────────────────────

#[test]
fn jlf_rejects_parameters_that_cannot_condition_the_system() {
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        for config in [
            LabelFusionConfig {
                alpha: bad,
                ..LabelFusionConfig::default()
            },
            LabelFusionConfig {
                error_exponent: bad,
                ..LabelFusionConfig::default()
            },
        ] {
            let refused = joint_label_fusion(&[1.0], &[&[1.0]], &[&[1]], [1, 1, 1], &config);
            assert!(
                matches!(refused, Err(RegistrationError::InvalidConfiguration(_))),
                "{config:?}: {refused:?}"
            );
        }
    }
}

/// Empty atlas list returns `InvalidConfiguration`.
#[test]
fn jlf_empty_error() {
    let target = vec![1.0f32; 8];
    let atlas_images: Vec<&[f32]> = vec![];
    let atlas_labels: Vec<&[u32]> = vec![];
    let config = LabelFusionConfig::default();
    let err =
        joint_label_fusion(&target, &atlas_images, &atlas_labels, [2, 2, 2], &config).unwrap_err();
    assert!(
        matches!(err, RegistrationError::InvalidConfiguration(_)),
        "expected InvalidConfiguration, got {:?}",
        err
    );
}

/// Mismatched atlas_images / atlas_labels count → `DimensionMismatch`.
#[test]
fn jlf_atlas_count_mismatch() {
    let target = vec![1.0f32; 8];
    let a = vec![1.0f32; 8];
    let l1 = vec![1u32; 8];
    let l2 = vec![1u32; 8];
    let atlas_images: Vec<&[f32]> = vec![&a];
    let atlas_labels: Vec<&[u32]> = vec![&l1, &l2];
    let config = LabelFusionConfig::default();
    let err =
        joint_label_fusion(&target, &atlas_images, &atlas_labels, [2, 2, 2], &config).unwrap_err();
    assert!(
        matches!(err, RegistrationError::DimensionMismatch(_)),
        "expected DimensionMismatch, got {:?}",
        err
    );
}

/// Target with wrong length → `DimensionMismatch`.
#[test]
fn jlf_target_dimension_mismatch() {
    let target = vec![1.0f32; 5]; // wrong for [2,2,2]
    let a = vec![1.0f32; 8];
    let l = vec![1u32; 8];
    let atlas_images: Vec<&[f32]> = vec![&a];
    let atlas_labels: Vec<&[u32]> = vec![&l];
    let config = LabelFusionConfig::default();
    let err =
        joint_label_fusion(&target, &atlas_images, &atlas_labels, [2, 2, 2], &config).unwrap_err();
    assert!(
        matches!(err, RegistrationError::DimensionMismatch(_)),
        "expected DimensionMismatch, got {:?}",
        err
    );
}

/// Atlas image with wrong length → `DimensionMismatch`.
#[test]
fn jlf_atlas_image_dimension_mismatch() {
    let target = vec![1.0f32; 8];
    let a = vec![1.0f32; 5]; // wrong
    let l = vec![1u32; 8];
    let atlas_images: Vec<&[f32]> = vec![&a];
    let atlas_labels: Vec<&[u32]> = vec![&l];
    let config = LabelFusionConfig::default();
    let err =
        joint_label_fusion(&target, &atlas_images, &atlas_labels, [2, 2, 2], &config).unwrap_err();
    assert!(
        matches!(err, RegistrationError::DimensionMismatch(_)),
        "expected DimensionMismatch, got {:?}",
        err
    );
}

/// Atlas label map with wrong length → `DimensionMismatch`.
#[test]
fn jlf_atlas_label_dimension_mismatch() {
    let target = vec![1.0f32; 8];
    let a = vec![1.0f32; 8];
    let l = vec![1u32; 5]; // wrong
    let atlas_images: Vec<&[f32]> = vec![&a];
    let atlas_labels: Vec<&[u32]> = vec![&l];
    let config = LabelFusionConfig::default();
    let err =
        joint_label_fusion(&target, &atlas_images, &atlas_labels, [2, 2, 2], &config).unwrap_err();
    assert!(
        matches!(err, RegistrationError::DimensionMismatch(_)),
        "expected DimensionMismatch, got {:?}",
        err
    );
}
