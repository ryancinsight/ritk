//! Patch-wide voting, ties and patch sizes of joint label fusion.

use super::super::*;

fn raw(patch_radius: usize) -> LabelFusionConfig {
    LabelFusionConfig {
        patch_radius,
        normalization: PatchNormalization::None,
        ..LabelFusionConfig::default()
    }
}

fn fuse(
    target: &[f32],
    images: &[Vec<f32>],
    maps: &[Vec<u32>],
    dims: [usize; 3],
    config: &LabelFusionConfig,
) -> LabelFusionResult {
    let images: Vec<&[f32]> = images.iter().map(Vec::as_slice).collect();
    let maps: Vec<&[u32]> = maps.iter().map(Vec::as_slice).collect();
    joint_label_fusion(target, &images, &maps, dims, config).expect("valid input")
}

/// Three voxels in a row, radius 1, two atlases. A1 errs by 1 at voxel 0 only
/// and A2 by 1 at voxel 2 only. With alpha = 0.1, beta = 2 and |P| − 1:
///
/// - voxel 0, patch {0, 1}: M = diag(1, 0) + 0.1 I, so w = [1/1.1, 10] / sum
///   = [1/12, 11/12]; voxel 2 mirrors it;
/// - voxel 1, whole row: both errors are 1/2 squared, so w = [1/2, 1/2].
///
/// The vote at voxel 0 averages voxels 0 and 1: [7/24, 17/24]. The centre voxel
/// alone would give [1/12, 11/12].
#[test]
fn jlf_votes_with_the_weights_of_the_whole_patch() {
    let result = fuse(
        &[0.0; 3],
        &[vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]],
        &[vec![1; 3], vec![2; 3]],
        [1, 1, 3],
        &raw(1),
    );
    // The middle voxel is a tie, which goes to label 1.
    assert_eq!(result.labels, [2, 1, 1]);
    for (got, want) in result
        .confidence
        .iter()
        .zip([17.0 / 24.0, 0.5, 17.0 / 24.0])
    {
        assert!((got - want as f32).abs() < 1e-6, "{:?}", result.confidence);
    }
}

/// Four equal atlases tie two labels. For raw errors of 200 the solve gives them
/// weights that differ by 5e-7, which must not decide the label, whatever the
/// atlas order.
#[test]
fn jlf_tie_goes_to_the_smallest_label_in_any_atlas_order() {
    let flat = vec![vec![200.0; 125]; 4];
    let textured = vec![
        (0..125u8)
            .map(|i| f32::from(i * 2 % 23))
            .collect::<Vec<_>>();
        4
    ];
    let target: Vec<f32> = (0..125u8).map(|i| f32::from(i % 17)).collect();
    for order in [[2u32, 2, 1, 1], [1, 1, 2, 2], [2, 1, 2, 1]] {
        let maps = order.map(|label| vec![label; 125]);
        for (target, images, config) in [
            (&vec![0.0; 125], &flat, raw(1)),
            (&target, &textured, LabelFusionConfig::default()),
        ] {
            let result = fuse(target, images, &maps, [5, 5, 5], &config);
            assert!(result.labels.iter().all(|&label| label == 1), "{order:?}");
        }
    }
}

/// The volume is weighed in batches of slices. A deep one spans several, and its
/// transpose, which fits in one, must give the same answer.
#[test]
fn jlf_does_not_depend_on_the_slice_axis() {
    let (deep, wide) = ([70, 3, 4], [4, 3, 70]);
    let value = |k: usize, m: usize| (0..840).map(|i| (i * k % m) as f32).collect::<Vec<_>>();
    let transpose = |v: &[f32]| -> Vec<f32> {
        (0..840)
            .map(|i| v[(i % 70) * 12 + (i / 70 % 3) * 4 + i / 210])
            .collect()
    };
    let target = value(37, 101);
    let images = [value(35, 103), value(41, 97), value(29, 89)];
    let labels = [value(7, 3), value(5, 4), value(3, 5)];
    let maps = |maps: &[Vec<f32>]| -> Vec<Vec<u32>> {
        maps.iter()
            .map(|map| map.iter().map(|&v| v as u32).collect())
            .collect()
    };
    for radius in [1, 3] {
        let config = LabelFusionConfig {
            patch_radius: radius,
            ..LabelFusionConfig::default()
        };
        let straight = fuse(&target, &images, &maps(&labels), deep, &config);
        let turned = fuse(
            &transpose(&target),
            &images.each_ref().map(|image| transpose(image)),
            &maps(&labels.each_ref().map(|map| transpose(map))),
            wide,
            &config,
        );
        let confidence = transpose(&straight.confidence);
        for (got, want) in turned.confidence.iter().zip(&confidence) {
            assert!(
                (got - want).abs() < 1e-5,
                "radius {radius}: {got} != {want}"
            );
        }
        let straight: Vec<f32> = straight.labels.iter().map(|&label| label as f32).collect();
        let turned: Vec<f32> = turned.labels.iter().map(|&label| label as f32).collect();
        assert_eq!(turned, transpose(&straight), "radius {radius}");
    }
}

/// Without its mean a one-voxel patch is zero, so an exact copy of the target
/// would weigh no more than any other atlas.
#[test]
fn jlf_refuses_to_normalize_one_voxel_patches() {
    let config = LabelFusionConfig {
        patch_radius: 0,
        ..LabelFusionConfig::default()
    };
    let refused = joint_label_fusion(&[1.0; 8], &[&[1.0; 8]], &[&[1; 8]], [2, 2, 2], &config);
    assert!(matches!(
        refused,
        Err(RegistrationError::InvalidConfiguration(_))
    ));
}
