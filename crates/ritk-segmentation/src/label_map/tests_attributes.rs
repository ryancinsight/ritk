//! The map's attributes equal the `ritk-statistics` free functions' outputs
//! on the label image it came from.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use crate::label_map::LabelMap;
use coeus_core::SequentialBackend;
use ritk_image::test_support::rotated_metadata_3d;
use ritk_image::Image;
use ritk_spatial::{Point, Spacing};
use ritk_statistics::{
    compute_label_intensity_statistics_from_slices, compute_label_shape_statistics_extended,
};

type B = SequentialBackend;

const SHAPE: [usize; 3] = [4, 5, 6];

/// Three blobs on a rotated, anisotropic grid; label 8 touches the far edge.
fn labels() -> Image<f32, B, 3> {
    let values = (0..120)
        .map(|i| {
            let (z, y, x) = (i / 30, (i / 6) % 5, i % 6);
            match (z, y, x) {
                (0..=1, 0..=2, 0..=2) => 2.0,
                (1..=3, 3..=4, 1..=4) => 5.0,
                (_, _, 5) if y < 3 => 8.0,
                _ => 0.0,
            }
        })
        .collect();
    let (origin, spacing, direction) = rotated_metadata_3d();
    Image::from_flat(values, SHAPE, origin, spacing, direction).unwrap()
}

fn intensity(like: &Image<f32, B, 3>) -> Image<f32, B, 3> {
    let values = (0..120).map(|i| ((i * 37) % 23) as f32 - 4.5).collect();
    Image::from_flat_like_on(values, like, &B::default()).unwrap()
}

#[test]
fn shape_attributes_equal_the_free_function() {
    let image = labels();
    let map = LabelMap::from_label_image(&image, 0).unwrap();
    let expected = compute_label_shape_statistics_extended(&image).unwrap();
    assert_eq!(expected.len(), 3);
    assert_eq!(map.shape_attributes().unwrap(), expected);
}

#[test]
fn intensity_attributes_equal_the_free_function() {
    let image = labels();
    let intensity = intensity(&image);
    let map = LabelMap::from_label_image(&image, 0).unwrap();
    for ddof in [0, 1] {
        let expected = compute_label_intensity_statistics_from_slices(
            image.data_slice().unwrap(),
            intensity.data_slice().unwrap(),
            ddof,
        );
        assert_eq!(
            map.intensity_attributes(&intensity, ddof).unwrap(),
            expected
        );
    }
}

/// With background 8, label 0 is an object; the free functions skip value
/// 0, so compare against them on the image relabelled `0 → 9, 8 → 0`.
#[test]
fn label_zero_object_gets_attributes_under_another_background() {
    let image = labels();
    let map = LabelMap::from_label_image(&image, 8).unwrap();
    assert_eq!(map.labels().collect::<Vec<_>>(), [0, 2, 5]);
    let swapped: Vec<f32> = image
        .data_slice()
        .unwrap()
        .iter()
        .map(|&v| match v as u32 {
            0 => 9.0,
            8 => 0.0,
            other => other as f32,
        })
        .collect();
    let swapped = Image::from_flat_like_on(swapped, &image, &B::default()).unwrap();
    let mut expected = compute_label_shape_statistics_extended(&swapped).unwrap();
    expected.rotate_right(1);
    expected[0].label = 0;
    assert_eq!(map.shape_attributes().unwrap(), expected);
}

#[test]
fn intensity_on_another_grid_is_rejected() {
    let image = labels();
    let map = LabelMap::from_label_image(&image, 0).unwrap();
    let wrong_shape = Image::<f32, B, 3>::from_flat(
        vec![0.0; 120],
        [5, 4, 6],
        *image.origin(),
        *image.spacing(),
        *image.direction(),
    )
    .unwrap();
    assert!(map.intensity_attributes(&wrong_shape, 0).is_err());
    let moved = Image::<f32, B, 3>::from_flat(
        vec![0.0; 120],
        SHAPE,
        Point::new([0.0, 0.0, 0.0]),
        Spacing::new([1.0, 1.0, 1.0]),
        *image.direction(),
    )
    .unwrap();
    assert!(map.intensity_attributes(&moved, 0).is_err());
}

/// Overlapping objects are each measured on all their voxels, as ITK's
/// per-object filters do, and unordered, overlapping lines count once.
#[test]
fn objects_are_measured_on_their_own_voxels() {
    use crate::label_map::{LabelLine, LabelObject};
    let image = labels();
    let mut map = LabelMap::from_label_image(&image, 0).unwrap();
    let five = map.object(5).unwrap().clone();
    // Label 9 covers label 5's voxels twice over, in reverse line order.
    let mut lines: Vec<LabelLine<3>> = five.lines().to_vec();
    lines.extend(five.lines().iter().rev());
    map.insert(LabelObject::with_lines(9, lines)).unwrap();
    let shapes = map.shape_attributes().unwrap();
    let intensity = intensity(&image);
    let stats = map.intensity_attributes(&intensity, 1).unwrap();
    assert_eq!(
        shapes.iter().map(|s| s.label).collect::<Vec<_>>(),
        [2, 5, 8, 9]
    );
    let mut nine = shapes[3].clone();
    nine.label = 5;
    assert_eq!(nine, shapes[1]);
    let mut nine = stats[3].clone();
    nine.label = 5;
    assert_eq!(nine, stats[1]);
}
