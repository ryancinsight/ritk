//! Round-trip and run-length tests for the label image ↔ label map
//! conversions (`LabelImageToLabelMapFilter`, `LabelMapToLabelImageFilter`).
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use crate::label_map::{LabelLine, LabelMap, LabelObject};
use coeus_core::SequentialBackend;
use ritk_image::test_support::{metadata_2d, rotated_metadata_3d};
use ritk_image::Image;

type B = SequentialBackend;

fn image_2d(values: Vec<f32>, shape: [usize; 2]) -> Image<f32, B, 2> {
    let (origin, spacing, direction) = metadata_2d();
    Image::from_flat(values, shape, origin, spacing, direction).unwrap()
}

fn image_3d(values: Vec<f32>, shape: [usize; 3]) -> Image<f32, B, 3> {
    let (origin, spacing, direction) = rotated_metadata_3d();
    Image::from_flat(values, shape, origin, spacing, direction).unwrap()
}

fn round_trip<const D: usize>(image: &Image<f32, B, D>, background: u32) -> Image<f32, B, D> {
    let map = LabelMap::from_label_image(image, background).unwrap();
    assert_eq!(map.shape(), image.shape());
    assert_eq!(map.origin(), image.origin());
    assert_eq!(map.spacing(), image.spacing());
    assert_eq!(map.direction(), image.direction());
    map.to_label_image::<B>().unwrap()
}

fn assert_same<const D: usize>(a: &Image<f32, B, D>, b: &Image<f32, B, D>) {
    assert_eq!(a.data_slice().unwrap(), b.data_slice().unwrap());
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.origin(), b.origin());
    assert_eq!(a.spacing(), b.spacing());
    assert_eq!(a.direction(), b.direction());
    assert_eq!(a.coordinate_map(), b.coordinate_map());
}

/// Objects touching every edge of a 4×5 grid run-length encode as maximal
/// runs that start at column 0 and end at the last column.
#[test]
fn edge_touching_objects_encode_as_maximal_runs() {
    #[rustfmt::skip]
    let values = vec![
        3.0, 3.0, 0.0, 0.0, 7.0,
        3.0, 0.0, 0.0, 7.0, 7.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        2.0, 2.0, 2.0, 2.0, 2.0,
    ];
    let map = LabelMap::from_label_image(&image_2d(values, [4, 5]), 0).unwrap();
    assert_eq!(map.labels().collect::<Vec<_>>(), [2, 3, 7]);
    let lines = |label| map.object(label).unwrap().lines().to_vec();
    assert_eq!(lines(2), [LabelLine::new([3, 0], 5)]);
    assert_eq!(
        lines(3),
        [LabelLine::new([0, 0], 2), LabelLine::new([1, 0], 1)]
    );
    assert_eq!(
        lines(7),
        [LabelLine::new([0, 4], 1), LabelLine::new([1, 3], 2)]
    );
}

#[test]
fn anisotropic_2d_round_trip_is_exact() {
    let values: Vec<f32> = (0..6 * 7).map(|i| ((i * 7 + i / 5) % 4) as f32).collect();
    let image = image_2d(values, [6, 7]);
    assert_same(&round_trip(&image, 0), &image);
}

/// A rotated, anisotropic 3-D grid: runs restart at each row and slice, and
/// the grid comes back unchanged.
#[test]
fn anisotropic_3d_round_trip_is_exact() {
    let shape = [3, 4, 5];
    let values: Vec<f32> = (0..60).map(|i| ((i * 13) % 5) as f32).collect();
    let image = image_3d(values, shape);
    let map = LabelMap::from_label_image(&image, 0).unwrap();
    let voxels: usize = map.objects().map(LabelObject::number_of_pixels).sum();
    let foreground = image.data_slice().unwrap().iter().filter(|v| **v != 0.0);
    assert_eq!(voxels, foreground.count());
    for line in map.objects().flat_map(LabelObject::lines) {
        assert!(line.index()[2] + line.length() <= shape[2]);
    }
    assert_same(&round_trip(&image, 0), &image);
}

/// A non-zero background is skipped on the way in and restored on the way
/// out; label 0 is then an ordinary object.
#[test]
fn nonzero_background_round_trips() {
    let values = vec![5.0, 5.0, 0.0, 1.0, 5.0, 0.0, 5.0, 5.0];
    let image = image_3d(values, [2, 2, 2]);
    let map = LabelMap::from_label_image(&image, 5).unwrap();
    assert_eq!(map.background_value(), 5);
    assert_eq!(map.labels().collect::<Vec<_>>(), [0, 1]);
    assert_same(&round_trip(&image, 5), &image);
}

#[test]
fn non_label_values_are_rejected() {
    for bad in [0.5, -1.0, f32::NAN, f32::INFINITY, 16_777_218.0] {
        let image = image_2d(vec![0.0, bad], [1, 2]);
        assert!(LabelMap::from_label_image(&image, 0).is_err(), "{bad}");
    }
}

/// `LabelMapToLabelImageFilter` paints in ascending label order, so the
/// higher label wins where hand-built objects overlap.
#[test]
fn higher_label_wins_on_overlap() {
    let (origin, spacing, direction) = metadata_2d();
    let mut map = LabelMap::new([1, 4], origin, spacing, direction, 0);
    let high = LabelObject::with_lines(9, vec![LabelLine::new([0, 1], 2)]);
    let low = LabelObject::with_lines(4, vec![LabelLine::new([0, 0], 4)]);
    map.insert(high).unwrap();
    map.insert(low).unwrap();
    let image = map.to_label_image::<B>().unwrap();
    assert_eq!(image.data_slice().unwrap(), [4.0, 9.0, 9.0, 4.0]);
}

#[test]
fn empty_grid_gives_an_empty_map() {
    let map = LabelMap::from_label_image(&image_2d(Vec::new(), [3, 0]), 0).unwrap();
    assert_eq!(map.number_of_objects(), 0);
    assert!(map
        .to_label_image::<B>()
        .unwrap()
        .data_slice()
        .unwrap()
        .is_empty());
}
