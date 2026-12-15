use super::*;
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use ritk_io::{
    DicomObjectNode, DicomReadMetadata, DicomSliceMetadata, DicomTag, StoredPaddingMask,
};

fn stack(size: usize, pitch: f64, frame: &str) -> LoadedVolume {
    let mut volume = super::super::tests::test_volume([size; 3], 1.);
    volume.direction = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
    volume.spacing = [pitch; 3];
    let mut metadata = DicomReadMetadata::default();
    for z in 0..size {
        let mut slice = DicomSliceMetadata {
            pixel_spacing: Some([Length::from_unit::<Millimeter>(pitch); 2]),
            image_position_patient: Some(
                [0., 0., pitch * z as f64].map(Length::from_unit::<Millimeter>),
            ),
            image_orientation_patient: Some([1., 0., 0., 0., 1., 0.]),
            ..Default::default()
        };
        for (tag, uid) in [(0x0d, "2.25.1"), (0x52, frame)] {
            slice.preservation.object.insert(DicomObjectNode::text(
                DicomTag::new(0x20, tag),
                "UI",
                uid,
            ));
        }
        metadata.slices.push(slice);
    }
    volume.metadata = Some(Box::new(metadata));
    volume
}

#[test]
fn half_pitch_interpolates_across_pet_planes_in_all_views() {
    let primary = stack(4, 1., "2.25.2");
    let pet = stack(2, 2., "2.25.2");
    let wl = WindowLevel::new(4., 8.);
    for axis in 0..3 {
        let mut image = [42u8; 64];
        for pixel in image.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        overlay_pet_slice(&mut image, &primary, axis, 1, &pet, wl, 1.).expect("same frame");
        for row in 0..4 {
            for col in 0..4 {
                let [z, y, x] = voxel_for_slice(axis, 1, row, col);
                let expected = if row == 3 || col == 3 {
                    [42, 42, 42, 255]
                } else {
                    NamedColorMap::Hot
                        .sample(Normalized::from_u8(wl.apply((4. * z + 2. * y + x) * 0.5)))
                        .to_rgba8()
                };
                let i = 4 * (row * 4 + col);
                assert_eq!(&image[i..i + 4], &expected);
            }
        }
    }
}

#[test]
fn frame_and_geometry_errors_preserve_primary() {
    let primary = stack(2, 1., "2.25.2");
    let mut image = [77; 16];
    let mut draw = |pet: &LoadedVolume| {
        overlay_pet_slice(
            &mut image,
            &primary,
            0,
            1,
            pet,
            WindowLevel::new(4., 8.),
            1.,
        )
    };
    assert_eq!(
        draw(&stack(2, 1., "2.25.3")),
        Err(FusionError::IncompatibleFrameOfReference)
    );
    let mut pet = primary.clone();
    pet.metadata.as_mut().expect("metadata").slices[0].image_position_patient = None;
    assert_eq!(draw(&pet), Err(FusionError::MissingPatientGeometry));
    pet.metadata = None;
    assert_eq!(draw(&pet), Err(FusionError::MissingFrameOfReference));
    assert_eq!(image, [77; 16]);
}

#[test]
fn only_nonzero_weight_padding_suppresses_overlay() {
    let mut pet = stack(2, 2., "2.25.2");
    pet.padding = StoredPaddingMask::new(8);
    pet.padding.try_mark(7).expect("in bounds");
    assert_eq!(sample(&pet, [0.5; 3], false), None);
    assert_eq!(sample(&pet, [0., 1., 1.], false), Some(3.));
}
