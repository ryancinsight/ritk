use super::*;
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use iris::color::{ColorMap, Normalized};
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

#[test]
fn offset_pet_preserves_the_first_plane_without_extending_beyond_the_field() {
    let primary = stack(2, 3.27, "2.25.2");
    let mut pet = primary.clone();
    pet.origin[2] += 0.02;
    let mut image = [0, 0, 0, 255].repeat(4);
    overlay_pet_slice(
        &mut image,
        &primary,
        0,
        0,
        &pet,
        WindowLevel::new(4., 8.),
        1.,
    )
    .expect("overlapping grids");
    assert_eq!(
        &image[12..],
        &NamedColorMap::Hot
            .sample(Normalized::from_u8(WindowLevel::new(4., 8.).apply(3.)))
            .to_rgba8()
    );
    for axis in 0..3 {
        let mut point = [1.; 3];
        point[axis] = 1.49;
        assert_eq!(sample(&pet, point, false), Some(7.));
        for outside in [-0.51, -0.5, 1.5, 1.51] {
            point[axis] = outside;
            assert_eq!(sample(&pet, point, false), None);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn pair_validation_uses_pet_footprint_at_the_last_primary_plane() {
    let primary = stack(2, 1., "2.25.2");
    let mut pet = stack(2, 2., "2.25.2");
    pet.origin[2] = 1.9;
    validate_pet_pair(&primary, &pet).expect("last CT plane inside first PET voxel");
    pet.origin[2] = 2.;
    assert_eq!(
        validate_pet_pair(&primary, &pet),
        Err(FusionError::NoPhysicalOverlap)
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn only_reader_reconstructed_pet_with_bounded_position_jitter_can_fuse() {
    use ritk_io::SliceSource::{Acquired, Interpolated};
    let primary = stack(3, 3.27, "2.25.2");
    let mut pet = primary.clone();
    pet.modality = Some("PT".parse().expect("modality"));
    let position = |x, z| Some([x, 0., z].map(Length::from_unit::<Millimeter>));
    let meta = pet.metadata.as_mut().expect("metadata");
    meta.slices[1].image_position_patient = position(0., 3.31);
    assert_eq!(
        validate_pet_pair(&primary, &pet),
        Err(FusionError::MissingPatientGeometry)
    );
    pet.metadata.as_mut().expect("metadata").slice_sources = Some(vec![
        Acquired(0),
        Interpolated { lower: 0, upper: 1 },
        Acquired(2),
    ]);
    validate_pet_pair(&primary, &pet).expect("reader reconstructed PET");
    assert_eq!(
        validate_pet_pair(&pet, &primary),
        Err(FusionError::MissingPatientGeometry)
    );
    assert_eq!(
        validate_pet_pair(&stack(3, 3.27, "2.25.3"), &pet),
        Err(FusionError::IncompatibleFrameOfReference)
    );
    let draw = |v: &LoadedVolume| {
        let mut pixels = [40, 40, 40, 255].repeat(9);
        overlay_pet_slice(
            &mut pixels,
            &primary,
            0,
            1,
            v,
            WindowLevel::new(14., 28.),
            1.,
        )
        .expect("fusion");
        pixels
    };
    // The stored samples are already on the regular grid.
    assert_eq!(draw(&pet), draw(&primary));
    for invalid in [
        None,
        position(0., 5.1),
        position(0.2, 3.31),
        position(0., 0.),
    ] {
        pet.metadata.as_mut().expect("metadata").slices[1].image_position_patient = invalid;
        assert_eq!(
            validate_pet_pair(&primary, &pet),
            Err(FusionError::MissingPatientGeometry)
        );
    }
}
