use super::*;
use crate::LoadedVolume;
use ritk_io::{literal_arraystring, DicomReadMetadata};
use std::sync::Arc;

fn blob_volume(shape: [usize; 3], center: [f64; 3], radius: f64) -> LoadedVolume {
    let mut data = Vec::with_capacity(shape[0] * shape[1] * shape[2]);
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let dx = f64::from_count(x) - center[0];
                let dy = f64::from_count(y) - center[1];
                let dz = f64::from_count(z) - center[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let blob = (-r2 / (radius * radius)).exp();
                let ripple = 0.05
                    * (f64::from_count(x) * 0.7).sin()
                    * (f64::from_count(y) * 1.1).sin()
                    * (f64::from_count(z) * 0.9).sin();
                // Scale to [0, 255]: the default MI metric bins that range,
                // and [0, 1] data would collapse into a single bin.
                data.push(((blob + ripple) * 255.0).to_f32());
            }
        }
    }
    LoadedVolume {
        data: Arc::new(data),
        shape,
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: None,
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

fn shift_x(volume: &LoadedVolume, shift: isize) -> LoadedVolume {
    let [d, r, c] = volume.shape;
    let mut data = vec![0.0_f32; d * r * c];
    for z in 0..d {
        for y in 0..r {
            for x in 0..c {
                let sx = isize::try_from(x).expect("invariant: axis index fits isize") - shift;
                if sx >= 0 && sx < isize::try_from(c).expect("invariant: axis extent fits isize") {
                    let sx = usize::try_from(sx).expect("invariant: sx is nonnegative");
                    data[(z * r + y) * c + x] = volume.data[(z * r + y) * c + sx];
                }
            }
        }
    }
    LoadedVolume {
        data: Arc::new(data),
        ..clone_volume(volume)
    }
}

fn clone_volume(volume: &LoadedVolume) -> LoadedVolume {
    LoadedVolume {
        data: volume.data.clone(),
        shape: volume.shape,
        channels: volume.channels,
        spacing: volume.spacing,
        origin: volume.origin,
        direction: volume.direction,
        metadata: volume.metadata.clone(),
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: volume.source.clone(),
        modality: volume.modality,
        patient_name: volume.patient_name.clone(),
        patient_id: volume.patient_id.clone(),
        study_date: volume.study_date,
        series_description: volume.series_description.clone(),
        series_time: volume.series_time,
        patient_weight_kg: volume.patient_weight_kg,
        injected_dose_bq: volume.injected_dose_bq,
        radionuclide_half_life_s: volume.radionuclide_half_life_s,
        radiopharmaceutical_start_time: volume.radiopharmaceutical_start_time,
        decay_correction: volume.decay_correction,
        padding: volume.padding.clone(),
    }
}

/// Identical volumes: MI must not decrease and geometry must be preserved.
#[test]
fn identical_volumes_keep_mi_and_geometry() {
    let primary = blob_volume([32, 32, 32], [16.0, 16.0, 16.0], 6.0);
    let outcome = register_secondary_to_primary(&primary, &primary, 4)
        .expect("identical-volume registration succeeds");
    assert!(
        outcome.mi_after + 1e-9 >= outcome.mi_before,
        "MI must not decrease: {} -> {}",
        outcome.mi_before,
        outcome.mi_after
    );
    assert_eq!(outcome.resampled.shape, primary.shape);
    assert_eq!(outcome.resampled.spacing, primary.spacing);
    assert_eq!(outcome.resampled.origin, primary.origin);
    assert_eq!(outcome.resampled.direction, primary.direction);
    assert!(
        outcome
            .resampled
            .metadata
            .as_deref()
            .and_then(|meta| meta.frame_of_reference_uid.as_ref())
            .is_none(),
        "no primary UID means no output UID"
    );
}

/// A 4-voxel x-shift is recovered (coarse grid is 2x, so within 1.5 is exact).
#[test]
fn shifted_volume_registers_and_improves_mi() {
    let primary = blob_volume([32, 32, 32], [16.0, 16.0, 16.0], 6.0);
    let moving = shift_x(&primary, 4);
    let outcome = register_secondary_to_primary(&primary, &moving, 12)
        .expect("shifted-volume registration succeeds");
    assert!(
        outcome.mi_after > outcome.mi_before,
        "MI must strictly improve: {} -> {}",
        outcome.mi_before,
        outcome.mi_after
    );
    // Fixed→moving voxel map: the +4 shift means T translates +4 in columns.
    let tx = outcome.transform[3];
    assert!(
        (tx - 4.0).abs() <= 1.5,
        "recovered x translation {tx} near +4 voxels"
    );
    assert_eq!(outcome.resampled.shape, primary.shape);
}

/// Multi-channel input is rejected.
#[test]
fn multichannel_input_errors() {
    let primary = blob_volume([16, 16, 16], [8.0, 8.0, 8.0], 3.0);
    let mut secondary = clone_volume(&primary);
    secondary.channels = 3;
    let result = register_secondary_to_primary(&primary, &secondary, 4);
    assert!(result.is_err(), "expected single-channel rejection");
    if let Err(error) = result {
        assert!(format!("{error}").contains("single-channel"));
    }
}

/// Zero iteration budget is rejected.
#[test]
fn zero_iterations_errors() {
    let primary = blob_volume([16, 16, 16], [8.0, 8.0, 8.0], 3.0);
    let result = register_secondary_to_primary(&primary, &primary, 0);
    assert!(result.is_err(), "expected positive-budget rejection");
    if let Err(error) = result {
        assert!(format!("{error}").contains("positive"));
    }
}

/// The primary frame-of-reference UID is inherited by the output.
#[test]
fn frame_of_reference_uid_is_inherited() {
    let mut primary = blob_volume([16, 16, 16], [8.0, 8.0, 8.0], 3.0);
    let mut metadata = Box::<DicomReadMetadata>::default();
    metadata.frame_of_reference_uid = Some(literal_arraystring::<64>("2.25.99"));
    primary.metadata = Some(metadata);
    let outcome = register_secondary_to_primary(&primary, &primary, 2)
        .expect("registration with UID succeeds");
    let uid = outcome
        .resampled
        .metadata
        .as_deref()
        .and_then(|meta| meta.frame_of_reference_uid.as_ref())
        .expect("output carries a UID");
    assert_eq!(uid.as_str(), "2.25.99");
}

#[test]
fn coarse_affine_lift_preserves_block_centres_and_resampled_landmarks() {
    let coarse = [
        0.5, 0.25, 0.0, 0.125, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let lifted = compose_refinement(&AffineTransform::IDENTITY, &AffineTransform(coarse)).0;
    // At coarse [1, 2, 3], the coarse map is [1.125, 2, 3].
    // Independent block centres at that input and output are
    // [2.5, 4.5, 6.5] and [2.75, 4.5, 6.5].
    let x = lifted[0] * 2.5 + lifted[1] * 4.5 + lifted[2] * 6.5 + lifted[3];
    assert_eq!(x, 2.75);

    // A 4:1 contraction plus coarse translation 1/8 takes full x=0
    // to x=5/8, not x=1/4. This must change the nearest sampled voxel.
    let mut contraction = AffineTransform::IDENTITY.0;
    contraction[0] = 0.25;
    contraction[3] = 0.125;
    let moving = Array3::from_shape_vec([1, 1, 2], vec![0.0, 9.0])
        .expect("fixture has two voxels for shape 1×1×2");
    let out = resample_nearest(
        &moving,
        [1, 1, 1],
        &compose_refinement(&AffineTransform::IDENTITY, &AffineTransform(contraction)).0,
    )
    .expect("one output voxel fits the valid affine fixture");
    assert_eq!(
        out.as_slice().expect("resample output is contiguous"),
        &[9.0]
    );
}

#[test]
fn atlas_sampler_rejects_outer_half_ties_and_nonfinite_coordinates() {
    let moving = Array3::from_shape_vec([1, 1, 2], vec![7.0, 9.0])
        .expect("fixture has two voxels for shape 1×1×2");
    for (x, expected) in [
        (-0.5, 0.0),
        (-0.49, 7.0),
        (0.5, 9.0),
        (1.49, 9.0),
        (1.5, 0.0),
        (f64::NAN, 0.0),
    ] {
        let mut map = AffineTransform::IDENTITY.0;
        map[3] = x;
        let out = resample_nearest(&moving, [1, 1, 1], &map)
            .expect("the output shape is valid and out-of-field samples are zero");
        assert_eq!(
            out.as_slice().expect("resample output is contiguous"),
            &[expected],
            "sampling at x={x}"
        );
    }
    assert!(resample_nearest(&moving, [usize::MAX, 2, 1], &AffineTransform::IDENTITY.0).is_err());
}

#[test]
fn atlas_block_averaging_drops_odd_edges() {
    let volume = Array3::from_shape_vec([3, 3, 3], (0..27).map(f64::from).collect())
        .expect("fixture has 27 voxels for shape 3×3×3");
    let coarse = downsample_half(&volume).expect("a complete block exists");
    assert_eq!(coarse.shape(), [1, 1, 1]);
    // Source offsets 0 + 1 + 3 + 4 + 9 + 10 + 12 + 13 give a sum of 52.
    assert_eq!(
        coarse.as_slice().expect("coarse storage is contiguous"),
        &[6.5]
    );
}

#[test]
fn physical_geometry_places_landmarks_on_the_primary_grid() {
    let doubled_indices: fn(usize, usize, usize) -> [usize; 3] = |z, y, x| [2 * z, 2 * y, 2 * x];
    for (spacing, origin, direction, moving_index) in [
        (
            [2.0, 2.0, 2.0],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            doubled_indices,
        ),
        (
            [1.0; 3],
            [2.0, 3.0, 4.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            |z, y, x| [z + 2, y + 3, x + 4],
        ),
        (
            [1.0; 3],
            [0.0, 0.0, 20.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
            |z, y, x| [z, x, 20 - y],
        ),
        (
            [2.0, 1.0, 1.5],
            [3.0, 5.0, 23.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
            |z, y, x| [2 * z + 3, (3 * x).div_ceil(2) + 5, 23 - y],
        ),
    ] {
        let moving = blob_volume([36, 36, 36], [13.0, 10.0, 15.0], 6.0);
        let mut primary = blob_volume([14, 12, 16], [0.0; 3], 1.0);
        primary.spacing = spacing;
        primary.origin = origin;
        primary.direction = direction;
        let [depth, rows, cols] = primary.shape;
        let mut fixed_data = Vec::with_capacity(depth * rows * cols);
        for z in 0..depth {
            for y in 0..rows {
                for x in 0..cols {
                    let [mz, my, mx] = moving_index(z, y, x);
                    fixed_data.push(moving.pixel_at(mz, my, mx));
                }
            }
        }
        primary.data = Arc::new(fixed_data);

        let outcome = register_secondary_to_primary(&primary, &moving, 4)
            .expect("known physical alignment succeeds");
        assert!(
            outcome.resampled.data == primary.data,
            "geometry {spacing:?}, {origin:?}, {direction:?} did not align the sampled volume"
        );
        assert_eq!(outcome.resampled.spacing, spacing);
        assert_eq!(outcome.resampled.origin, origin);
        assert_eq!(outcome.resampled.direction, direction);

        // Even x avoids ties in the anisotropic fixture. The moving grid has
        // unit spacing and identity direction in [z, y, x] tensor order.
        let [mz, my, mx] = moving_index(5, 7, 8);
        let mapped = ritk_registration::classical::spatial::transform_point(
            &[8.0, 7.0, 5.0],
            &AffineTransform(outcome.transform),
        );
        for (actual, expected) in mapped.into_iter().zip([mx, my, mz]) {
            assert!((actual - f64::from_count(expected)).abs() <= 0.5);
        }
    }
}

#[test]
fn disjoint_physical_fields_cannot_produce_a_fused_overlay() {
    let mut primary = blob_volume([16, 16, 16], [8.0; 3], 3.0);
    let mut metadata = Box::<DicomReadMetadata>::default();
    metadata.frame_of_reference_uid = Some(literal_arraystring::<64>("2.25.99"));
    primary.metadata = Some(metadata);
    let mut secondary = primary.clone();
    secondary.origin[1] += 1000.0;
    let error = register_secondary_to_primary(&primary, &secondary, 4)
        .expect_err("disjoint physical fields must be rejected");
    assert!(format!("{error:#}").contains("overlap"));
}

#[test]
fn constant_images_cannot_produce_a_fused_overlay() {
    let mut volume = blob_volume([16, 16, 16], [8.0; 3], 3.0);
    volume.data = Arc::new(vec![42.0; 16 * 16 * 16]);
    let error = register_secondary_to_primary(&volume, &volume, 4)
        .expect_err("a constant image has no registration information");
    assert!(format!("{error:#}").contains("intensity"));
}

#[test]
fn coarse_affine_keeps_block_centres_when_composed_with_physical_geometry() {
    // Rotate the coarse plane by 90 degrees, scale the slice coordinate by
    // one half, and translate. Then apply a noncommuting physical map.
    let coarse = AffineTransform([
        0.0, -1.0, 0.0, 5.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let physical = AffineTransform([
        0.0, 2.0, 0.0, 5.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    // Coarse [2, 2, 2] -> [3, 1, 3], so full [4.5, 4.5, 4.5] moves to
    // [6.5, 2.5, 6.5]. Physical alone would return [14, 8.5, 14.5].
    let composed = compose_refinement(&physical, &coarse);
    let mapped =
        ritk_registration::classical::spatial::transform_point(&[4.5, 4.5, 4.5], &composed);
    assert_eq!(mapped, [10.0, 10.5, 20.5]);
}

#[test]
fn invalid_volume_geometry_is_rejected() {
    let primary = blob_volume([16, 16, 16], [8.0; 3], 3.0);
    let mut invalid = primary.clone();
    invalid.spacing[0] = f64::INFINITY;
    assert!(register_secondary_to_primary(&primary, &invalid, 4).is_err());
    invalid.spacing = primary.spacing;
    invalid.direction.fill(0.0);
    assert!(register_secondary_to_primary(&primary, &invalid, 4).is_err());
    invalid.direction = primary.direction;
    invalid.origin[1] = f64::NAN;
    assert!(register_secondary_to_primary(&invalid, &primary, 4).is_err());
}

#[test]
fn registered_landmark_reaches_the_metis_presentation_pixels() -> Result<()> {
    use crate::presentation::PresentationFrame;
    use crate::render::{NamedColorMap, WindowLevel};

    let [depth, rows, cols] = [14, 12, 16];
    let mut moving = blob_volume([36, 36, 36], [13.0, 10.0, 15.0], 6.0);
    // Every other sample is below the display threshold. The non-symmetric
    // landmark is at moving [13, 17, 16], not where voxel identity puts it.
    let mut samples: Vec<_> = moving.data.iter().map(|&value| value.min(100.0)).collect();
    samples[(13 * 36 + 17) * 36 + 16] = 255.0;
    moving.data = Arc::new(samples);
    let mut fixed = blob_volume([depth, rows, cols], [0.0; 3], 1.0);
    fixed.spacing = [2.0, 1.0, 1.5];
    fixed.origin = [3.0, 5.0, 23.0];
    fixed.direction = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0];
    fixed.data = Arc::new(
        (0..depth)
            .flat_map(|z| (0..rows).flat_map(move |y| (0..cols).map(move |x| [z, y, x])))
            .map(|[z, y, x]| moving.pixel_at(2 * z + 3, (3 * x).div_ceil(2) + 5, 23 - y))
            .collect(),
    );

    let window = WindowLevel::new(180.0, 1.0);
    let unregistered =
        PresentationFrame::from_slice(&moving, 0, 5, window, NamedColorMap::Grayscale)?;
    assert!(unregistered
        .rgba()
        .chunks_exact(4)
        .all(|pixel| pixel == [0, 0, 0, 255]));

    let registered = register_secondary_to_primary(&fixed, &moving, 4)?;
    let frame = PresentationFrame::from_slice(
        &registered.resampled,
        0,
        5,
        window,
        NamedColorMap::Grayscale,
    )?;
    let mut expected = [0, 0, 0, 255].repeat(rows * cols);
    let landmark = 4 * (7 * cols + 8);
    expected[landmark..landmark + 4].fill(255);
    assert_eq!([frame.width(), frame.height()], [16, 12]);
    assert_eq!(frame.rgba(), expected);
    Ok(())
}
