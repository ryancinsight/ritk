//! NODDI volume construction and direction lookup.

use super::tests::{default_config, default_scheme, noddi_signals, z_dir};
use super::*;
use ritk_diffusion_scheme::GradientFrame;
use ritk_spatial::Point;

/// Build a minimal 2×2×2 volume with z-aligned NODDI directions.
fn two_by_two_z_volume() -> Result<NoddiVolume, NoddiError> {
    let scheme = default_scheme();
    let s0 = 1000.0;
    let signals = noddi_signals(&scheme, s0, 0.7, 0.0, 0.03, z_dir());
    let fit = estimate_noddi(&scheme, &signals, &default_config())?;
    let dir = fit.principal_direction();

    let n_voxels = 8; // 2×2×2
    let mut flat = Vec::with_capacity(n_voxels * 3);
    for _ in 0..n_voxels {
        flat.extend_from_slice(&dir);
    }
    NoddiVolume::new(
        flat.into_boxed_slice(),
        [2, 2, 2],
        [2.0, 2.0, 2.0],
        [0.0, 0.0, 0.0],
        GradientFrame::ImageAxis,
    )
}

#[test]
fn volume_construction_validates_inputs() {
    let dirs: Box<[f64]> = vec![0.0; 8 * 3].into_boxed_slice();

    // Zero shape.
    assert!(NoddiVolume::new(
        dirs.clone(),
        [0, 2, 2],
        [2.0, 2.0, 2.0],
        [0.0, 0.0, 0.0],
        GradientFrame::ImageAxis,
    )
    .is_err());

    // Mismatched direction count.
    assert!(NoddiVolume::new(
        vec![0.0; 4 * 3].into_boxed_slice(),
        [2, 2, 2],
        [2.0, 2.0, 2.0],
        [0.0, 0.0, 0.0],
        GradientFrame::ImageAxis,
    )
    .is_err());

    // Negative spacing.
    assert!(NoddiVolume::new(
        dirs.clone(),
        [2, 2, 2],
        [-1.0, 2.0, 2.0],
        [0.0, 0.0, 0.0],
        GradientFrame::ImageAxis,
    )
    .is_err());
}

#[test]
fn direction_at_voxel_centre_recovers_z_axis() -> Result<(), NoddiError> {
    let volume = two_by_two_z_volume()?;

    let dir = volume
        .direction_at(&Point::new([0.0, 0.0, 0.0]))
        .expect("in bounds");
    let abs_z = dir.to_array()[2].abs();
    assert!(
        abs_z > 0.98,
        "NODDI volume direction should be near z, got |z|={abs_z}"
    );
    Ok(())
}

#[test]
fn direction_at_outside_volume_returns_none() {
    let volume = two_by_two_z_volume().expect("valid volume");

    assert!(volume
        .direction_at(&Point::new([-10.0, 0.0, 0.0]))
        .is_none());
    assert!(volume.direction_at(&Point::new([0.0, 0.0, 10.0])).is_none());
    assert!(volume
        .direction_at(&Point::new([f64::NAN, 0.0, 0.0]))
        .is_none());
}

#[test]
fn shape_is_ordered_x_fastest_not_like_image_shape() {
    // Pins the axis-order contract. A non-cubic volume is required: on a cubic
    // grid a transposed shape still indexes in bounds and the error is silent,
    // which is exactly the failure this guards.
    //
    // shape [nx, ny, nz] = [4, 2, 1] with storage z-slowest means offset
    // = z*(ny*nx) + y*nx + x, so the voxel at x = 3 is flat index 3, and the
    // voxel at y = 1 is flat index 4.
    // Bound to SHAPE so the buffer and the declared shape cannot disagree.
    const SHAPE: [usize; 3] = [4, 2, 1];
    let mut flat = vec![0.0_f64; SHAPE.iter().product::<usize>() * 3];
    flat[3 * 3] = 1.0; // x = 3, y = 0: direction +x
    flat[4 * 3 + 1] = 1.0; // x = 0, y = 1: direction +y

    let volume = NoddiVolume::new(
        flat.into_boxed_slice(),
        SHAPE,
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        GradientFrame::ImageAxis,
    )
    .expect("valid volume");

    // Physical (3, 0, 0) is x = 3: the +x voxel.
    let at_x = volume
        .direction_at(&ritk_spatial::Point::new([3.0, 0.0, 0.0]))
        .expect("x = 3 is inside a volume 4 wide in x");
    assert!(
        at_x.to_array()[0].abs() > 0.999,
        "expected the +x voxel at x = 3, got {at_x:?} -- shape read slowest-first \
         would have placed it out of bounds"
    );

    // Physical (0, 1, 0) is y = 1: the +y voxel.
    let at_y = volume
        .direction_at(&ritk_spatial::Point::new([0.0, 1.0, 0.0]))
        .expect("y = 1 is inside a volume 2 deep in y");
    assert!(
        at_y.to_array()[1].abs() > 0.999,
        "expected the +y voxel at y = 1"
    );

    // The far corner of a transposed reading: x = 0, y = 0, z = 3 must be
    // outside, because nz is 1.
    assert!(
        volume
            .direction_at(&ritk_spatial::Point::new([0.0, 0.0, 3.0]))
            .is_none(),
        "z = 3 is outside a volume 1 deep in z; a transposed shape would admit it"
    );
}
